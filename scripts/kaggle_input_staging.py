"""Stage verified Kaggle inputs and preserve an existing resumed run (stdlib only)."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from zipfile import ZipFile

CHUNK_BYTES = 8 * 1024**2
RESERVE_BYTES = 2 * 1024**3
MAX_RUN_BYTES = 1024**3
MAX_RUN_JSON_BYTES = 1024**2
RUN_NAME = "controlled_faster_reference_v1"
RUN_REQUIRED = {"run_metadata.json", "run_config.json", "epochs.csv", "progress.json", "last.pt", "best.pt"}
PAYLOAD_KEYS = ("trial_id", "settings", "registry_sha256", "config_sha256", "manifest_sha256",
                "upstream_manifest_sha256", "embedded_asset_sha256", "backbone", "checkpoint3_sha256",
                "versions", "code_sha256")


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
            value.update(block)
    return value.hexdigest()


def _portable(name):
    if not isinstance(name, str) or not name or any(c in name for c in ("\\", ":", "\0")):
        raise ValueError("Expected a canonical relative POSIX path.")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.as_posix() != name:
        raise ValueError("Path must stay inside its declared root.")
    return path


def _reject_aliases(path):
    path = Path(path).absolute()
    for current in (path, *path.parents):
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"Symlink/junction paths are not accepted: {current}")


def ensure_real_directory(path):
    """Require the literal absolute path: aliases would change signed manifests."""
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts or path.resolve() != path:
        raise ValueError("Directory must be an absolute canonical real path.")
    _reject_aliases(path)
    path.mkdir(parents=True, exist_ok=True)
    _reject_aliases(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".pfe-write-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(b"write probe")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _inside(root, relative, *, source=False):
    root = Path(root).absolute()
    path = root.joinpath(*_portable(relative).parts)
    _reject_aliases(path)
    resolved = path.resolve(strict=source)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Input or output path escapes its root.")
    if source and not path.is_file():
        raise ValueError(f"Expected a regular source file: {path}")
    return path


def discover_source(input_root, zip_name, directory_marker, override=None):
    """Choose one ZIP, otherwise one marked directory; never choose ambiguously."""
    root = Path(input_root).absolute()
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input root is absent: {root}")
    _reject_aliases(root)
    marker = _portable(directory_marker)
    if override is not None:
        chosen = Path(override)
        if not chosen.is_absolute():
            chosen = root / chosen
        if not chosen.absolute().is_relative_to(root):
            raise ValueError("Explicit input must remain under input_root.")
        _reject_aliases(chosen)
        if not chosen.resolve(strict=True).is_relative_to(root.resolve()):
            raise ValueError("Explicit input escapes input_root.")
        if chosen.is_dir():
            _inside(chosen, marker.as_posix(), source=True)
        elif not chosen.is_file():
            raise ValueError("Input override must identify a ZIP or directory.")
        return chosen.resolve()
    archives = []
    for path in root.rglob(zip_name):
        if path.is_file():
            _reject_aliases(path)
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Discovered archive escapes input_root.")
            archives.append(path.resolve())
    archives = sorted(set(archives))
    if archives:
        if len(archives) != 1:
            raise ValueError(f"Multiple {zip_name} files; provide an explicit source override.")
        return archives[0]
    directories = set()
    for path in root.rglob(marker.name):
        if not path.is_file() or tuple(path.parts[-len(marker.parts):]) != marker.parts:
            continue
        _reject_aliases(path)
        base = path
        for _ in marker.parts:
            base = base.parent
        if not base.resolve().is_relative_to(root.resolve()):
            raise ValueError("Discovered directory escapes input_root.")
        directories.add(base.resolve())
    if len(directories) != 1:
        raise ValueError(f"Expected one directory containing {directory_marker}; provide an explicit source override.")
    return directories.pop()


def _entries(entries):
    result = []
    seen = set()
    for item in entries:
        name = _portable(item["path"]).as_posix()
        size, digest = item["bytes"], item["sha256"]
        if (name in seen or type(size) is not int or size < 0 or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None):
            raise ValueError("Duplicate path or invalid size/SHA-256 in the input inventory.")
        seen.add(name)
        result.append({"path": name, "bytes": size, "sha256": digest.lower()})
    if not result:
        raise ValueError("The staging inventory cannot be empty.")
    return result


def _zip_files(archive):
    files = {}
    seen = set()
    for info in archive.infolist():
        original = info.orig_filename
        name = original[:-1] if info.is_dir() and original.endswith("/") else original
        _portable(name)
        if original in seen:
            raise ValueError("Duplicate ZIP member.")
        seen.add(original)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if stat.S_ISLNK(info.external_attr >> 16) or kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError("ZIP members must be regular files or directories.")
        if info.is_dir():
            continue
        if kind == stat.S_IFDIR or name in files:
            raise ValueError("Invalid ZIP member type or normalized duplicate.")
        files[name] = info
    return files


def _check_file(path, item):
    _reject_aliases(path)
    if (not path.is_file() or path.stat().st_size != item["bytes"]
            or sha256_file(path) != item["sha256"]):
        raise ValueError(f"Existing file differs from the verified inventory: {path}")


def _read_and_copy(open_source, item, target, *, reuse):
    temporary = None
    value, size = hashlib.sha256(), 0
    try:
        output = None
        if not reuse:
            target.parent.mkdir(parents=True, exist_ok=True)
            _reject_aliases(target)
            output = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".pfe-stage-", delete=False)
            temporary = Path(output.name)
        try:
            with open_source() as source:
                for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                    size += len(block)
                    if size > item["bytes"]:
                        raise ValueError(f"Source grew beyond its verified size: {item['path']}")
                    value.update(block)
                    if output is not None:
                        output.write(block)
            if output is not None:
                output.flush()
                os.fsync(output.fileno())
        finally:
            if output is not None:
                output.close()
        if size != item["bytes"] or value.hexdigest() != item["sha256"]:
            raise ValueError(f"Source size or SHA-256 differs: {item['path']}")
        if not reuse:
            _reject_aliases(target)
            try:
                if os.name == "nt":
                    temporary.rename(target)  # Windows rename refuses an existing target.
                else:
                    os.link(temporary, target)  # POSIX link publishes without overwrite.
            except FileExistsError:
                _check_file(target, item)
                return False
            return True
        return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stage_files(source, dest, entries, zip_prefix=""):
    """Copy only verified inventory files, accepting a ZIP or extracted input tree."""
    source = Path(source).absolute()
    _reject_aliases(source)
    entries = _entries(entries)
    prefix = ""
    if zip_prefix:
        prefix = _portable(zip_prefix[:-1] if zip_prefix.endswith("/") else zip_prefix).as_posix() + "/"
    dest = ensure_real_directory(Path(dest).absolute())
    targets = {item["path"]: _inside(dest, item["path"]) for item in entries}
    existing = set()
    for item in entries:
        target = targets[item["path"]]
        if target.exists():
            _check_file(target, item)
            existing.add(item["path"])
    needed = sum(item["bytes"] for item in entries if item["path"] not in existing)
    if shutil.disk_usage(dest).free < needed + RESERVE_BYTES:
        raise RuntimeError("Not enough free space for pending inputs and the 2 GiB reserve.")
    archive = None
    try:
        if source.is_dir():
            sources = {item["path"]: _inside(source, prefix + item["path"], source=True) for item in entries}
            for item in entries:
                if sources[item["path"]].stat().st_size != item["bytes"]:
                    raise ValueError(f"Source size differs: {item['path']}")
        elif source.is_file():
            archive = ZipFile(source)
            members = _zip_files(archive)
            if set(members) != {prefix + item["path"] for item in entries}:
                raise ValueError("ZIP files do not exactly match the verified input inventory.")
            if any(members[prefix + item["path"]].file_size != item["bytes"] for item in entries):
                raise ValueError("ZIP member size differs from the verified inventory.")
        else:
            raise FileNotFoundError(source)
        copied = 0
        for item in entries:
            name = item["path"]
            opener = (lambda member=members[prefix + name]: archive.open(member)) if archive is not None else (
                lambda path=sources[name]: path.open("rb"))
            copied += int(_read_and_copy(opener, item, targets[name], reuse=name in existing))
    finally:
        if archive is not None:
            archive.close()
    return {"files": len(entries), "verified_bytes": sum(item["bytes"] for item in entries),
            "copied_files": copied, "reused_files": len(entries) - copied,
            "source_format": "directory" if source.is_dir() else "zip", "source": str(source),
            "destination": str(dest), "file_sha256": {item["path"]: item["sha256"] for item in entries}}


def _allowed_run_file(name):
    return name in RUN_REQUIRED | {".gitignore"} or re.fullmatch(r"event_counts_session_\d{2}\.csv", name) is not None


def _validate_run_json(metadata_raw, config_raw, expected_signature, config_sha256):
    metadata = json.loads(metadata_raw)
    config = json.loads(config_raw)
    try:
        payload = {key: metadata[key] for key in PAYLOAD_KEYS}
    except (KeyError, TypeError) as error:
        raise ValueError("Run metadata lacks its controlled signature fields.") from error
    observed = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if (not isinstance(config, dict) or metadata.get("source_status") != "REAL_CONTROLLED_DSEC_MOD_TRAINING"
            or metadata.get("trial_id") != "faster_reference" or metadata.get("test_evaluation") != "NOT_RUN"
            or observed != expected_signature or metadata.get("run_signature") != expected_signature
            or metadata.get("config_sha256") != config_sha256
            or hashlib.sha256(config_raw).hexdigest() != config_sha256):
        raise ValueError("Run signature, configuration or reference identity differs.")
    return metadata


def import_resume(source, run_dir, expected_signature, config_sha256):
    """Import one reference snapshot, or retain the valid run already in working."""
    run_dir = Path(run_dir).absolute()
    _reject_aliases(run_dir)
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError("The run destination must be a directory.")
    if run_dir.exists() and any(run_dir.iterdir()):
        for name in RUN_REQUIRED:
            path = _inside(run_dir, name, source=True)
            if path.stat().st_size == 0:
                raise ValueError(f"Existing run core file is empty: {path}")
        if any((run_dir / name).stat().st_size > MAX_RUN_JSON_BYTES
               for name in ("run_metadata.json", "run_config.json")):
            raise ValueError("Existing signed JSON files exceed the expected bounds.")
        _validate_run_json((run_dir / "run_metadata.json").read_bytes(), (run_dir / "run_config.json").read_bytes(),
                           expected_signature, config_sha256)
        retained = {}
        for path in run_dir.iterdir():
            if _allowed_run_file(path.name):
                _inside(run_dir, path.name, source=True)
                retained[path.name] = sha256_file(path)
        return {"reused_existing_run": True, "source_ignored_for_existing_run": True,
                "run_dir": str(run_dir), "run_signature": expected_signature, "file_sha256": retained}
    source = Path(source).absolute()
    _reject_aliases(source)
    archive = None
    try:
        if source.is_dir():
            names = [path.name for path in source.iterdir()]
            if any(not _allowed_run_file(name) for name in names) or not RUN_REQUIRED <= set(names):
                raise ValueError("Extracted run contains unexpected or missing files.")
            paths = {name: _inside(source, name, source=True) for name in names}
            if (any(paths[name].stat().st_size == 0 for name in RUN_REQUIRED)
                    or sum(path.stat().st_size for path in paths.values()) > MAX_RUN_BYTES
                    or any(paths[name].stat().st_size > MAX_RUN_JSON_BYTES for name in ("run_metadata.json", "run_config.json"))):
                raise ValueError("Reference run or signed JSON files exceed the expected bounds.")
            read = lambda name: paths[name].read_bytes()
            entries = [{"path": name, "bytes": paths[name].stat().st_size, "sha256": sha256_file(paths[name])}
                       for name in sorted(names)]
            prefix = ""
        else:
            archive = ZipFile(source)
            members = _zip_files(archive)
            if any(len(PurePosixPath(name).parts) != 2 or PurePosixPath(name).parts[0] != RUN_NAME for name in members):
                raise ValueError("Reference ZIP must contain one controlled_faster_reference_v1 prefix.")
            names = {PurePosixPath(name).name for name in members}
            if any(not _allowed_run_file(name) for name in names) or not RUN_REQUIRED <= names:
                raise ValueError("Reference ZIP contains unexpected or missing files.")
            if (any(members[f"{RUN_NAME}/{name}"].file_size == 0 for name in RUN_REQUIRED)
                    or sum(info.file_size for info in members.values()) > MAX_RUN_BYTES
                    or any(members[f"{RUN_NAME}/{name}"].file_size > MAX_RUN_JSON_BYTES
                           for name in ("run_metadata.json", "run_config.json"))):
                raise ValueError("Reference run or signed JSON files exceed the expected bounds.")
            read = lambda name: archive.read(members[f"{RUN_NAME}/{name}"])
            entries = []
            for name in sorted(names):
                digest = hashlib.sha256()
                info = members[f"{RUN_NAME}/{name}"]
                with archive.open(info) as stream:
                    for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
                        digest.update(block)
                entries.append({"path": name, "bytes": info.file_size, "sha256": digest.hexdigest()})
            prefix = RUN_NAME
        _validate_run_json(read("run_metadata.json"), read("run_config.json"), expected_signature, config_sha256)
    finally:
        if archive is not None:
            archive.close()
    result = stage_files(source, run_dir, entries, zip_prefix=prefix)
    return {**result, "reused_existing_run": False, "run_dir": str(run_dir), "run_signature": expected_signature}
