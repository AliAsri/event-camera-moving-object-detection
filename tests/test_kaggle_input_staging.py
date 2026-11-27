"""SYNTHETIC_TEST_ONLY: portable inputs and non-destructive Kaggle resume import."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import stat
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile, ZipInfo

import pytest

SPEC = importlib.util.spec_from_file_location("kaggle_input_staging_test",
    Path(__file__).resolve().parents[1] / "scripts/kaggle_input_staging.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def inventory(files):
    return [{"path": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest()} for name, raw in files.items()]


def tree(root, files):
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return root


def zip_file(path, files, prefix=""):
    with ZipFile(path, "w") as archive:
        for name, raw in files.items():
            archive.writestr(prefix + name, raw)
    return path


@pytest.fixture
def sample_run():
    config = b'{"dataset_root":"/content/dsec_mod"}\n'
    config_sha = sha256(config).hexdigest()
    payload = {key: {"synthetic": key} for key in MODULE.PAYLOAD_KEYS}
    payload.update(trial_id="faster_reference", config_sha256=config_sha)
    signature = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    metadata = {**payload, "source_status": "REAL_CONTROLLED_DSEC_MOD_TRAINING",
                "run_signature": signature, "test_evaluation": "NOT_RUN", "sessions": []}
    files = {"run_metadata.json": json.dumps(metadata).encode(), "run_config.json": config,
             "epochs.csv": b"epoch\n1\n2\n", "progress.json": b'{"completed_epochs":2}',
             "last.pt": b"SYNTHETIC_COMMITTED_EPOCH_2", "best.pt": b"SYNTHETIC_BEST_EPOCH_2",
             ".gitignore": b"*\n", "event_counts_session_00.csv": b"SYNTHETIC_TEST_ONLY"}
    return files, signature, config_sha


def test_zip_and_extracted_tree_stage_identical_files(tmp_path):
    files = {"nested/file.bin": b"expected", "empty.txt": b""}
    source = tree(tmp_path / "input", files)
    archive = zip_file(tmp_path / "input.zip", files, "outer/")
    first = MODULE.stage_files(source, tmp_path / "one", inventory(files))
    second = MODULE.stage_files(archive, tmp_path / "two", inventory(files), zip_prefix="outer")
    assert first["file_sha256"] == second["file_sha256"]
    assert first["copied_files"] == second["copied_files"] == 2
    assert all((tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes() == raw
               for name, raw in files.items())


def test_correct_existing_files_are_reused_and_source_still_checked(tmp_path):
    files = {"file.bin": b"expected"}
    source = tree(tmp_path / "source", files)
    target = tree(tmp_path / "dest", files)
    result = MODULE.stage_files(source, target, inventory(files))
    assert result["copied_files"] == 0 and result["reused_files"] == 1
    (source / "file.bin").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Source size or SHA"):
        MODULE.stage_files(source, target, inventory(files))
    assert (target / "file.bin").read_bytes() == b"expected"


def test_existing_mismatch_blocks_every_pending_write(tmp_path):
    files = {"first.bin": b"new", "keep.bin": b"approved"}
    source = tree(tmp_path / "source", files)
    dest = tree(tmp_path / "dest", {"keep.bin": b"modified"})
    with pytest.raises(ValueError, match="Existing file"):
        MODULE.stage_files(source, dest, inventory(files))
    assert not (dest / "first.bin").exists()
    assert (dest / "keep.bin").read_bytes() == b"modified"


def test_failed_copy_never_publishes_invalid_file_and_retains_verified_work(tmp_path):
    wanted = {"good.bin": b"good", "bad.bin": b"expected"}
    source = tree(tmp_path / "source", {"good.bin": b"good", "bad.bin": b"modified"})
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="Source size or SHA"):
        MODULE.stage_files(source, dest, inventory(wanted))
    assert (dest / "good.bin").read_bytes() == b"good"
    assert not (dest / "bad.bin").exists()
    assert not list(dest.rglob(".pfe-stage-*"))


def test_disk_reserve_checked_before_copy(tmp_path, monkeypatch):
    files = {"file.bin": b"expected"}
    source = tree(tmp_path / "source", files)
    monkeypatch.setattr(MODULE.shutil, "disk_usage", lambda _: SimpleNamespace(free=MODULE.RESERVE_BYTES + 7))
    with pytest.raises(RuntimeError, match="2 GiB reserve"):
        MODULE.stage_files(source, tmp_path / "dest", inventory(files))
    assert not (tmp_path / "dest/file.bin").exists()


@pytest.mark.parametrize("name", ["../outside.bin", "/outside.bin", "C:/outside.bin", "bad\\file.bin"])
def test_unsafe_inventory_paths_rejected(tmp_path, name):
    source = tree(tmp_path / "source", {"file.bin": b"safe"})
    with pytest.raises(ValueError):
        MODULE.stage_files(source, tmp_path / "dest", [{"path": name, "bytes": 4, "sha256": "a" * 64}])
    assert not (tmp_path / "dest").exists()


def test_zip_extra_member_rejected(tmp_path):
    archive = zip_file(tmp_path / "input.zip", {"file.bin": b"safe", "extra.bin": b"unexpected"})
    with pytest.raises(ValueError, match="exactly match"):
        MODULE.stage_files(archive, tmp_path / "dest", inventory({"file.bin": b"safe"}))
    assert not (tmp_path / "dest/file.bin").exists()


def test_zip_traversal_rejected_before_any_copy(tmp_path):
    archive = zip_file(tmp_path / "input.zip", {"file.bin": b"safe", "../outside.bin": b"bad"})
    with pytest.raises(ValueError):
        MODULE.stage_files(archive, tmp_path / "dest", inventory({"file.bin": b"safe"}))
    assert not (tmp_path / "outside.bin").exists()
    assert not (tmp_path / "dest/file.bin").exists()


def test_duplicate_zip_member_rejected(tmp_path):
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("file.bin", b"safe")
        with pytest.warns(UserWarning):
            stream.writestr("file.bin", b"safe")
    with pytest.raises(ValueError, match="Duplicate ZIP"):
        MODULE.stage_files(archive, tmp_path / "dest", inventory({"file.bin": b"safe"}))


def test_zip_symlink_rejected(tmp_path):
    archive = tmp_path / "input.zip"
    info = ZipInfo("file.bin")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(archive, "w") as stream:
        stream.writestr(info, b"elsewhere")
    with pytest.raises(ValueError, match="regular files"):
        MODULE.stage_files(archive, tmp_path / "dest", inventory({"file.bin": b"elsewhere"}))


def test_bad_zip_crc_rejected_without_publishing(tmp_path):
    archive = zip_file(tmp_path / "input.zip", {"file.bin": b"expected"})
    archive.write_bytes(archive.read_bytes().replace(b"expected", b"modified", 1))
    with pytest.raises(BadZipFile):
        MODULE.stage_files(archive, tmp_path / "dest", inventory({"file.bin": b"expected"}))
    assert not (tmp_path / "dest/file.bin").exists()
    assert not list((tmp_path / "dest").glob(".pfe-stage-*"))


def test_source_symlink_alias_rejected(tmp_path, monkeypatch):
    source = tree(tmp_path / "source", {"file.bin": b"safe"})
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == source / "file.bin" or original(path))
    with pytest.raises(ValueError, match="Symlink"):
        MODULE.stage_files(source, tmp_path / "dest", inventory({"file.bin": b"safe"}))


def test_real_directory_rejects_relative_or_resolved_alias(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="absolute"):
        MODULE.ensure_real_directory("relative")
    alias = tmp_path / "alias"
    original = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda path, *a, **kw: tmp_path / "physical" if path == alias else original(path, *a, **kw))
    with pytest.raises(ValueError, match="canonical real"):
        MODULE.ensure_real_directory(alias)
    assert not alias.exists()


def test_discovery_finds_extracted_nested_marker_and_prefers_unique_zip(tmp_path):
    extracted = tree(tmp_path / "input/extracted", {"configs/registry.json": b"marker"})
    assert MODULE.discover_source(tmp_path / "input", "code.zip", "configs/registry.json") == extracted.resolve()
    archive = zip_file(tmp_path / "input/code.zip", {"file": b"safe"})
    assert MODULE.discover_source(tmp_path / "input", "code.zip", "configs/registry.json") == archive.resolve()


def test_discovery_never_selects_between_multiple_archives(tmp_path):
    first = tmp_path / "input/one"; first.mkdir(parents=True)
    second = tmp_path / "input/two"; second.mkdir()
    zip_file(first / "code.zip", {"file": b"safe"})
    zip_file(second / "code.zip", {"file": b"safe"})
    with pytest.raises(ValueError, match="Multiple"):
        MODULE.discover_source(tmp_path / "input", "code.zip", "marker.json")
    assert MODULE.discover_source(tmp_path / "input", "code.zip", "marker.json", "two/code.zip") == (second / "code.zip").resolve()


def test_discovery_never_selects_between_multiple_directories(tmp_path):
    for name in ("one", "two"):
        tree(tmp_path / "input" / name, {"marker.json": b"marker"})
    with pytest.raises(ValueError, match="Expected one"):
        MODULE.discover_source(tmp_path / "input", "code.zip", "marker.json")


def test_discovery_override_cannot_escape_input_root(tmp_path):
    root = tmp_path / "input"; root.mkdir()
    outside = tree(tmp_path / "outside", {"marker.json": b"marker"})
    with pytest.raises(ValueError, match="input_root"):
        MODULE.discover_source(root, "code.zip", "marker.json", outside)


@pytest.mark.parametrize("kind", ["directory", "zip"])
def test_resume_import_zip_and_directory_preserve_verified_files(tmp_path, sample_run, kind):
    files, signature, config_sha = sample_run
    source = tree(tmp_path / "source", files) if kind == "directory" else zip_file(tmp_path / "run.zip", files, MODULE.RUN_NAME + "/")
    dest = tmp_path / "run"
    result = MODULE.import_resume(source, dest, signature, config_sha)
    assert result["reused_existing_run"] is False
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == files


def test_existing_advanced_run_is_never_replaced_by_old_snapshot(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    advanced = dict(files)
    advanced.update({"last.pt": b"SYNTHETIC_EPOCH_3", "epochs.csv": b"epoch\n1\n2\n3\n",
                     "progress.json": b'{"completed_epochs":3}'})
    metadata = json.loads(advanced["run_metadata.json"])
    metadata["sessions"].append({"session_index": 1})
    advanced["run_metadata.json"] = json.dumps(metadata).encode()
    dest = tree(tmp_path / "run", advanced)
    result = MODULE.import_resume(tmp_path / "old_snapshot_need_not_exist.zip", dest, signature, config_sha)
    assert result["reused_existing_run"] is True
    assert result["source_ignored_for_existing_run"] is True
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == advanced


def test_existing_wrong_signature_refused_without_restoring_old_run(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    source = tree(tmp_path / "source", files)
    wrong = dict(files)
    metadata = json.loads(wrong["run_metadata.json"]); metadata["run_signature"] = "0" * 64
    wrong["run_metadata.json"] = json.dumps(metadata).encode()
    dest = tree(tmp_path / "run", wrong)
    with pytest.raises(ValueError, match="signature"):
        MODULE.import_resume(source, dest, signature, config_sha)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == wrong


def test_existing_incomplete_directory_refused_without_copying(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    source = tree(tmp_path / "source", files)
    dest = tree(tmp_path / "run", {"last.pt": b"preserve"})
    with pytest.raises((FileNotFoundError, ValueError)):
        MODULE.import_resume(source, dest, signature, config_sha)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == {"last.pt": b"preserve"}


@pytest.mark.parametrize("mode", ["signature_field", "payload", "config_bytes"])
def test_incoming_signature_or_config_mismatch_never_copied(tmp_path, sample_run, mode):
    files, signature, config_sha = sample_run
    files = dict(files)
    if mode == "config_bytes":
        files["run_config.json"] += b" "
    else:
        metadata = json.loads(files["run_metadata.json"])
        metadata["run_signature" if mode == "signature_field" else "trial_id"] = "modified"
        files["run_metadata.json"] = json.dumps(metadata).encode()
    source = tree(tmp_path / "source", files)
    with pytest.raises(ValueError, match="signature"):
        MODULE.import_resume(source, tmp_path / "run", signature, config_sha)
    assert not (tmp_path / "run").exists()


def test_unknown_run_files_are_not_imported(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    source = tree(tmp_path / "source", {**files, "unexpected.py": b"never execute"})
    with pytest.raises(ValueError, match="unexpected"):
        MODULE.import_resume(source, tmp_path / "run", signature, config_sha)
    assert not (tmp_path / "run").exists()


def test_run_zip_requires_exact_single_reference_prefix(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    archive = zip_file(tmp_path / "run.zip", files, "wrong_run/")
    with pytest.raises(ValueError, match="controlled_faster_reference_v1"):
        MODULE.import_resume(archive, tmp_path / "run", signature, config_sha)


def test_empty_existing_destination_can_import(tmp_path, sample_run):
    files, signature, config_sha = sample_run
    source = tree(tmp_path / "source", files)
    dest = tmp_path / "run"; dest.mkdir()
    result = MODULE.import_resume(source, dest, signature, config_sha)
    assert result["reused_existing_run"] is False
    assert (dest / "last.pt").read_bytes() == files["last.pt"]
