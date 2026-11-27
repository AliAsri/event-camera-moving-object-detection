"""Export approved detector trials from the local project."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import zipfile

from colab_setup import CHUNK_BYTES, PATH_KEYS, sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables" / "ssdlite_colab"
NOTEBOOK = "05_ssdlite_colab_train.ipynb"
FASTER_RCNN_OUTPUT = ROOT / "deliverables" / "fasterrcnn_colab"
FASTER_RCNN_NOTEBOOKS = ("07_fasterrcnn_colab_lr0p005.ipynb", "08_fasterrcnn_colab_lr0p001.ipynb")


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def portable_inputs():
    config = json.loads((ROOT / "configs/phase4_detection.json").read_text(encoding="utf-8"))
    source = ROOT / config["manifest"]
    manifest = json.loads(source.read_text(encoding="utf-8"))
    data_root = Path(config["dataset_root"]).resolve(strict=True)
    windows_root = PureWindowsPath(data_root)
    files = {}
    rows = []
    for original in manifest["rows"]:
        if original["split"] not in ("train", "validation"):
            continue
        row = dict(original)
        for key in PATH_KEYS:
            relative = PureWindowsPath(row[key]).relative_to(windows_root)
            row[key] = relative.as_posix()
            if key != "rgb_path" and row[key] not in files:
                source_file = data_root.joinpath(*relative.parts).resolve(strict=True)
                if not source_file.is_relative_to(data_root) or not source_file.is_file():
                    raise ValueError(f"Input is outside the expected dataset root: {source_file}")
                files[row[key]] = source_file
        rows.append(row)
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "validation")}
    if counts != {"train": 9558, "validation": 937} or len(files) != 10517:
        raise ValueError(f"Unexpected approved inputs: {counts}, {len(files)} files")
    source_sha = sha256_file(source)
    normalization = json.loads((ROOT / "results/reports/dsec_mod_train_normalization.json").read_text())
    if normalization["manifest_sha256"] != source_sha or normalization["c_max"] != 12:
        raise ValueError("Train-only normalization does not match the source manifest")
    portable = {key: value for key, value in manifest.items() if key != "rows"}
    portable.update(path_style="relative_to_dataset_root", upstream_manifest_sha256=source_sha,
                    partition_counts=counts, c_max=12.0, rows=rows)
    return portable, dict(sorted(files.items()))


def build_data(portable, files, *, output=OUTPUT, archive_name="dsec_mod_trainval_inputs.zip",
               inventory_name="data_files_manifest.json"):
    output = Path(output)
    destination = output / archive_name
    inventory_path = output / inventory_name
    if destination.exists() and inventory_path.is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        if inventory["archive_bytes"] == destination.stat().st_size and inventory["source_manifest_sha256"] == portable["upstream_manifest_sha256"]:
            return inventory
        raise FileExistsError(f"Existing data export has different provenance: {destination}")
    if destination.exists():
        raise FileExistsError(f"Missing manifest for existing data export: {destination}")
    total = sum(path.stat().st_size for path in files.values())
    if shutil.disk_usage(output).free < total + 1024**3:
        raise RuntimeError(f"The data export requires {total:,} bytes plus workspace reserve")
    partial = destination.with_suffix(".zip.partial")
    entries = []
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, path in files.items():
            expected_size = path.stat().st_size
            if expected_size >= 100 * 1024**2:
                print(f"Packing {name} ({expected_size:,} bytes)", flush=True)
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as member:
                for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                    member.write(block)
                    digest.update(block)
                    size += len(block)
            if size != expected_size:
                raise RuntimeError(f"Source size changed during export: {path}")
            entries.append({"path": name, "bytes": size, "sha256": digest.hexdigest()})
    inventory = {"source_manifest_sha256": portable["upstream_manifest_sha256"],
                 "partition_counts": portable["partition_counts"], "total_input_bytes": total,
                 "archive_bytes": partial.stat().st_size, "files": entries}
    inventory_partial = inventory_path.with_suffix(".json.partial")
    dump_json(inventory_partial, inventory)
    inventory_partial.replace(inventory_path)
    partial.replace(destination)
    print(f"Data archive: {destination.stat().st_size:,} bytes, {len(entries):,} members", flush=True)
    return inventory


def build_code(portable, inventory, *, trial2=False, fasterrcnn=False, output=None):
    """Export code separately from the reusable data ZIP, optionally elsewhere."""
    approval = json.loads((ROOT / "docs/CHECKPOINT_3.json").read_text(encoding="utf-8"))
    if approval.get("status") != "APPROVED" or approval.get("training_enabled") is not False:
        raise ValueError("Export requires the approved checkpoint and a disabled local training gate")
    profile = json.loads((ROOT / "results/reports/phase4_pretrained_model_checks.json").read_text(encoding="utf-8"))
    weights = profile["backbone"]
    weight_source = ROOT / weights["cache_file"]
    if sha256_file(weight_source) != weights["sha256"]:
        raise ValueError("Backbone checksum mismatch")
    weight_name = f"model_cache/checkpoints/{weight_source.name}"
    modules = ("__init__", "detection_data", "detection_metrics", "detection_models", "detection_training",
               "mod_data", "io", "rectification", "representations")
    files = {f"src/pfe_events/{name}.py": ROOT / f"src/pfe_events/{name}.py" for name in modules}
    files.update({name: ROOT / name for name in ("configs/phase4_detection.json",
                  "docs/CHECKPOINT_3.json", "scripts/colab_setup.py", "scripts/train_detection.py",
                  "results/reports/dsec_mod_train_normalization.json", "results/reports/dsec_mod_train_area_bins.json")})
    if fasterrcnn:
        default_output = FASTER_RCNN_OUTPUT
        guide = ROOT / "docs/COLAB_FASTER_RCNN.md"
        notebooks = FASTER_RCNN_NOTEBOOKS
        archive_name = "pfe_fasterrcnn_colab.zip"
        guide_name = "LIRE_COLAB.md"
    else:
        default_output = OUTPUT
        guide = ROOT / ("docs/COLAB_SSDLITE_TRIAL02.md" if trial2 else "docs/COLAB_SSDLITE.md")
        notebooks = ("06_ssdlite_colab_lr0p001.ipynb" if trial2 else NOTEBOOK,)
        archive_name = "pfe_ssdlite_colab_trial02.zip" if trial2 else "pfe_ssdlite_colab.zip"
        guide_name = "LIRE_COLAB_TRIAL02.md" if trial2 else "LIRE_COLAB.md"
    files.update({weight_name: weight_source, "README.md": guide,
                  "requirements-colab.txt": ROOT / "requirements-colab-ssdlite.txt"})
    output = Path(output) if output is not None else default_output
    output.mkdir(parents=True, exist_ok=True)
    destination = output / archive_name
    partial = destination.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("portable_manifest.json", json.dumps(portable, indent=1))
        archive.writestr("data_files_manifest.json", json.dumps(inventory, indent=1))
        archive.writestr("weights_info.json", json.dumps({**weights, "cache_file": weight_name}, indent=1))
    partial.replace(destination)
    for notebook in notebooks:
        shutil.copy2(ROOT / "notebooks" / notebook, output / notebook)
    shutil.copy2(guide, output / guide_name)
    print(f"Code archive: {destination.stat().st_size:,} bytes", flush=True)
    return destination


def reuse_trainval_inputs():
    with zipfile.ZipFile(OUTPUT / "pfe_ssdlite_colab.zip") as first:
        portable = json.loads(first.read("portable_manifest.json"))
        inventory = json.loads(first.read("data_files_manifest.json"))
    inventory_path = OUTPUT / "data_files_manifest.json"
    data_archive = OUTPUT / "dsec_mod_trainval_inputs.zip"
    if (json.loads(inventory_path.read_text(encoding="utf-8")) != inventory
            or data_archive.stat().st_size != inventory["archive_bytes"]):
        raise ValueError("The existing data archive or its inventory differs from the first-trial package")
    return portable, inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true", help="Build only the ZIP64 inputs and checksum manifest")
    mode.add_argument("--trial2", action="store_true", help="Reuse the first trial's data ZIP and build only trial 2 code")
    mode.add_argument("--fasterrcnn", action="store_true", help="Reuse the data ZIP and export the two Faster R-CNN trials")
    parser.add_argument("--code-only", action="store_true", help="Reuse verified train/validation inputs without rebuilding data")
    parser.add_argument("--output-dir", type=Path, help="Code-kit output directory; the data ZIP stays in its original location")
    args = parser.parse_args(argv)
    if args.data_only and (args.code_only or args.output_dir is not None):
        parser.error("--data-only cannot be combined with --code-only or the code --output-dir")
    if args.trial2 or args.fasterrcnn or args.code_only:
        build_code(*reuse_trainval_inputs(), trial2=args.trial2, fasterrcnn=args.fasterrcnn, output=args.output_dir)
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        portable, files = portable_inputs()
        inventory = build_data(portable, files)
        if not args.data_only:
            build_code(portable, inventory, output=args.output_dir)


if __name__ == "__main__":
    main()
