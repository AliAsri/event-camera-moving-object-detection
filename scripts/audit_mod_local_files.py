"""Read-only inventory of user-provided MOD files, without data conversion."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import hashlib
import math
from pathlib import Path

import hdf5plugin  # Register filters before reading HDF5 metadata.
import h5py
from PIL import Image


def hdf5_metadata(path):
    if not path.is_file():
        return {"present": False}
    info = {"present": True, "bytes": path.stat().st_size, "datasets": {}}
    with h5py.File(path, "r") as handle:
        def visit(name, value):
            if isinstance(value, h5py.Dataset):
                item = {"shape": list(value.shape), "dtype": str(value.dtype),
                        "compression": value.compression}
                if name == "t_offset" and value.shape == ():
                    item["value"] = int(value[()])
                if name == "events/t" and len(value):
                    item.update(first=int(value[0]), last=int(value[-1]))
                info["datasets"][name] = item
        handle.visititems(visit)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    data_root = args.data_root.resolve(strict=True)
    records = []
    for split, relative in (("official_train_directory", "DSEC_MOD_training/training"),
                             ("official_test_directory", "DSEC_MOD_testing/testing")):
        folder = data_root / relative
        for sequence in sorted(path for path in folder.iterdir() if path.is_dir()):
            files = [path for path in sequence.rglob("*") if path.is_file()]
            labels = sorted((sequence / "gt_bb").glob("*.txt"))
            images = sorted((sequence / "rgb_calib").glob("*.png"))
            label_indices = {path.stem for path in labels}
            image_indices = {path.stem for path in images}
            shape = None
            if images:
                with Image.open(images[0]) as picture:
                    shape = {"width": picture.width, "height": picture.height, "mode": picture.mode}
            line_counts, column_counts = [], Counter()
            coordinate_min, coordinate_max = [None]*4, [None]*4
            invalid_xyxy_candidates = []
            all_integer = True
            for label in labels:
                lines = [line for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                line_counts.append(len(lines))
                for line in lines:
                    tokens = line.split()
                    column_counts[len(tokens)] += 1
                    try:
                        values = [float(token) for token in tokens]
                    except ValueError:
                        invalid_xyxy_candidates.append(label.name)
                        continue
                    if len(values) != 4 or not all(math.isfinite(value) for value in values):
                        invalid_xyxy_candidates.append(label.name)
                        continue
                    all_integer &= all(value.is_integer() for value in values)
                    for index, value in enumerate(values):
                        coordinate_min[index] = value if coordinate_min[index] is None else min(coordinate_min[index], value)
                        coordinate_max[index] = value if coordinate_max[index] is None else max(coordinate_max[index], value)
                    x1, y1, x2, y2 = values
                    if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480):
                        invalid_xyxy_candidates.append(label.name)
            records.append({
                "sequence": sequence.name, "directory_split": split, "path": str(sequence),
                "total_bytes": sum(path.stat().st_size for path in files),
                "file_suffix_counts": dict(Counter(path.suffix.lower() for path in files)),
                "annotations": len(labels), "rgb_calib_images": len(images),
                "first_annotation_stem": labels[0].stem if labels else None,
                "last_annotation_stem": labels[-1].stem if labels else None,
                "annotation_without_same_named_image": sorted(label_indices - image_indices),
                "image_without_same_named_annotation": sorted(image_indices - label_indices),
                "first_image_metadata": shape,
                "annotation_text_metadata": {
                    "nonempty_rows": sum(line_counts), "empty_annotation_files": line_counts.count(0),
                    "column_count_histogram": dict(column_counts), "all_values_integral": bool(all_integer),
                    "raw_column_minima": coordinate_min, "raw_column_maxima": coordinate_max,
                    "xyxy_candidate_invalid_files": sorted(set(invalid_xyxy_candidates)),
                    "interpretation": "Observed four columns are compatible with xyxy; units/edge convention require semantic and visual confirmation. No IDs or labels are present as extra columns.",
                },
                "event_hdf5": hdf5_metadata(sequence / "events/left/events.h5"),
                "rectification_hdf5": hdf5_metadata(sequence / "events/left/rectify_map.h5"),
                "other_files": [path.relative_to(sequence).as_posix() for path in files
                                if path.suffix.lower() not in (".txt", ".png", ".h5")],
            })
    train = [item["sequence"] for item in records if item["directory_split"] == "official_train_directory"]
    test = [item["sequence"] for item in records if item["directory_split"] == "official_test_directory"]
    validation = ["zurich_city_00_a"]
    if len(train) != 11 or len(test) != 5 or set(train) & set(test) or not set(validation) <= set(train):
        raise RuntimeError("Local inventory differs from the proposed sequence split; inspect before configuring.")
    rights = [str(path) for path in data_root.rglob("*") if path.is_file() and
              any(word in path.name.lower() for word in ("licen", "copying", "notice", "terms", "permission", "readme"))]
    prototype = next(item for item in records if item["sequence"] == "zurich_city_04_e")
    comparison = {"sequence": "zurich_city_04_e", "status": "NOT_AVAILABLE"}
    original = project / "data/DSEC/train/zurich_city_04_e"
    if (original / "events/left/events.h5").is_file():
        def sha256(path):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        comparison["status"] = "CONTENT_HASH_COMPARISON_ONLY"
        comparison["files"] = []
        for relative in ("events/left/events.h5", "events/left/rectify_map.h5"):
            mod_hash = sha256(Path(prototype["path"]) / relative)
            dsec_hash = sha256(original / relative)
            comparison["files"].append({"relative_path": relative, "mod_sha256": mod_hash,
                                        "original_dsec_sha256": dsec_hash, "byte_identical": mod_hash == dsec_hash})
        timestamps = (original / "images/timestamps.txt").read_text().splitlines()
        comparison["original_image_timestamp_count"] = len(timestamps)
        comparison["mod_annotation_count"] = prototype["annotations"]
        comparison["mod_first_last_stems"] = [prototype["first_annotation_stem"], prototype["last_annotation_stem"]]
        comparison["mapping_status"] = "ANNOTATION_INDEX_TO_TIMESTAMP_NOT_VERIFIED"
        comparison["note"] = "Identical event bytes do not establish which RGB timestamp belongs to each MOD annotation. No timestamp shift or frame-rate mapping is assumed."
    report = {
        "source_status": "USER_PROVIDED_REAL_DSEC_MOD_READ_ONLY_METADATA",
        "created_utc": datetime.now(timezone.utc).isoformat(), "client_date": "2026-11-06",
        "data_root": str(data_root), "raw_files_modified": False, "dataset_downloaded_by_this_run": False,
        "raw_files_copied": False, "event_frames_generated": False, "optimizer_updates": 0,
        "total_bytes": sum(item["total_bytes"] for item in records),
        "total_annotations": sum(item["annotations"] for item in records),
        "sequences": records, "rights_or_readme_files": rights,
        "original_dsec_prototype_comparison": comparison,
        "split": {"status": "LOCAL_DIRECTORY_INVENTORY_VERIFIED_OFFICIAL_COUNTS_MATCH",
                  "source": "user-provided folders; no official archive checksum supplied",
                  "official_train_directory_sequences": train,
                  "train_sequences": [name for name in train if name not in validation],
                  "validation_sequences": validation, "test_sequences": test,
                  "test_annotations_used_for_tuning": False},
        "limitations": ["Metadata inspection does not resolve dataset usage rights.",
                        "Equal annotation/image stems do not prove the event timestamp mapping.",
                        "No real boxes converted, normalization fitted or Event Frames produced."],
    }
    destination = project / "results/reports/dsec_mod_local_inventory.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination.relative_to(project)), "sequences": len(records),
                      "bytes": report["total_bytes"], "annotations": report["total_annotations"],
                      "rights_or_readme_files": rights, "split": report["split"]}, indent=2))


if __name__ == "__main__":
    main()
