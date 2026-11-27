"""Recompute event stereo and compare windows on exactly the same valid pixels."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import io
import json
from numbers import Integral, Real
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfe_events.io import load_disparity_timeline, load_rectify_map, read_dsec_window
from pfe_events.rectification import rectify_events
from pfe_events.stereo import compute_sgbm, decode_gt_disparity, stereo_image
from pfe_events.stereo_metrics import _inputs, disparity_metrics

WINDOWS = (25000, 50000, 100000)


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def atomic_bytes(path, raw):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def compare_maps(gt, gt_valid, predictions):
    """Use one GT/prediction-valid intersection shared by all three windows.

    Values <= 0 and nonfinite values are invalid even if their external mask is
    true. Native disparity_metrics supplies the same numeric error conventions
    as the original experiment. A zero common count has undefined errors.
    """
    if set(predictions) != set(WINDOWS):
        raise ValueError("Exactly the declared 25/50/100 ms predictions are required")
    checked = {}
    common = None
    reference = reference_mask = None
    for window in WINDOWS:
        values, validity = predictions[window]
        prediction, reference, prediction_mask, reference_mask = _inputs(
            values, gt, validity, gt_valid)
        checked[window] = (prediction, prediction_mask)
        common = prediction_mask & reference_mask if common is None else common & prediction_mask
    rows = []
    for window, (prediction, _) in checked.items():
        native = disparity_metrics(prediction, reference, common, common)
        rows.append({"window_us": window, "image_pixel_count": int(reference.size),
                     "gt_valid_count": int(reference_mask.sum()), "common_pixel_count": int(common.sum()),
                     **{key: native[key] for key in ("sum_abs_error", "sum_squared_error", "mae_px", "rmse_px",
                                                     "bad1_count", "1pe_pct", "bad2_count", "2pe_pct", "bad3_count", "3pe_pct")}})
    return common, rows


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def aggregate_rows(rows):
    """Aggregate sums/counts and require the same timestamp and mask population."""
    groups = {window: [] for window in WINDOWS}
    identities, seen = {}, set()
    for row in rows:
        window = row["window_us"]
        if window not in groups:
            raise ValueError("Unexpected window")
        index, end = _count(row["gt_index"], "gt_index"), _count(row["end_us"], "end_us")
        image, gt, common = (_count(row[name], name) for name in
                             ("image_pixel_count", "gt_valid_count", "common_pixel_count"))
        if not common <= gt <= image:
            raise ValueError("Invalid common-mask coverage counts")
        key = (window, index)
        if key in seen:
            raise ValueError("Duplicate timestamp/window")
        seen.add(key)
        identity = (end, image, gt, common, row["mask_sha256"])
        if index in identities and identities[index] != identity:
            raise ValueError("Common-mask identity differs between windows")
        identities[index] = identity
        bad = [_count(row[f"bad{threshold}_count"], "bad_count") for threshold in (1, 2, 3)]
        if not common >= bad[0] >= bad[1] >= bad[2]:
            raise ValueError("Invalid error counts")
        sums = [row[key] for key in ("sum_abs_error", "sum_squared_error")]
        if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0 for value in sums):
            raise ValueError("Error sums must be finite nonnegative numbers")
        if not common and any(sums):
            raise ValueError("Empty common mask must have zero error sums")
        groups[window].append(row)
    index_sets = [{row["gt_index"] for row in group} for group in groups.values()]
    if not index_sets[0] or any(indices != index_sets[0] for indices in index_sets[1:]):
        raise ValueError("All windows must have exactly the same timestamp identities")
    output = []
    for window, group in groups.items():
        count = sum(row["common_pixel_count"] for row in group)
        gt = sum(row["gt_valid_count"] for row in group)
        pixels = sum(row["image_pixel_count"] for row in group)
        absolute = sum(row["sum_abs_error"] for row in group)
        squared = sum(row["sum_squared_error"] for row in group)
        result = {"source_status": "DSEC_REAL_COMMON_PIXEL_RECOMPUTATION", "sequence": "zurich_city_04_e",
                  "window_us": window, "evaluated_frames": len(group), "image_pixel_count": pixels,
                  "gt_valid_count": gt, "common_pixel_count": count,
                  "common_on_gt_pct": 100 * count / gt if gt else None,
                  "common_on_image_pct": 100 * count / pixels if pixels else None,
                  "sum_abs_error": absolute, "sum_squared_error": squared,
                  "mae_px": absolute / count if count else None,
                  "rmse_px": float(np.sqrt(squared / count)) if count else None}
        for threshold in (1, 2, 3):
            bad = sum(row[f"bad{threshold}_count"] for row in group)
            result[f"bad{threshold}_count"] = bad
            result[f"{threshold}pe_pct"] = 100 * bad / count if count else None
        output.append(result)
    return output


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def run(root, *, max_timestamps=None, suffix=""):
    root = Path(root).resolve()
    if not isinstance(suffix, str) or (suffix and not all(char.isalnum() or char in "_-" for char in suffix)):
        raise ValueError("suffix may contain only letters, digits, underscores or hyphens")
    outputs = {
        "per_timestamp": root / f"results/metrics/priority_stereo_common_per_timestamp{suffix}.csv",
        "summary": root / f"results/metrics/priority_stereo_common_summary{suffix}.csv",
        "masks": root / f"results/metrics/priority_stereo_common_masks{suffix}.npz",
        "report": root / f"results/reports/priority_stereo_common_analysis{suffix}.json",
        "progress": root / f"results/reports/priority_stereo_common_progress{suffix}.json",
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Choose a new suffix; all historical and existing outputs are preserved")
    config_path = root / "configs/phase3_stereo.json"
    metadata_path = root / "results/reports/phase3_metadata.json"
    historical_csv = root / "results/metrics/phase3_per_timestamp.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    historical = json.loads(metadata_path.read_text(encoding="utf-8"))
    if config != historical["config"] or tuple(config["windows_us"]) != WINDOWS or config["sequence"] != "zurich_city_04_e":
        raise ValueError("Expected the unchanged historical three-window case-study configuration")
    indices = historical["evaluated_gt_indices"]
    if max_timestamps is not None:
        if isinstance(max_timestamps, bool) or not isinstance(max_timestamps, int) or not 1 <= max_timestamps <= len(indices):
            raise ValueError("max_timestamps must select a positive prefix of the historical subset")
        indices = indices[:max_timestamps]
    with historical_csv.open(encoding="utf-8-sig", newline="") as stream:
        old = {(int(row["window_us"]), int(row["gt_index"])): row for row in csv.DictReader(stream)}
    sequence = root / "data/DSEC/train" / config["sequence"]
    gt_paths, timestamps, _, _ = load_disparity_timeline(sequence)
    maps = {side: load_rectify_map(sequence / f"events/{side}/rectify_map.h5") for side in ("left", "right")}
    event_paths = {side: sequence / f"events/{side}/events.h5" for side in maps}
    input_paths = [config_path, metadata_path, historical_csv, sequence / "calibration/cam_to_cam.yaml",
                   sequence / "disparity/timestamps.txt", sequence / "images/timestamps.txt",
                   *(sequence / f"events/{side}/rectify_map.h5" for side in maps), *event_paths.values(),
                   *(gt_paths[index] for index in indices)]
    input_hashes = {path.relative_to(root).as_posix(): digest(path) for path in input_paths}
    sources = [Path(__file__), *(root / "src/pfe_events" / name for name in
                                ("io.py", "rectification.py", "representations.py", "stereo.py", "stereo_metrics.py"))]
    source_hashes = {path.relative_to(root).as_posix(): digest(path) for path in sources}
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(config["opencv_threads"])
    cv2.setRNGSeed(config["seed"])
    rows, masks, parity_checks = [], [], 0
    started = time.perf_counter()
    progress = {"status": "RUNNING", "total_timestamps": len(indices), "completed_timestamps": 0}
    atomic_json(outputs["progress"], progress)
    try:
        for number, index in enumerate(indices, 1):
            end = int(timestamps[index])
            gt, valid_gt = decode_gt_disparity(cv2.imread(str(gt_paths[index]), cv2.IMREAD_UNCHANGED))
            predictions, hashes = {}, {}
            for window in WINDOWS:
                images = {}
                for side in maps:
                    raw = read_dsec_window(event_paths[side], end - window, end)
                    rectified, _ = rectify_events(raw, maps[side])
                    images[side] = stereo_image(rectified, end, tau_us=config["tau_us"])
                pred, valid_pred = compute_sgbm(images["left"], images["right"], config["sgbm"])
                predictions[window] = (pred, valid_pred)
                hashes[window] = sha256(pred.tobytes() + np.packbits(valid_pred, bitorder="little").tobytes()).hexdigest()
                conditional = disparity_metrics(pred, gt, valid_pred, valid_gt)
                prior = old[window, index]
                keys = ("gt_valid_count", "pred_valid_count", "intersection_count", "bad1_count", "bad2_count",
                        "bad3_count", "sum_abs_error", "sum_squared_error")
                if any(float(conditional[key]) != float(prior[key]) for key in keys):
                    raise ValueError(f"Recomputed conditional results differ from history at window={window}, GT={index}")
                parity_checks += 1
            mask, metrics = compare_maps(gt, valid_gt, predictions)
            packed = np.packbits(mask, bitorder="little")
            mask_hash = sha256(packed.tobytes()).hexdigest()
            masks.append(packed)
            for result in metrics:
                rows.append({"source_status": "DSEC_REAL_COMMON_PIXEL_RECOMPUTATION", "sequence": config["sequence"],
                             "gt_index": index, "gt_png_id": int(gt_paths[index].stem), "end_us": end,
                             "mask_sha256": mask_hash, "prediction_sha256": hashes[result["window_us"]], **result})
            progress.update(completed_timestamps=number, elapsed_seconds=time.perf_counter() - started)
            if number == 2 or number % 20 == 0 or number == len(indices):
                atomic_json(outputs["progress"], progress)
                print(json.dumps({**progress, "estimated_total_seconds": progress["elapsed_seconds"] / number * len(indices)}), flush=True)
        summary = aggregate_rows(rows)
        atomic_bytes(outputs["per_timestamp"], csv_bytes(rows))
        atomic_bytes(outputs["summary"], csv_bytes(summary))
        buffer = io.BytesIO()
        np.savez_compressed(buffer, masks_packed=np.stack(masks), image_shape=np.array(gt.shape),
                            gt_indices=np.array(indices), end_us=timestamps[indices], bitorder=np.array("little"))
        atomic_bytes(outputs["masks"], buffer.getvalue())
        report = {"status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "One original DSEC training-sequence case study; same pixels across all three windows, no training.",
                  "source_status": "DSEC_OFFICIAL_REAL_DATA", "sequence": config["sequence"], "config": config,
                  "evaluated_gt_indices": indices, "common_mask": "GT_valid AND pred25_valid AND pred50_valid AND pred100_valid, finite positive values",
                  "aggregation": "Pixel sums/counts before division; no average of frame means",
                  "undefined_denominator": "null JSON / empty CSV", "input_sha256": input_hashes, "source_sha256": source_hashes,
                  "conditional_replay_checks_exact": parity_checks, "recomputed_sgbm_maps": parity_checks,
                  "masks_archive": str(outputs["masks"].relative_to(root)), "masks_encoding": "np.packbits with bitorder=little, unpack and reshape to image_shape",
                  "prediction_hash_encoding": "float32 disparity C bytes including NaN invalids, followed by little-bitorder packed validity mask",
                  "full_prediction_maps_archived": False, "summary": summary,
                  "versions": {name: importlib.metadata.version(name) for name in ("numpy", "opencv-python-headless", "h5py", "hdf5plugin")},
                  "no_training": True, "official_test_read": False, "official_dsec_benchmark_result": False,
                  "limitations": ["Common valid pixels are a selected subset, not dense benchmark performance.",
                                  "This computes conditional disparity errors on a fixed mask, not depth or moving-object detection.",
                                  "No second sequence or RGB comparison is included."],
                  "output_sha256": {name: digest(path) for name, path in outputs.items() if name in ("summary", "per_timestamp", "masks")}}
        atomic_json(outputs["report"], report)
        progress.update(status="COMPLETE", elapsed_seconds=time.perf_counter() - started)
        atomic_json(outputs["progress"], progress)
        print(json.dumps({"status": "COMPLETE", "summary": summary}), flush=True)
        return report
    except (Exception, KeyboardInterrupt) as error:
        progress.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                        error_type=type(error).__name__, error=str(error))
        atomic_json(outputs["progress"], progress)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--max-timestamps", type=int, default=None)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if args.suffix and not all(char.isalnum() or char in "_-" for char in args.suffix):
        raise ValueError("suffix may contain only letters, digits, underscores or hyphens")
    run(args.root, max_timestamps=args.max_timestamps, suffix=args.suffix)
