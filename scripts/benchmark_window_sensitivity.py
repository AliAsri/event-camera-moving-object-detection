"""Measure CPU validation latency at 5/10/20 ms with frozen 10 ms detector weights."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import random

import cv2
import numpy as np
import torch

from benchmark_detection_latency import (
    ROOT, _manifest_split, _versions, atomic_json, hardware_info, load_mod_boxes,
    load_selected_model, make_target, measure_one, select_samples, sha256_file,
    summarize, verify_manifest_inputs, write_csv,
)


WINDOWS_US = (5000, 10000, 20000)
METHODS = ("baseline_active_regions", "ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn")


def runtime_config(frozen, window_us):
    """Change only the observation duration; preserve the caller's frozen config."""
    if window_us not in WINDOWS_US:
        raise ValueError("This sensitivity benchmark supports only 5000, 10000 and 20000 us")
    if (frozen["status"] != "FROZEN_ON_VALIDATION"
            or frozen["event_representation"] != {"window_us": 10000, "tau_us": 10000.0, "c_max": 12.0}):
        raise ValueError("Expected the frozen 10 ms reference representation")
    thresholds = {item["model"]: item["score_threshold"] for item in frozen["detectors"]}
    if (frozen["baseline"]["score_threshold"] != 0.9
            or thresholds != {"ssdlite320": 0.2, "fasterrcnn_mobilenet_v3_large_fpn": 0.5}):
        raise ValueError("Keep the selected 10 ms operating thresholds unchanged")
    actual = deepcopy(frozen)
    actual["event_representation"]["window_us"] = window_us
    return actual


def summarize_windows(records, metadata_ref, sample_count, repeats, warmup):
    """Call the reference summary independently for each observation duration."""
    if {row['window_us'] for row in records} != set(WINDOWS_US):
        raise ValueError('Expected all three observation windows, without unknown durations')
    methods = {(row['method'], row['device']) for row in records}
    result = []
    for window_us in WINDOWS_US:
        selected = [row for row in records if row["window_us"] == window_us]
        if {(row['method'], row['device']) for row in selected} != methods:
            raise ValueError('Each observation window must contain the same method/device groups')
        result.extend(summarize(selected, metadata_ref, sample_count, repeats, warmup))
    return result


def load_validation(root, config, manifest_path, inventory_path, data_root):
    rows, manifest_info = _manifest_split(manifest_path, "validation", require_rgb=False)
    raw_manifest = json.loads(Path(manifest_path).read_bytes())
    source_sha = raw_manifest.get("upstream_manifest_sha256", manifest_info["manifest_sha256"])
    if source_sha != config["source_manifest_sha256"]:
        raise ValueError("Validation inputs must derive from the frozen source manifest")
    if len(rows) != 937 or {row["sequence"] for row in rows} != {"zurich_city_00_a"}:
        raise ValueError("Expected the original 937 validation identities")
    portable_path = root / "portable_validation_manifest.json"
    if portable_path.is_file():
        portable = json.loads(portable_path.read_bytes())
        expected = {(row["sequence"], row["annotation_index"]): row for row in portable["rows"]}
        if (len(expected) != len(rows)
                or any(row["split"] != "validation" for row in portable["rows"])
                or set(expected) != {(row["sequence"], row["annotation_index"]) for row in rows}):
            raise ValueError("Validation identities differ from the original portable manifest")
        for row in rows:
            original = expected[row["sequence"], row["annotation_index"]]
            if any(row[key] != original[key] for key in ("t_end_us", "original_image_index")):
                raise ValueError("A validation identity or timestamp has changed")
            for key in ("annotation_path", "event_path", "rectify_map_path"):
                if Path(row[key]).resolve().relative_to(data_root).as_posix() != original[key]:
                    raise ValueError("A validation input binding has changed")
    elif manifest_info["manifest_sha256"] != config["source_manifest_sha256"]:
        raise ValueError("Rebased manifests require the original portable validation manifest")
    inventory = json.loads(Path(inventory_path).read_bytes())
    if inventory["source_manifest_sha256"] != source_sha:
        raise ValueError("The input inventory has a different source manifest")
    return rows, manifest_info, inventory


def run_benchmark(args):
    if any(isinstance(value, bool) or value < 1
           for value in (args.sample_count, args.repeats, args.warmup, args.threads)):
        raise ValueError("sample_count, repeats, warmup and threads must be positive")
    root = Path(args.root).resolve()
    config_path = args.config or root / "configs/phase4_final_evaluation.json"
    frozen_raw = Path(config_path).read_bytes()
    frozen = json.loads(frozen_raw)
    actual_configs = {window: runtime_config(frozen, window) for window in WINDOWS_US}
    manifest_path = args.manifest or root / frozen["manifest"]
    inventory_path = args.data_inventory or root / "deliverables/ssdlite_colab/data_files_manifest.json"
    data_root = Path(args.data_root or frozen["data_root"]).resolve()
    rows, manifest_info, inventory = load_validation(root, frozen, manifest_path, inventory_path, data_root)
    selected, orders = select_samples(rows, args.sample_count, args.repeats, frozen["seed"])
    output = Path(args.output_dir or root / "results/metrics/phase5_window_latency_cpu").resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Use a new empty directory to preserve previous window measurements")
    random.seed(frozen["seed"])
    np.random.seed(frozen["seed"])
    torch.manual_seed(frozen["seed"])
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    records, models = [], []
    total = len(METHODS) * len(WINDOWS_US) * len(selected) * args.repeats
    metadata_ref = str(output / "latency_metadata.json")
    metadata = {
        "status": "RUNNING", "source_status": "REAL_DSEC_MOD_VALIDATION_WINDOW_SENSITIVITY_LATENCY",
        "created_utc": datetime.now(timezone.utc).isoformat(), "device": "cpu",
        "seed": frozen["seed"], "seed_count": 1, "sequence_count": 1,
        "sample_count": len(selected), "repeats": args.repeats, "warmup": args.warmup,
        "batch_size": 1, "selected_methods": list(METHODS), "actual_windows_us": list(WINDOWS_US),
        "reference_window_us": 10000, "measurement_count_per_method_per_window": len(selected) * args.repeats,
        "total_measurements": total, "hardware": hardware_info(),
        "versions": {**_versions(), "python": platform.python_version(), "opencv": cv2.__version__},
        "torch_num_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "opencv_num_threads": cv2.getNumThreads(), "dtype": "float32", "autocast": False,
        "config_ref": str(config_path), "config_sha256": sha256(frozen_raw).hexdigest(),
        "frozen_config": frozen, "manifest": manifest_info,
        "runtime_event_representations": {str(window): actual_configs[window]["event_representation"]
                                          for window in WINDOWS_US},
        "controlled_change": "Only event_representation.window_us varies across 5000/10000/20000; "
                             "tau=10000, c_max=12, model weights and 10 ms operating thresholds stay fixed",
        "models": models, "script_sha256": sha256_file(Path(__file__)),
        "reference_benchmark_script_sha256": sha256_file(Path(__file__).with_name("benchmark_detection_latency.py")),
        "git_hash": "not_available",
        "selected_samples": [{key: row[key] for key in ("sequence", "annotation_index", "original_image_index", "t_end_us")}
                             for row in selected], "cycle_orders": orders,
        "quantile_method": "numpy percentile linear; pooled repeated requests, not independent images",
        "cache_policy": "Files reopened per request, including map; OS cache not flushed or controlled. "
                        "Input hash checks and warm-up precede measurements; not a cold-read benchmark.",
        "scopes": {
            "read_slice_ms": "HDF5 open/schema/index/coarse read/exact slicing/read fields/close; inseparable in current reader",
            "map_io_ms": "Open/read/decode/close rectify_map per request",
            "slicing_ms": "NOT_SEPARATED_INCLUDED_IN_read_slice_ms",
            "model_ms": "CPU connected components baseline; DL native transform/backbone/heads/NMS and native box rescaling",
            "native_NMS_ms": "NOT_SEPARATED_INCLUDED_IN_model_ms",
            "postprocess_ms": "Host output copy, remove zero-area boxes, unchanged 10 ms operating score filter",
            "evaluation_ms": "CPU operating matching only, AP disabled; excluded from total_calc_ms",
            "total_calc_ms": "Wall time read through host filtered predictions; includes timers; "
                             "excludes model/input verification, GT loading and evaluation",
            "estimated_effective_ms": "actual window_us/1000 + per-request total_calc_ms; estimated observation "
                                      "plus computation, not sensor/transport wall latency",
        },
        "optimizer_updates": 0, "backward_calls": 0, "test_evaluation": "NOT_RUN",
        "artifacts": {"samples": "latency_samples.csv", "summary": "latency_summary.csv"},
    }
    atomic_json(output / "progress.json", {"status": "VERIFYING_INPUTS", "total_measurements": total})
    atomic_json(output / "latency_metadata.json", metadata)
    try:
        metadata["verified_inputs"] = verify_manifest_inputs(selected, data_root, inventory)
        targets = [make_target(load_mod_boxes(row["annotation_path"]), frozen["image_size"]) for row in selected]
        descriptors = {item["model"]: item for item in frozen["detectors"]}
        for method in METHODS:
            model = None
            if method != "baseline_active_regions":
                descriptor = descriptors[method]
                model, provenance = load_selected_model(
                    root, Path(args.checkpoint_dir) / descriptor["archive_file"], descriptor, device="cpu")
                if provenance["event_representation"] != frozen["event_representation"]:
                    raise ValueError("Checkpoint training preprocessing differs from the frozen 10 ms reference")
                models.append({**provenance, "training_event_representation": provenance["event_representation"],
                               "actual_inference_windows_us": list(WINDOWS_US)})
            for window_us, actual in actual_configs.items():
                print(f"{method}, {window_us} us: warm-up {args.warmup} pipeline requests", flush=True)
                with torch.inference_mode():
                    for warmup_index in range(args.warmup):
                        index = warmup_index % len(selected)
                        measure_one(selected[index], targets[index], actual, method, model, "cpu")
                    for cycle, order in enumerate(orders, start=1):
                        for index in order:
                            row = selected[index]
                            # measure_one uses the reference timed() helper for every pipeline stage.
                            measured = measure_one(row, targets[index], actual, method, model, "cpu")
                            records.append({"method": method, "device": "cpu", "split": "validation",
                                            "sequence": row["sequence"], "annotation_index": row["annotation_index"],
                                            "original_image_index": row["original_image_index"], "t_end_us": row["t_end_us"],
                                            "window_us": window_us, "cycle": cycle, "seed": frozen["seed"],
                                            "batch_size": 1, **measured, "metadata_ref": metadata_ref})
                        atomic_json(output / "progress.json", {
                            "status": "RUNNING", "method": method, "window_us": window_us,
                            "completed_measurements": len(records), "total_measurements": total})
                        print(f"{method}, {window_us} us: {cycle * len(selected)}/{args.repeats * len(selected)} measured requests", flush=True)
            del model
            gc.collect()
        summary = summarize_windows(records, metadata_ref, len(selected), args.repeats, args.warmup)
        metadata.update(status="COMPLETE", completed_measurements=len(records),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        write_csv(output / "latency_samples.csv", records)
        write_csv(output / "latency_summary.csv", summary)
        atomic_json(output / "latency_metadata.json", metadata)
        atomic_json(output / "progress.json", {"status": "COMPLETE", "methods": len(METHODS),
                                               "windows_us": list(WINDOWS_US), "completed_measurements": len(records),
                                               "measurements_per_method_per_window": len(selected) * args.repeats})
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        status = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        metadata.update(status=status, completed_measurements=len(records),
                        error_type=type(error).__name__, error=str(error))
        if records:
            write_csv(output / "latency_samples.csv", records)
        atomic_json(output / "latency_metadata.json", metadata)
        atomic_json(output / "progress.json", {"status": status, "completed_measurements": len(records),
                                               "total_measurements": total, "error_type": type(error).__name__,
                                               "error": str(error)})
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-inventory", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-count", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    return parser


if __name__ == "__main__":
    run_benchmark(build_parser().parse_args())
