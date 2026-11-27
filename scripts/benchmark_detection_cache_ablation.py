"""Paired cache/reopened full detection pipelines on frozen validation inputs."""

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_detection_latency as native
from pfe_events.io import DsecReaderCache, load_rectify_map, read_dsec_window
from pfe_events.mod_data import _manifest_split
from pfe_events.rectification import rectify_events
from pfe_events.representations import event_frame
from predict_mod_detector import load_selected_model, verify_manifest_inputs
from train_detection import atomic_json, _versions

CONFIG_SHA256 = "34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387"
MODES = ("reopened", "cached")
STAGES = ("read_slice_ms", "map_io_ms", "rectification_ms", "representation_ms", "transfer_ms",
          "model_ms", "postprocess_ms", "total_calc_ms", "estimated_effective_ms")


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def measure_pipeline(row, config, method, model, device, reader=None):
    """Keep native stage boundaries and total; return parity data outside timing."""
    representation, shape = config["event_representation"], tuple(config["image_size"])
    threshold = next(item["score_threshold"] for item in config["detectors"] if item["model"] == method)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    begin = perf_counter_ns()
    end, window = row["t_end_us"], representation["window_us"]
    raw, read_ms = native.timed(lambda: read_dsec_window(row["event_path"], end-window, end)
                              if reader is None else reader.read_window(row["event_path"], end-window, end))
    mapping, map_ms = native.timed(lambda: load_rectify_map(row["rectify_map_path"])
                                  if reader is None else reader.load_map(row["rectify_map_path"]))
    (events, stats), rectification_ms = native.timed(lambda: rectify_events(raw, mapping, image_size=shape))
    frame, representation_ms = native.timed(lambda: event_frame(events, end, image_size=shape,
                                                c_max=representation["c_max"], tau_us=representation["tau_us"]))
    image, transfer_ms = native.timed(lambda: torch.from_numpy(frame).to(device), device)
    outputs, model_ms = native.timed(lambda: model([image]), device)
    if len(outputs) != 1:
        raise ValueError("Batch-one inference must produce exactly one prediction.")
    prediction, postprocess_ms = native.timed(lambda: native.host_prediction(outputs[0], threshold), device)
    total_ms = (perf_counter_ns()-begin) / 1e6
    measured = {"read_slice_ms": read_ms, "map_io_ms": map_ms, "rectification_ms": rectification_ms,
                "representation_ms": representation_ms, "transfer_ms": transfer_ms,
                "model_ms": model_ms, "postprocess_ms": postprocess_ms, "total_calc_ms": total_ms,
                "estimated_effective_ms": window/1000 + total_ms,
                "raw_event_count": len(raw["t"]), "event_count": len(events["t"]),
                "dropped_event_count": stats["dropped_count"], "prediction_count": len(prediction["boxes"])}
    return (raw, events, frame, prediction, stats), measured


def parity_signature(values):
    """Fingerprint arrays after timing, preserving dtypes/shapes and rectification stats."""
    signature = sha256()
    for group in (values[0], values[1], {"frame": values[2]}, values[3]):
        for key, value in sorted(group.items()):
            array = np.asarray(value)
            signature.update(json.dumps([key, array.dtype.str, list(array.shape)]).encode())
            signature.update(array.tobytes(order="C"))
    signature.update(json.dumps(values[4], sort_keys=True).encode())
    return signature.hexdigest()


def require_equal(left, right):
    for lgroup, rgroup in ((left[0], right[0]), (left[1], right[1]),
                           ({"frame": left[2]}, {"frame": right[2]}), (left[3], right[3])):
        if lgroup.keys() != rgroup.keys():
            raise ValueError("Pipeline parity fields differ.")
        for key in lgroup:
            lvalue, rvalue = np.asarray(lgroup[key]), np.asarray(rgroup[key])
            if lvalue.dtype != rvalue.dtype or not np.array_equal(lvalue, rvalue):
                raise ValueError(f"Cached pipeline differs for {key}.")
    if left[4] != right[4]:
        raise ValueError("Cached rectification accounting differs.")


def summarize(records, sample_count, repeats, warmup):
    """Require paired complete matrices; use measured per-request totals, not stage sums."""
    if (not records or any(isinstance(v, bool) or not isinstance(v, int) or v < 1
                           for v in (sample_count, repeats, warmup))):
        raise ValueError("Positive integer sampling parameters and records are required.")
    result = []
    for method, device in sorted({(r["method"], r["device"]) for r in records}):
        group = [r for r in records if (r["method"], r["device"]) == (method, device)]
        identities = {(r["sequence"], r["annotation_index"]) for r in group}
        actual = [(r["sequence"], r["annotation_index"], r["cycle"], r["mode"]) for r in group]
        expected = {(seq, index, cycle, mode) for seq, index in identities
                    for cycle in range(1, repeats+1) for mode in MODES}
        if (len(identities) != sample_count or len(actual) != sample_count*repeats*2
                or len(actual) != len(set(actual)) or set(actual) != expected
                or any(isinstance(r["cycle"], bool) or not isinstance(r["cycle"], int) for r in group)
                or {r["split"] for r in group} != {"validation"}
                or len({r["window_us"] for r in group}) != 1):
            raise ValueError("Require complete unique validation sample-cycle-mode pairs.")
        for seq, index in identities:
            for cycle in range(1, repeats+1):
                pair = [r for r in group if (r["sequence"], r["annotation_index"], r["cycle"]) == (seq,index,cycle)]
                if len({r["parity_sha256"] for r in pair}) != 1:
                    raise ValueError("Paired pipeline outputs do not match.")
        for mode in MODES:
            selected = [r for r in group if r["mode"] == mode]
            for stage in STAGES:
                values = np.asarray([r[stage] for r in selected], dtype=np.float64)
                if not np.isfinite(values).all() or np.any(values <= 0):
                    raise ValueError(f"Invalid stage duration: {stage}")
                result.append({"method": method, "device": device, "mode": mode, "stage": stage,
                               "window_us": group[0]["window_us"], "median_ms": float(np.median(values)),
                               "p95_ms": float(np.percentile(values, 95, method="linear")),
                               "measurement_count": len(values), "sample_count": sample_count,
                               "repeats": repeats, "warmup_per_mode": warmup, "batch_size": 1})
    return result


def load_inputs(args):
    root = Path(args.root).resolve()
    config_path = Path(args.config or root / "configs/phase4_final_evaluation.json")
    if digest(config_path) != CONFIG_SHA256:
        raise ValueError("Use the exact frozen evaluation configuration.")
    config = json.loads(config_path.read_bytes())
    manifest_path = Path(args.manifest or root / config["manifest"])
    rows, provenance = _manifest_split(manifest_path, "validation", require_rgb=False)
    manifest = json.loads(manifest_path.read_bytes())
    upstream = manifest.get("upstream_manifest_sha256", provenance["manifest_sha256"])
    if (upstream != config["source_manifest_sha256"] or len(rows) != 937
            or {r["sequence"] for r in rows} != {"zurich_city_00_a"}):
        raise ValueError("Use only the frozen 937-image validation split.")
    data_root = Path(args.data_root or config["data_root"]).resolve()
    if provenance["manifest_sha256"] != config["source_manifest_sha256"]:
        portable_path = root / "portable_validation_manifest.json"
        portable = json.loads(portable_path.read_bytes())
        expected = {(r["sequence"], r["annotation_index"]): r for r in portable["rows"] if r["split"] == "validation"}
        if set(expected) != {(r["sequence"], r["annotation_index"]) for r in rows}:
            raise ValueError("Portable validation identities differ.")
        for row in rows:
            ref = expected[row["sequence"], row["annotation_index"]]
            if any(row[k] != ref[k] for k in ("t_end_us", "original_image_index")):
                raise ValueError("Portable validation timestamps differ.")
            if any(Path(row[k]).resolve().relative_to(data_root).as_posix() != ref[k]
                   for k in ("annotation_path", "event_path", "rectify_map_path")):
                raise ValueError("Portable validation paths differ.")
    inventory_path = Path(args.data_inventory or root / "deliverables/ssdlite_colab/data_files_manifest.json")
    if not inventory_path.is_file() and args.data_inventory is None:
        inventory_path = root / "data_files_manifest.json"
    inventory = json.loads(inventory_path.read_bytes())
    if inventory["source_manifest_sha256"] != upstream:
        raise ValueError("Data inventory provenance differs.")
    return root, config, rows, provenance, data_root, inventory


def run(args):
    for value in (args.sample_count, args.repeats, args.warmup, args.threads):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Sampling and thread counts must be positive integers.")
    if len(set(args.methods)) != len(args.methods) or not args.methods:
        raise ValueError("Choose each selected detector once.")
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; historical measurements are preserved.")
    root, config, rows, provenance, data_root, inventory = load_inputs(args)
    selected, orders = native.select_samples(rows, args.sample_count, args.repeats, config["seed"])
    verified = verify_manifest_inputs(selected, data_root, inventory)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU measurements were made.")
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"]); torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True, exist_ok=False)
    records, checks, exact_pairs = [], [], 0
    metadata = {"status": "RUNNING", "source_status": "REAL_FROZEN_VALIDATION_PAIRED_CACHE_ABLATION",
                "created_utc": datetime.now(timezone.utc).isoformat(), "device": str(device),
                "config_sha256": CONFIG_SHA256, "manifest": provenance, "verified_inputs": verified,
                "sample_count": len(selected), "repeats": args.repeats, "warmup_per_mode": args.warmup,
                "requested_methods": args.methods,
                "hardware": native.hardware_info(), "versions": _versions(), "torch_threads": args.threads,
                "opencv_threads": 1, "batch_size": 1, "models": checks,
                "timed_scope": "Read/slice, map, rectification, representation, transfer, native model, filtered host prediction; excludes GT/metrics, hashes and parity checks.",
                "cache_scope": "Bounded process-local two-HDF5/two-map LRU; no frame/prediction cache; initialized per detector and populated by warmup.",
                "order": "Identical seeded sample permutations; alternating mode order by position/cycle.",
                "OS_cache": "Uncontrolled; checksums and warmups may warm filesystem caches; no cold disk claim.",
                "training": "NOT_RUN", "backward_calls": 0, "optimizer_updates": 0,
                "official_test_evaluated": False, "AP_computed": False,
                "effective_latency": "Observation window plus measured calculation only; not sensor/transport latency.",
                "source_sha256": {name: digest(ROOT/name) for name in (
                    "scripts/benchmark_detection_cache_ablation.py", "scripts/benchmark_detection_latency.py",
                    "scripts/predict_mod_detector.py", "src/pfe_events/io.py", "src/pfe_events/mod_data.py",
                    "src/pfe_events/representations.py", "src/pfe_events/rectification.py", "src/pfe_events/detection_models.py")}}
    atomic_json(output / "metadata.json", metadata)
    try:
        for method in args.methods:
            descriptor = next(item for item in config["detectors"] if item["model"] == method)
            model, check = load_selected_model(root, Path(args.checkpoint_dir)/descriptor["archive_file"], descriptor, device=str(device))
            if check["event_representation"] != config["event_representation"]:
                raise ValueError("Selected checkpoint representation differs.")
            checks.append(check)
            print(f"{method}: {args.warmup} warmup requests per mode", flush=True)
            with DsecReaderCache(2, 2) as reader, torch.inference_mode():
                for index in range(args.warmup):
                    row = selected[index % len(selected)]
                    plain, _ = measure_pipeline(row, config, method, model, str(device))
                    cached, _ = measure_pipeline(row, config, method, model, str(device), reader)
                    require_equal(plain, cached)
                for cycle, order in enumerate(orders, 1):
                    for position, index in enumerate(order):
                        row = selected[index]
                        modes = MODES if (cycle+position) % 2 == 0 else MODES[::-1]
                        pair = {}
                        for mode in modes:
                            result, measured = measure_pipeline(row, config, method, model, str(device), reader if mode == "cached" else None)
                            pair[mode] = result
                            records.append({"method": method, "device": str(device), "mode": mode,
                                            "split": "validation", "sequence": row["sequence"],
                                            "annotation_index": row["annotation_index"], "t_end_us": row["t_end_us"],
                                            "cycle": cycle, "window_us": config["event_representation"]["window_us"],
                                            "parity_sha256": parity_signature(result), **measured})
                        require_equal(pair["reopened"], pair["cached"]); exact_pairs += 1
                    atomic_json(output / "progress.json", {"status": "RUNNING", "method": method,
                                                          "completed_cycle": cycle, "exact_pairs": exact_pairs})
                    print(f"{method}: cycle {cycle}/{args.repeats}, exact pairs {exact_pairs}", flush=True)
            del model
            gc.collect()
            if device.type == "cuda": torch.cuda.empty_cache()
        if {r["method"] for r in records} != set(args.methods):
            raise ValueError("A requested detector has no complete measured series.")
        summary = summarize(records, args.sample_count, args.repeats, args.warmup)
        native.write_csv(output / "requests.csv", records)
        native.write_csv(output / "summary.csv", summary)
        metadata.update(status="COMPLETE", measured_requests=len(records), exact_pairs=exact_pairs,
                        selected_samples=[{k:r[k] for k in ("sequence","annotation_index","t_end_us")} for r in selected],
                        request_csv_sha256=digest(output/"requests.csv"), summary_csv_sha256=digest(output/"summary.csv"))
        atomic_json(output / "metadata.json", metadata)
        atomic_json(output / "progress.json", {"status": "COMPLETE", "measured_requests": len(records), "exact_pairs": exact_pairs})
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        if records: native.write_csv(output/"partial_requests.csv", records)
        metadata.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                        error_type=type(error).__name__, error=str(error), measured_requests=len(records), exact_pairs=exact_pairs)
        atomic_json(output/"metadata.json", metadata)
        atomic_json(output/"progress.json", {"status":metadata["status"], "error":str(error)})
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-inventory", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/metrics/priority_cache_pipeline_20261116")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--methods", nargs="+", choices=("ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"),
                        default=["ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"])
    parser.add_argument("--sample-count", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
