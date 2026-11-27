"""Compare the active-region baseline and selected detectors on DSEC-MOD validation."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import platform
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfe_events.detection_metrics import evaluate_detection


SCORE_THRESHOLDS = (.001, .01, .025, .05, .10, .20, .35, .50, .65, .75, .80, .85, .90, .95, .99)
BASELINE_PARAMETERS = ("min_count", "min_area", "morph_kernel")
TRIAL01 = "ssdlite_seed42_lr0p005_trial01"
DETECTOR_RUNS = {"ssdlite320": (TRIAL01, .005),
                 "fasterrcnn_mobilenet_v3_large_fpn": ("fasterrcnn_seed42_lr0p001_trial02", .001)}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate_detector_cache(record, config, identifier, run, epochs, *, selection=None):
    """Check native model/run evidence before associating a cache with a label.

    Run evidence exists before operating thresholds are selected. The later
    frozen selection additionally binds archive/checkpoint hashes when present.
    The original SSDLite cache has no settings/run_metadata fields; its run
    settings are read from the verified local run instead.
    """
    run_name, learning_rate = DETECTOR_RUNS[identifier]
    settings, checkpoint = run["settings"], record["checkpoint"]
    expected_name = config["models"][identifier].get("constructor", identifier)
    best = max(epochs, key=lambda row: float(row["validation_AP50"]))
    representation = {key: config["event_representation"][key] for key in ("c_max", "window_us", "tau_us")}
    if (record["model"]["name"] != expected_name or run["model"]["name"] != expected_name
            or settings["model"] != identifier or settings["lr"] != learning_rate
            or record["event_representation"] != representation
            or {key: settings[key] for key in representation} != representation
            or settings["ap_score_threshold"] != config["evaluation"]["ap_score_threshold"]
            or record["model"]["postprocess"]["score_thresh"] != settings["ap_score_threshold"]):
        raise ValueError(f"Prediction cache model or representation differs from the selected {identifier} run")
    for key in ("name", "num_classes", "num_parameters", "transform", "postprocess", "backbone_normalization_types"):
        if record["model"][key] != run["model"][key]:
            raise ValueError(f"Prediction cache native model differs from run metadata: {key}")
    member = PurePosixPath(checkpoint["member"])
    if (member.name != "best.pt" or member.parent.name != run_name or ".." in member.parts
            or checkpoint["run_signature"] != run["run_signature"]
            or checkpoint["colab_manifest_sha256"] != run["manifest_sha256"]
            or checkpoint["epoch"] != int(best["epoch"])
            or checkpoint["colab_validation_AP50"] != float(best["validation_AP50"])):
        raise ValueError("Prediction checkpoint differs from the local run's selected best epoch")
    if (record["validation_examples"] != run["validation_examples"]
            or len(record["samples"]) != run["validation_examples"]
            or len(record["predictions"]) != len(record["samples"])):
        raise ValueError("Prediction cache must retain every validation example")
    if "settings" in record and record["settings"] != settings:
        raise ValueError("Prediction cache settings differ from the local run")
    if "run_metadata" in record and any(record["run_metadata"][key] != run[key]
                                       for key in ("run_signature", "manifest_sha256", "validation_examples")):
        raise ValueError("Prediction cache run provenance differs from the local run")
    if selection is not None:
        matches = [item for item in selection["detectors"] if item["model"] == identifier]
        if len(matches) != 1:
            raise ValueError("Frozen selection must name each detector exactly once")
        descriptor = matches[0]
        expected = {"archive": descriptor["archive_file"], "archive_sha256": descriptor["archive_sha256"],
                    "member": descriptor["member"], "sha256": descriptor["checkpoint_sha256"],
                    "epoch": descriptor["epoch"], "colab_validation_AP50": descriptor["colab_validation_AP50"]}
        if (any(checkpoint[key] != value for key, value in expected.items())
                or descriptor["run"] != run_name or descriptor["learning_rate"] != learning_rate
                or selection["event_representation"] != representation):
            raise ValueError("Prediction cache checkpoint differs from the frozen detector selection")


def _validate_prediction_provenance(root, config, baseline, ssdlite, fasterrcnn=None):
    representation = config["event_representation"]
    if baseline["window_us"] != representation["window_us"] or baseline["image_size"] != config["image_size"]:
        raise ValueError("Baseline and detector caches must use the same window and native geometry")
    selection_path = root / "configs/phase4_final_evaluation.json"
    selection = _read(selection_path) if selection_path.is_file() else None
    caches = [("ssdlite320", ssdlite)]
    if fasterrcnn is not None:
        caches.append(("fasterrcnn_mobilenet_v3_large_fpn", fasterrcnn))
    for identifier, cache in caches:
        folder = root / "results/metrics" / DETECTOR_RUNS[identifier][0]
        run = _read(folder / "run_metadata.json")
        with (folder / "epochs.csv").open(encoding="utf-8", newline="") as stream:
            epochs = list(csv.DictReader(stream))
        _validate_detector_cache(cache, config, identifier, run, epochs, selection=selection)


def _validation_samples(root, config, baseline, ssdlite, *additional):
    manifest_bytes = (root / config["manifest"]).read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    if any(record["source_manifest_sha256"] != digest for record in (baseline, ssdlite, *additional)):
        raise ValueError("Prediction caches must use the project's verified MOD manifest.")
    samples = baseline["samples"]
    keys = ("sequence", "annotation_index", "t_end_us")
    target_keys = (*keys, "boxes", "labels")
    # Compare both source identities and GT in the exact order used by COCOeval.
    baseline_targets = [tuple(row[key] for key in target_keys) for row in samples]
    for record in (ssdlite, *additional):
        model_targets = [tuple(row[key] for key in target_keys) for row in record["samples"]]
        if baseline_targets != model_targets:
            raise ValueError("Prediction sample identities or GT differ between methods.")
    actual = [tuple(row[key] for key in keys) for row in samples]
    expected = [tuple(row[key] for key in keys) for row in json.loads(manifest_bytes)["rows"]
                if row["split"] == "validation"]
    if actual != expected or len(actual) != 937 or {row[0] for row in actual} != {"zurich_city_00_a"}:
        raise ValueError("Expected the complete Zurich City 00 A validation sequence in manifest order.")
    return samples, digest


def compare(root, prediction_dir, *, include_fasterrcnn=False):
    config = _read(root / "configs/phase4_detection.json")
    baseline = _read(prediction_dir / "baseline_predictions.json")
    ssdlite = _read(prediction_dir / "ssdlite_predictions.json")
    fasterrcnn = _read(prediction_dir / "fasterrcnn_predictions.json") if include_fasterrcnn else None
    additional = (fasterrcnn,) if include_fasterrcnn else ()
    _validate_prediction_provenance(root, config, baseline, ssdlite, fasterrcnn)
    samples, manifest_sha = _validation_samples(root, config, baseline, ssdlite, *additional)
    evaluation = config["evaluation"]
    area_config = _read(root / evaluation["box_size_bins"]["provenance_ref"])
    if area_config["manifest_sha256"] != manifest_sha or area_config["fit_split"] != "train":
        raise ValueError("Area thresholds must come from train GT with the verified manifest.")
    area_thresholds = area_config["thresholds"]
    shared = {"iou_threshold": evaluation["iou_threshold"], "image_size": config["image_size"],
              "ap_score_threshold": evaluation["ap_score_threshold"]}

    grid = []
    for candidate in baseline["candidates"]:
        metrics = evaluate_detection(candidate["predictions"], samples, **shared)
        grid.append({**{key: candidate[key] for key in BASELINE_PARAMETERS}, "AP50": metrics["AP50"]})
    winning_index = max(range(len(grid)), key=lambda index: grid[index]["AP50"])
    for index, row in enumerate(grid):
        row["selected"] = index == winning_index
    chosen = baseline["candidates"][winning_index]

    summary, size_rows, operating_rows = [], [], []
    methods = [("active_regions", chosen["predictions"]), ("ssdlite320_lr0p005", ssdlite["predictions"])]
    if include_fasterrcnn:
        methods.append(("fasterrcnn_lr0p001", fasterrcnn["predictions"]))
    for method, predictions in methods:
        operating = []
        for threshold in SCORE_THRESHOLDS:
            score = evaluate_detection(predictions, samples, score_threshold=threshold, compute_ap=False, **shared)
            score.pop("AP50")
            operating.append({"method": method, "score_threshold": threshold, **score})
        point = max(operating, key=lambda row: (row["F1"], row["score_threshold"]))
        for row in operating:
            row["selected"] = row is point
        operating_rows.extend(operating)
        metrics = evaluate_detection(predictions, samples, score_threshold=point["score_threshold"],
                                     area_thresholds=area_thresholds, **shared)
        area_metrics = metrics.pop("by_area")
        context = {"method": method, "split": "validation", "sequence": "zurich_city_00_a",
                   "examples": len(samples), "score_threshold": point["score_threshold"]}
        summary.append({**context, **metrics})
        size_rows.extend({**context, "area": area, **values} for area, values in area_metrics.items())

    train_log = root / "results/metrics" / TRIAL01 / "epochs.csv"
    with train_log.open(encoding="utf-8", newline="") as stream:
        colab_best = max(csv.DictReader(stream), key=lambda row: float(row["validation_AP50"]))
    gpu_ap50 = float(colab_best["validation_AP50"])
    cpu_ap50 = summary[1]["AP50"]
    metrics_dir = root / "results/metrics"
    artifacts = {"comparison": "phase4_validation_comparison.csv", "area_bins": "phase4_validation_area_bins.csv",
                 "baseline_grid": "phase4_validation_baseline_grid.csv",
                 "score_thresholds": "phase4_validation_thresholds.csv"}
    for key, rows in (("comparison", summary), ("area_bins", size_rows), ("baseline_grid", grid),
                      ("score_thresholds", operating_rows)):
        _write_csv(metrics_dir / artifacts[key], rows)
    report = {
        "source_status": "DSEC_MOD_REAL_VALIDATION_COMPARISON",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_evaluation": "NOT_RUN", "split": "validation", "sequences": ["zurich_city_00_a"],
        "examples": len(samples), "seed": config["seed"], "git_hash": "not_available",
        "source_manifest_sha256": manifest_sha, "image_size": config["image_size"],
        "event_representation": config["event_representation"],
        "metrics_protocol": {**shared, "AP50_recall_points": 101, "AP50_max_detections_per_image": 100,
                             "area_thresholds_px2_train_only": area_thresholds,
                             "area_recall": "GT-area recall after global one-to-one matching at the selected threshold",
                             "operating_score_grid": SCORE_THRESHOLDS,
                             "operating_selection": "maximum validation F1, then higher score threshold",
                             "baseline_parameter_selection": "maximum validation AP50, then first grid row"},
        "baseline_parameters": {key: chosen[key] for key in BASELINE_PARAMETERS},
        "summary": summary, "by_area": size_rows,
        "ssdlite_colab_checkpoint_epoch": int(colab_best["epoch"]),
        "ssdlite_colab_validation_AP50": gpu_ap50, "ssdlite_cpu_validation_AP50": cpu_ap50,
        "ssdlite_cpu_minus_colab_AP50": cpu_ap50 - gpu_ap50,
        "input_evidence": {
            "baseline": {key: value for key, value in baseline.items() if key not in ("samples", "candidates")},
            "ssdlite": {key: value for key, value in ssdlite.items() if key not in ("samples", "predictions")},
        },
        "software": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": importlib.metadata.version("numpy"), "pycocotools": importlib.metadata.version("pycocotools")},
        "artifacts": {key: f"results/metrics/{name}" for key, name in artifacts.items()},
    }
    if include_fasterrcnn:
        report["input_evidence"]["fasterrcnn"] = {
            key: value for key, value in fasterrcnn.items() if key not in ("samples", "predictions")
        }
        folder = root / "results/metrics/fasterrcnn_seed42_lr0p001_trial02"
        colab_progress = _read(folder / "progress.json")
        report["fasterrcnn_colab_validation_AP50"] = colab_progress["best_AP50"]
        report["fasterrcnn_cpu_validation_AP50"] = summary[2]["AP50"]
        report["fasterrcnn_cpu_minus_colab_AP50"] = summary[2]["AP50"] - colab_progress["best_AP50"]
    output = root / "results/reports/phase4_validation_comparison.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=ROOT / "data/derived/phase4_validation")
    parser.add_argument("--include-fasterrcnn", action="store_true")
    args = parser.parse_args()
    report = compare(ROOT, args.prediction_dir, include_fasterrcnn=args.include_fasterrcnn)
    print(json.dumps({"summary": report["summary"], "baseline_parameters": report["baseline_parameters"],
                      "ssdlite_cpu_minus_colab_AP50": report["ssdlite_cpu_minus_colab_AP50"]}, indent=2))
