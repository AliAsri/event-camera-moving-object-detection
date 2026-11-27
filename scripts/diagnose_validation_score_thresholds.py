"""Posthoc validation-only score diagnostic from an immutable Faster R-CNN cache."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_mod_validation import _validate_detector_cache
from pfe_events.detection_metrics import evaluate_detection

MODEL = "fasterrcnn_mobilenet_v3_large_fpn"
SCORES = (.1, .2, .3, .4, .5)
CACHE_SHA256 = "1eaae714d574f2d43f10ef2b0cd46f7bb37c42f4bd55f767d9b849cc0c45d043"
CONFIG_SHA256 = "34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387"


def sweep(record, selection, manifest, manifest_sha):
    """Use native operating-point matching; never select a new score threshold."""
    descriptor = [r for r in selection["detectors"] if r["model"] == MODEL]
    if (selection["status"] != "FROZEN_ON_VALIDATION" or len(descriptor) != 1
            or descriptor[0]["score_threshold"] != .5
            or record["model"]["name"] != MODEL
            or record["checkpoint"]["sha256"] != descriptor[0]["checkpoint_sha256"]
            or record["source_manifest_sha256"] != manifest_sha
            or record["event_representation"] != selection["event_representation"]):
        raise ValueError("Cache provenance differs from the frozen detector selection")
    if (record.get("split", "validation") != "validation"
            or record["source_status"] not in ("DSEC_MOD_REAL_VALIDATION_CPU_INFERENCE", "SYNTHETIC_TEST_ONLY")
            or record.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Only saved validation predictions are accepted")
    samples = record["samples"]
    if any(row.get("split", "validation") != "validation" for row in samples):
        raise ValueError("Only validation samples are accepted")
    keys = ("sequence", "annotation_index", "t_end_us")
    actual = [tuple(row[k] for k in keys) for row in samples]
    expected = [tuple(row[k] for k in keys) for row in manifest["rows"] if row["split"] == "validation"]
    if (actual != expected or len(actual) != selection["selection"]["examples"]
            or len(set(actual)) != len(actual)
            or {row[0] for row in actual} != {selection["selection"]["sequence"]}
            or record["validation_examples"] != len(actual)):
        raise ValueError("Expected complete validation identities in manifest order")
    output = []
    for score in SCORES:
        metrics = evaluate_detection(record["predictions"], samples, score_threshold=score,
                                     iou_threshold=selection["evaluation"]["iou_threshold"],
                                     ap_score_threshold=selection["evaluation"]["ap_score_threshold"],
                                     image_size=selection["image_size"],
                                     area_thresholds=selection["evaluation"]["area_thresholds"],
                                     compute_ap=False)
        result = {"source_status": record["source_status"], "model": MODEL, "split": "validation",
                  "sequence": selection["selection"]["sequence"], "image_count": len(samples),
                  "score_threshold": score, "frozen_score_threshold": .5,
                  "diagnostic_only": True, **{key: metrics[key] for key in ("TP", "FP", "FN", "precision", "recall", "F1")}}
        for area, values in metrics["by_area"].items():
            result.update({f"{area}_{key}": values[key] for key in ("gt_count", "TP", "recall")})
        output.append(result)
    return output


def read_verified_cache(root, cache_path):
    root, cache_path = Path(root), Path(cache_path)
    raw = cache_path.read_bytes()
    if sha256(raw).hexdigest() != CACHE_SHA256:
        raise ValueError("Prediction cache SHA-256 differs from the audited validation snapshot")
    selection_raw = (root / "configs/phase4_final_evaluation.json").read_bytes()
    if sha256(selection_raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Frozen evaluation configuration SHA-256 differs")
    selection, record = json.loads(selection_raw), json.loads(raw)
    config = json.loads((root / "configs/phase4_detection.json").read_bytes())
    run_name = next(r["run"] for r in selection["detectors"] if r["model"] == MODEL)
    run_dir = root / "results/metrics" / run_name
    run = json.loads((run_dir / "run_metadata.json").read_bytes())
    with (run_dir / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    _validate_detector_cache(record, config, MODEL, run, epochs, selection=selection)
    manifest_raw = (root / selection["manifest"]).read_bytes()
    manifest_sha = sha256(manifest_raw).hexdigest()
    if manifest_sha != selection["source_manifest_sha256"]:
        raise ValueError("Frozen manifest SHA-256 differs")
    return record, selection, json.loads(manifest_raw), manifest_sha


def generate(root, cache_path, csv_output, report_output):
    root, cache_path, csv_output, report_output = map(Path, (root, cache_path, csv_output, report_output))
    if len({path.resolve() for path in (cache_path, csv_output, report_output)}) != 3:
        raise ValueError("Cache and output paths must be distinct")
    for path in (csv_output, report_output):
        if path.exists():
            raise FileExistsError(f"Choose a new diagnostic output: {path}")
    record, selection, manifest, manifest_sha = read_verified_cache(root, cache_path)
    rows = sweep(record, selection, manifest, manifest_sha)
    report = {"status": "COMPLETE_POSTHOC_VALIDATION_DIAGNOSTIC", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Exploratory validation analysis after the frozen official test; no new threshold selected.",
              "cache_sha256": CACHE_SHA256, "frozen_config_sha256": CONFIG_SHA256,
              "source_manifest_sha256": manifest_sha, "cache_path": str(cache_path),
              "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "scores_declared_before_this_recalculation": list(SCORES), "frozen_score_threshold": .5,
              "selected_new_threshold": None, "configuration_modified": False,
              "new_model_inference_or_training": False, "test_evaluated": False, "AP_computed": False,
              "matching": "Native project deterministic greedy descending IoU >= 0.50, after score filtering",
              "cache_limit": "Native NMS and detection cap are already applied; this does not recover discarded proposals.",
              "latency_scope": "No model or pipeline latency measured or inferred.", "rows": rows}
    for path in (csv_output, report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["metrics_csv_sha256"] = sha256(csv_output.read_bytes()).hexdigest()
    with report_output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/derived/phase4_validation/fasterrcnn_predictions.json")
    parser.add_argument("--metrics-output", type=Path, default=ROOT / "results/metrics/priority_faster_score_thresholds.csv")
    parser.add_argument("--report-output", type=Path, default=ROOT / "results/reports/priority_faster_score_thresholds.json")
    args = parser.parse_args()
    result = generate(ROOT, args.cache, args.metrics_output, args.report_output)
    print(json.dumps({"status": result["status"], "rows": len(result["rows"]), "frozen_score_threshold": .5}))


if __name__ == "__main__":
    main()
