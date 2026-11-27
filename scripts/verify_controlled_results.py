"""Verify saved controlled-trial results and compare validation caches only."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pfe_events.detection_metrics import evaluate_detection
from train_controlled_detection import EMBEDDED_SHA256, UPSTREAM_MANIFEST_SHA256
from evaluate_controlled_validation import recorded_source_digests
from verify_extension_results import (BASELINE_NAME, SSD_NAME, FASTER_NAME, EXTENSION_NAME,
    METRIC_KEYS, FROZEN_SHA, PORTABLE_SHA, digest, read, csv_rows, same_gt,
    check_event_counts, check_metric_row)

TRIAL = "faster_small_anchors"
METHOD = "fasterrcnn_lr0p001_small_anchors"
ARCHIVE_SHA = "264d72865ad5c387a2d385311bbf0d9aa74f1d744a3a70e34e0bf1a40dff2e2b"
REGISTRY_SHA = "96bcba3b67fa253ec6049d364c9dca9c06853b577ce15f9221239c4d58a667be"
BACKBONE = {"filename": "mobilenet_v3_large-5c1a4163.pth", "sha256": "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"}
PAYLOAD_KEYS = ("trial_id", "settings", "registry_sha256", "config_sha256", "manifest_sha256",
                "upstream_manifest_sha256", "embedded_asset_sha256", "backbone", "checkpoint3_sha256",
                "versions", "code_sha256")
TRAIN_CODE = ("scripts/train_controlled_detection.py", "scripts/train_detection.py",
              "src/pfe_events/detection_models.py", "src/pfe_events/mod_data.py",
              "src/pfe_events/io.py", "src/pfe_events/detection_training.py")
PROTOCOL = {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253., 918.],
            "image_size": [480, 640], "matching": "greedy_descending_IoU",
            "AP50": "COCOeval_101_max100", "score_threshold": .5}


def check_metadata(metadata, config_raw, registry_raw, source_digests):
    """Reject rehashed variants or changed source inventories before reading caches."""
    signature = sha256(json.dumps({k: metadata[k] for k in PAYLOAD_KEYS}, sort_keys=True).encode()).hexdigest()
    registry_sha = sha256(registry_raw).hexdigest()
    if (metadata.get("source_status") != "REAL_CONTROLLED_DSEC_MOD_TRAINING"
            or metadata.get("test_evaluation") != "NOT_RUN" or metadata["run_signature"] != signature
            or metadata["trial_id"] != TRIAL or registry_sha != REGISTRY_SHA
            or metadata["registry_sha256"] != registry_sha
            or metadata["settings"] != json.loads(registry_raw)["trials"][TRIAL]
            or metadata["config_sha256"] != sha256(config_raw).hexdigest()
            or metadata["upstream_manifest_sha256"] != UPSTREAM_MANIFEST_SHA256
            or metadata["embedded_asset_sha256"] != EMBEDDED_SHA256 or metadata["backbone"] != BACKBONE):
        raise ValueError("Controlled signature, canonical trial, backbone or input ancestry differs.")
    if (set(metadata["code_sha256"]) != set(TRAIN_CODE)
            or set(source_digests) != set(TRAIN_CODE) or metadata["code_sha256"] != source_digests):
        raise ValueError("Controlled training source inventory differs from its signed source bytes.")
    model = metadata["model"]
    variant = model.get("controlled_variant", {})
    if (model.get("name") != "fasterrcnn_mobilenet_v3_large_fpn"
            or variant.get("anchor_sizes") != [[8, 16, 32, 64, 128]] * 3
            or variant.get("aspect_ratios") != [[.5, 1., 2.]] * 3
            or variant.get("anchors_per_location") != [15] * 3 or variant.get("fixed_size") is not None
            or model["transform"]["min_size"] != [480] or model["transform"]["max_size"] != 640
            or model["transform"]["fixed_size"] is not None or model["num_classes"] != 2
            or model["postprocess"]["score_thresh"] != .001
            or model["postprocess"]["nms_thresh"] != .5 or model["postprocess"]["detections_per_img"] != 100):
        raise ValueError("Controlled native model/anchor geometry differs from the declared trial.")


def check_validation_binding(report, cache, metadata, audit, run_hashes):
    if (report.get("status") != "COMPLETE_CONTROLLED_VALIDATION"
            or report.get("source_kind") != "CONTROLLED_TRIAL"
            or report.get("new_training") is not False or report.get("official_test_evaluated") is not False
            or cache.get("source_kind") != "CONTROLLED_TRIAL"
            or cache.get("split") != "validation" or cache.get("official_test_evaluated") is not False
            or report.get("validation_examples") != 937 or len(cache["predictions"]) != 937):
        raise ValueError("Expected a complete controlled validation-only export.")
    for record in (report, cache):
        if (record["trial_id"] != TRIAL or record["run_signature"] != metadata["run_signature"]
                or record["selected_epoch"] != audit["selected_epoch"]
                or record["settings"] != metadata["settings"] or record["model"] != metadata["model"]
                or record["upstream_manifest_sha256"] != UPSTREAM_MANIFEST_SHA256):
            raise ValueError("Validation model, variant, signature or selected checkpoint differs.")
    if (cache["source_manifest_sha256"] != metadata["manifest_sha256"]
            or cache["checkpoint_sha256"] != run_hashes["best.pt"]
            or report["source_sha256"] != run_hashes
            or report["training_versions"] != metadata["versions"]
            or report["training_code_sha256"] != metadata["code_sha256"]
            or report["registry_sha256"] != metadata["registry_sha256"]
            or report["backbone"] != metadata["backbone"] or report["protocol"] != PROTOCOL
            or report["selected_validation_AP50_recorded"] != audit["best_validation_AP50"]):
        raise ValueError("Validation provenance or frozen metric protocol differs.")


def check_population(samples, canonical, identity_sha256):
    identities = [(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in samples]
    if (len(samples) != 937 or len(set(identities)) != 937
            or identities != [(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in canonical]
            or any(r["split"] != "validation" for r in samples)
            or identity_sha256 != sha256(json.dumps(identities).encode()).hexdigest()):
        raise ValueError("Controlled validation population/order differs from canonical identities.")


def verify_training(root, run_dir, audit):
    if audit["status"] != "PASS_COMPLETED_CONTROLLED_RUN_AUDIT" or audit["archive_sha256"] != ARCHIVE_SHA:
        raise ValueError("The audit does not identify the received controlled archive.")
    for name, expected in audit["file_sha256"].items():
        if Path(name).name != name or digest(run_dir / name) != expected:
            raise ValueError(f"Controlled import differs from its audit: {name}")
    metadata = read(run_dir / "run_metadata.json")
    check_metadata(metadata, (run_dir / "run_config.json").read_bytes(),
                   (root / "configs/controlled_detection_trials.json").read_bytes(),
                   recorded_source_digests(metadata["code_sha256"], root))
    epochs = csv_rows(run_dir / "epochs.csv")
    if len(epochs) != 5 or [int(r["epoch"]) for r in epochs] != list(range(1, 6)):
        raise ValueError("Controlled history does not complete the declared five-epoch budget.")
    prior = None
    for row in epochs:
        ap = float(row["validation_AP50"])
        if (not math.isfinite(ap) or not 0 <= ap <= 1
                or row["selected_as_best"] != str(prior is None or ap > prior)
                or int(row["train_examples"]) != 9558 or int(row["validation_examples"]) != 937):
            raise ValueError("Controlled history has invalid metrics, population or selection flags.")
        prior = ap if prior is None else max(prior, ap)
    selected = max(epochs, key=lambda r: float(r["validation_AP50"]))
    progress = read(run_dir / "progress.json")
    if (audit["selected_epoch"] != int(selected["epoch"])
            or audit["best_validation_AP50"] != float(selected["validation_AP50"])
            or progress.get("status") != "COMPLETE" or progress.get("completed_epochs") != 5
            or progress.get("best_AP50") != float(selected["validation_AP50"])
            or progress.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Run completion or selected checkpoint audit differs from the history.")
    kit = root / "deliverables/priority_corrections_20261115/controlled_detection/pfe_controlled_detection_colab.zip"
    with ZipFile(kit) as archive:
        portable_raw = archive.read("portable_manifest.json")
    if sha256(portable_raw).hexdigest() != PORTABLE_SHA:
        raise ValueError("Canonical portable inputs changed.")
    portable = json.loads(portable_raw)
    event_stats, events = {}, []
    for session in metadata["sessions"]:
        name = f"event_counts_session_{session['session_index']:02d}.csv"
        if session["event_counts_ref"] != name or name not in audit["file_sha256"]:
            raise ValueError("Training-session event-count source is inconsistent.")
        counts = csv_rows(run_dir / name)
        event_stats[name] = {"rows": len(counts), "populations": check_event_counts(counts, portable["rows"]),
                             "sha256": digest(run_dir / name)}
        events.append(counts)
    if not events or any(rows != events[0] for rows in events[1:]):
        raise ValueError("Complete canonical training-session event counts are required.")
    return metadata, portable, event_stats, events[0]


def run_verification(root, run_dir, evaluation, output):
    root, run_dir, evaluation, output = map(Path, (root, run_dir, evaluation, output))
    if output.exists():
        raise FileExistsError("Choose a new comparison output; previous results are preserved.")
    protected = read(root / "results/reports/project_deep_audit_after.json")["protected_files"]
    protected_before = {name: digest(root / name) for name in protected}
    if any(protected_before[name] != row["expected_sha256"] for name, row in protected.items()):
        raise ValueError("A protected historical scientific artifact changed.")
    audit_path = root / "results/metrics/small_anchors_training_20261117/audit.json"
    audit = read(audit_path)
    metadata, portable, event_stats, events = verify_training(root, run_dir, audit)
    report, cache = read(evaluation / "report.json"), read(evaluation / "predictions.json")
    for key, filename in (("predictions_sha256", "predictions.json"), ("metrics_csv_sha256", "metrics.csv")):
        if digest(evaluation / filename) != report[key]:
            raise ValueError("Controlled validation export hashes differ.")
    run_hashes = {name: digest(run_dir / name) for name in ("run_metadata.json", "run_config.json", "last.pt", "best.pt", "epochs.csv")}
    check_validation_binding(report, cache, metadata, audit, run_hashes)
    samples = cache["samples"]
    canonical = [r for r in portable["rows"] if r["split"] == "validation"]
    check_population(samples, canonical, report["validation_identity_sha256"])
    validation_events = [r for r in events if r["split"] == "validation"]
    if any(any(int(a[k]) != int(b[k]) for k in ("raw_event_count", "rectified_event_count"))
           for a, b in zip(samples, validation_events, strict=True)):
        raise ValueError("Validation event counts differ from the recorded training windows.")
    frozen_path = root / "configs/phase4_final_evaluation.json"
    if digest(frozen_path) != FROZEN_SHA:
        raise ValueError("The official frozen protocol changed.")
    frozen = read(frozen_path)
    prediction_dir = root / "data/derived/phase4_validation"
    caches = {name: read(prediction_dir / filename) for name, filename in (
        (BASELINE_NAME, "baseline_predictions.json"), (SSD_NAME, "ssdlite_predictions.json"), (FASTER_NAME, "fasterrcnn_predictions.json"))}
    extension_dir = root / "results/metrics/extension15_validation_20261116"
    extension_report, caches[EXTENSION_NAME] = read(extension_dir / "report.json"), read(extension_dir / "predictions.json")
    if digest(extension_dir / "predictions.json") != extension_report["predictions_sha256"]:
        raise ValueError("The prior extension cache changed.")
    for historical in caches.values():
        same_gt(samples, historical["samples"])
    for name in (BASELINE_NAME, SSD_NAME, FASTER_NAME):
        if caches[name]["source_manifest_sha256"] != UPSTREAM_MANIFEST_SHA256:
            raise ValueError("Historical validation cache input ancestry differs.")
    if caches[EXTENSION_NAME]["upstream_manifest_sha256"] != UPSTREAM_MANIFEST_SHA256:
        raise ValueError("Prior extension input ancestry differs.")
    candidates = [c for c in caches[BASELINE_NAME]["candidates"]
                  if all(c[k] == frozen["baseline"][k] for k in ("min_count", "min_area", "morph_kernel"))]
    if len(candidates) != 1:
        raise ValueError("The frozen baseline must occur exactly once.")
    predictions = {BASELINE_NAME: candidates[0]["predictions"],
                   **{name: caches[name]["predictions"] for name in (SSD_NAME, FASTER_NAME, EXTENSION_NAME)},
                   METHOD: cache["predictions"]}
    previous_dir = root / "results/metrics/extension15_comparison_20261116"
    prior_proof = read(previous_dir / "verification.json")
    if digest(previous_dir / "comparison.csv") != prior_proof["comparison_csv_sha256"]:
        raise ValueError("Prior four-method comparison changed.")
    previous_rows = csv_rows(previous_dir / "comparison.csv")
    result = []
    for name, values in predictions.items():
        threshold = .9 if name == BASELINE_NAME else .2 if name == SSD_NAME else .5
        metrics = evaluate_detection(values, samples, score_threshold=threshold, iou_threshold=.5,
                                     ap_score_threshold=.001, area_thresholds=(253., 918.), image_size=(480, 640))
        if name != METHOD:
            prior = [r for r in previous_rows if r["method"] == name]
            if len(prior) != 1 or float(prior[0]["score_threshold"]) != threshold:
                raise ValueError("Prior method identity/operating threshold differs.")
            check_metric_row(prior[0], metrics, area_columns=True)
        else:
            if metrics != report["metrics"] or report["by_sequence"] != {"zurich_city_00_a": metrics}:
                raise ValueError("Reaggregated controlled metrics differ from the replay report.")
            exported = csv_rows(evaluation / "metrics.csv")
            if [r["sequence"] for r in exported] != ["ALL", "zurich_city_00_a"]:
                raise ValueError("Controlled metric CSV row identities differ.")
            for row in exported:
                check_metric_row(row, metrics, area_columns=True)
        row = {"method": name, "split": "validation", "sequence": "zurich_city_00_a", "examples": 937,
               "score_threshold": threshold, **{k: metrics[k] for k in METRIC_KEYS}}
        for area, numbers in metrics["by_area"].items():
            row.update({f"{area}_{k}": value for k, value in numbers.items()})
        result.append(row)
    protected_after = {name: digest(root / name) for name in protected}
    if protected_after != protected_before:
        raise ValueError("A protected scientific artifact changed during verification.")
    output.mkdir(parents=True)
    import csv
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0])); writer.writeheader(); writer.writerows(result)
    source_paths = [audit_path, frozen_path, evaluation / "report.json", evaluation / "predictions.json", evaluation / "metrics.csv",
                    previous_dir / "comparison.csv", previous_dir / "verification.json", extension_dir / "report.json", extension_dir / "predictions.json",
                    *(prediction_dir / n for n in ("baseline_predictions.json", "ssdlite_predictions.json", "fasterrcnn_predictions.json"))]
    launch = evaluation / "launch.json"
    if launch.is_file(): source_paths.append(launch)
    proof = {"status": "PASS_CONTROLLED_VALIDATION_COMPARISON", "created_utc": datetime.now(timezone.utc).isoformat(),
             "scope": "Descriptive validation-cache comparison; no forward, training, threshold selection or official-test evaluation.",
             "trial_id": TRIAL, "run_signature": metadata["run_signature"], "selected_epoch": audit["selected_epoch"],
             "selected_checkpoint_sha256": run_hashes["best.pt"], "signed_training_sources_verified": len(TRAIN_CODE),
             "event_count_files": event_stats, "validation_examples": 937, "historical_GT_caches_identical": 4,
             "historical_metric_rows_reproduced": 4, "historical_area_groups_reproduced": 12,
             "controlled_metric_rows_reproduced": 2, "recorded_GPU_AP50": audit["best_validation_AP50"],
             "local_CPU_replay_AP50": result[-1]["AP50"],
             "GPU_to_CPU_AP50_delta_percentage_points": 100 * (result[-1]["AP50"] - audit["best_validation_AP50"]),
             "descriptive_AP50_delta_vs_historical5_cpu_percentage_points": 100 * (result[-1]["AP50"] - result[2]["AP50"]),
             "descriptive_AP50_delta_vs_extension_cpu_percentage_points": 100 * (result[-1]["AP50"] - result[3]["AP50"]),
             "fresh_reference_trial": "faster_reference", "fresh_reference_status": "USER_CONFIRMED_NOT_RUN",
             "anchor_effect_isolated": False, "seed_aggregate": False, "evaluation_device": report["evaluation_device"],
             "training_versions": report["training_versions"], "evaluation_versions": report["evaluation_versions"],
             "remaining_limits": ["Fresh reference has not been run; historical comparisons do not isolate anchor effects.",
                                  "Single seed and one validation sequence; no inference-latency benchmark.",
                                  "Posthoc validation after the historical test; no new blind-test claim.",
                                  "Standalone preflight/approval files absent from the run ZIP; their hashes are recorded."],
             "protected_scientific_artifacts_unchanged": len(protected), "protected_before_sha256": protected_before,
             "protected_after_sha256": protected_after,
             "source_sha256": {str(path.relative_to(root)): digest(path) for path in source_paths},
             "comparison_csv_sha256": digest(output / "comparison.csv"), "script_sha256": digest(__file__),
             "new_training": False, "detector_inference_executed": False, "official_test_evaluated": False}
    (output / "verification.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/imported/small_anchors_20261117/controlled_faster_small_anchors_v1")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/metrics/small_anchors_validation_20261117")
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/small_anchors_comparison_20261117")
    args = parser.parse_args()
    proof = run_verification(args.root.resolve(), args.run_dir, args.evaluation, args.output)
    print(json.dumps({k: proof[k] for k in ("status", "selected_epoch", "local_CPU_replay_AP50", "anchor_effect_isolated")}))
