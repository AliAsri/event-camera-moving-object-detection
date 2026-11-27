"""Verify the 15-epoch extension and compare saved validation predictions only."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfe_events.detection_metrics import evaluate_detection

NEW_ARCHIVE_SHA = "7eb152b3774ed66db6144e9e2834ae44a27cfce676bdf4644d7f0615c68366f7"
PARENT_ARCHIVE_SHA = "f7d499e56e258e19fb29958d0d21eecd270434df61dd6c2715d216a1a19a9f0f"
FROZEN_SHA = "34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387"
PORTABLE_SHA = "5ef4cc73e7a929c175589638ddf76e06ca5eabe061c13e4ee582f2fc6653c09d"
GT_KEYS = ("sequence", "annotation_index", "t_end_us", "boxes", "labels")
METRIC_KEYS = ("TP", "FP", "FN", "precision", "recall", "F1", "mean_iou", "AP50")
BASELINE_NAME = "active_regions"
SSD_NAME = "ssdlite320_lr0p005"
FASTER_NAME = "fasterrcnn_lr0p001"
EXTENSION_NAME = "fasterrcnn_lr0p001_extension15"


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def same_gt(expected, observed):
    if len(expected) != len(observed) or any(
            tuple(a[k] for k in GT_KEYS) != tuple(b[k] for k in GT_KEYS)
            for a, b in zip(expected, observed, strict=True)):
        raise ValueError("Ordered validation identities or GT boxes/labels differ.")


def check_event_counts(rows, portable_rows):
    groups = {split: [r for r in portable_rows if r["split"] == split] for split in ("train", "validation")}
    expected = {(split, i) for split, group in groups.items() for i in range(len(group))}
    seen = set()
    for row in rows:
        key = (row["split"], int(row["sample_index"]))
        if key not in expected or key in seen:
            raise ValueError("Event counts contain duplicate or unexpected sample identities.")
        seen.add(key)
        sample = groups[key[0]][key[1]]
        if ((row["sequence"], int(row["annotation_index"]), int(row["t_end_us"]))
                != tuple(sample[k] for k in ("sequence", "annotation_index", "t_end_us"))
                or int(row["window_us"]) != 10000):
            raise ValueError("Event-count identity/window differs from canonical inputs.")
        if not 0 <= int(row["rectified_event_count"]) <= int(row["raw_event_count"]):
            raise ValueError("Event counts must be nonnegative with rectified <= raw.")
    if seen != expected:
        raise ValueError("Event counts do not cover every train and validation sample.")
    return {split: len(group) for split, group in groups.items()}


def compare_numbers(actual, expected, context):
    if expected is None:
        if actual is not None and actual != "":
            raise ValueError(f"Expected an undefined metric: {context}")
    elif (isinstance(actual, bool) or not math.isfinite(float(actual))
          or not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"Metric mismatch: {context}")


def check_metric_row(row, metrics, *, area_columns=False):
    for key in METRIC_KEYS:
        compare_numbers(row[key], metrics[key], key)
    if area_columns:
        for area, values in metrics["by_area"].items():
            for key in ("gt_count", "TP", "recall", "AP50"):
                compare_numbers(row[f"{area}_{key}"], values[key], f"{area}_{key}")


def verify_training(root, run, audit, parent_archive):
    if audit["status"] != "PASS_COMPLETED_EXTENSION_CHECKPOINT_AUDIT" or audit["archive_sha256"] != NEW_ARCHIVE_SHA:
        raise ValueError("The imported extension audit is not the verified archive.")
    if digest(parent_archive) != PARENT_ARCHIVE_SHA:
        raise ValueError("Parent archive SHA differs from the frozen five-epoch run.")
    for name, expected in audit["file_sha256"].items():
        if Path(name).name != name or digest(run / name) != expected:
            raise ValueError(f"Imported run file differs from its audit: {name}")
    metadata = read(run / "run_metadata.json")
    signature = sha256(json.dumps({k: metadata[k] for k in
                       ("settings", "config_sha256", "manifest_sha256", "versions")}, sort_keys=True).encode()).hexdigest()
    if signature != audit["run_signature"] or signature != metadata["run_signature"]:
        raise ValueError("Extension signature differs from its signed payload.")
    if digest(run / "run_config.json") != metadata["config_sha256"] or metadata["test_evaluation"] != "NOT_RUN":
        raise ValueError("Configuration or declared test scope differs.")
    parent_hashes = metadata["extension_lineage"]["source_file_sha256"]
    required = {"last.pt", "best.pt", "run_metadata.json", "run_config.json", "epochs.csv"}
    if set(parent_hashes) != required:
        raise ValueError("Parent lineage must bind exactly five source files.")
    with ZipFile(parent_archive) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Parent ZIP failed integrity checks.")
        prefix = metadata["extension_lineage"]["source_run"] + "/"
        for name, expected in parent_hashes.items():
            if sha256(archive.read(prefix + name)).hexdigest() != expected:
                raise ValueError(f"Parent lineage bytes differ: {name}")
        parent_rows = list(csv.DictReader(io.StringIO(archive.read(prefix + "epochs.csv").decode())))
    epochs = csv_rows(run / "epochs.csv")
    if len(parent_rows) != 5 or epochs[:5] != parent_rows or [int(r["epoch"]) for r in epochs] != list(range(1, 16)):
        raise ValueError("Inherited five-epoch history or complete 15-epoch order differs.")
    best = max(epochs, key=lambda row: float(row["validation_AP50"]))
    if int(best["epoch"]) != audit["selected_epoch"] or float(best["validation_AP50"]) != audit["best_validation_AP50"]:
        raise ValueError("Selected epoch differs from the first maximum AP50.")
    with ZipFile(root / "deliverables/priority_corrections_20261115/controlled_detection/pfe_controlled_detection_colab.zip") as archive:
        raw = archive.read("portable_manifest.json")
    if sha256(raw).hexdigest() != PORTABLE_SHA:
        raise ValueError("Canonical portable manifest differs.")
    portable = json.loads(raw)
    event_stats = {}
    event_records = []
    for name in ("event_counts_session_01.csv", "event_counts_session_02.csv"):
        rows = csv_rows(run / name)
        event_stats[name] = {"rows": len(rows), "populations": check_event_counts(rows, portable["rows"]), "sha256": digest(run / name)}
        event_records.append(rows)
    if event_records[0] != event_records[1]:
        raise ValueError("Repeated session event counts differ for the same windows.")
    return metadata, epochs, event_stats, portable


def run_verification(root, run_dir, evaluation, output, parent_archive):
    root, run_dir, evaluation, output = map(Path, (root, run_dir, evaluation, output))
    if output.exists():
        raise FileExistsError("Choose a new comparison output; previous evidence is preserved.")
    protected = read(root / "results/reports/project_deep_audit_after.json")["protected_files"]
    protected_before = {name: digest(root / name) for name in protected}
    if any(protected_before[name] != values["expected_sha256"] for name, values in protected.items()):
        raise ValueError("A protected historical scientific artifact changed before verification.")
    audit_path = root / "results/metrics/extension15_training_20261116/audit.json"
    audit = read(audit_path)
    metadata, epochs, event_stats, portable = verify_training(root, run_dir, audit, Path(parent_archive))
    frozen_path = root / "configs/phase4_final_evaluation.json"
    if digest(frozen_path) != FROZEN_SHA:
        raise ValueError("Frozen selection/protocol changed.")
    frozen = read(frozen_path)
    report, cache = read(evaluation / "report.json"), read(evaluation / "predictions.json")
    for key, path in (("predictions_sha256", "predictions.json"), ("metrics_csv_sha256", "metrics.csv")):
        if digest(evaluation / path) != report[key]:
            raise ValueError(f"Extension validation export differs: {path}")
    if (report["status"] != "COMPLETE_EXTENSION_VALIDATION" or report["source_kind"] != "FASTER_EXTENSION15"
            or report["new_training"] is not False or report["official_test_evaluated"] is not False
            or cache["official_test_evaluated"] is not False or cache["split"] != "validation"
            or report["validation_examples"] != 937):
        raise ValueError("Expected a complete validation-only extension export.")
    for record in (report, cache):
        if (record["run_signature"] != metadata["run_signature"] or record["selected_epoch"] != audit["selected_epoch"]
                or record["settings"] != metadata["settings"] or record["model"] != metadata["model"]
                or record["upstream_manifest_sha256"] != frozen["source_manifest_sha256"]
                or len(cache["predictions"]) != 937):
            raise ValueError("Validation run/settings/checkpoint selection differ.")
    if (cache["source_manifest_sha256"] != metadata["manifest_sha256"]
            or report["training_versions"] != metadata["versions"]
            or report["selected_validation_AP50_recorded"] != audit["best_validation_AP50"]):
        raise ValueError("Validation manifest, recorded AP50 or training versions differ.")
    if cache["checkpoint_sha256"] != digest(run_dir / "best.pt") or report["source_sha256"] != {
            name: digest(run_dir / name) for name in ("run_metadata.json", "run_config.json", "last.pt", "best.pt", "epochs.csv")}:
        raise ValueError("Validation is not bound to the audited selected checkpoint.")
    expected_protocol = {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253., 918.],
                         "image_size": [480, 640], "matching": "greedy_descending_IoU", "AP50": "COCOeval_101_max100", "score_threshold": .5}
    if report["protocol"] != expected_protocol:
        raise ValueError("Extension metric protocol changed.")
    samples = cache["samples"]
    canonical = [r for r in portable["rows"] if r["split"] == "validation"]
    identities = [(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in samples]
    if (len(samples) != 937 or identities != [(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in canonical]
            or sha256(json.dumps(identities).encode()).hexdigest() != report["validation_identity_sha256"]
            or any(r["split"] != "validation" for r in samples)):
        raise ValueError("Extension validation identities differ from canonical population.")
    observed_events = [r for r in csv_rows(run_dir / "event_counts_session_02.csv") if r["split"] == "validation"]
    if any(any(int(a[k]) != int(b[k]) for k in ("raw_event_count", "rectified_event_count"))
           for a, b in zip(samples, observed_events, strict=True)):
        raise ValueError("Validation event counts differ from the recorded training-session windows.")
    prediction_dir = root / "data/derived/phase4_validation"
    caches = {name: read(prediction_dir / filename) for name, filename in (
        (BASELINE_NAME, "baseline_predictions.json"), (SSD_NAME, "ssdlite_predictions.json"),
        (FASTER_NAME, "fasterrcnn_predictions.json"))}
    for name, historical in caches.items():
        same_gt(samples, historical["samples"])
        if historical["source_manifest_sha256"] != frozen["source_manifest_sha256"]:
            raise ValueError(f"Historical cache manifest differs: {name}")
    for name, identifier in ((SSD_NAME, "ssdlite320"), (FASTER_NAME, "fasterrcnn_mobilenet_v3_large_fpn")):
        descriptor = next(d for d in frozen["detectors"] if d["model"] == identifier)
        if caches[name]["checkpoint"]["sha256"] != descriptor["checkpoint_sha256"]:
            raise ValueError("Historical detector checkpoint differs from the frozen selection.")
    candidate = [c for c in caches[BASELINE_NAME]["candidates"] if
                 all(c[k] == frozen["baseline"][k] for k in ("min_count", "min_area", "morph_kernel"))]
    if len(candidate) != 1:
        raise ValueError("The frozen active-region baseline must occur exactly once.")
    predictions = {BASELINE_NAME: candidate[0]["predictions"], SSD_NAME: caches[SSD_NAME]["predictions"],
                   FASTER_NAME: caches[FASTER_NAME]["predictions"], EXTENSION_NAME: cache["predictions"]}
    historical_csv = csv_rows(root / "results/metrics/phase4_validation_comparison.csv")
    historical_area = csv_rows(root / "results/metrics/phase4_validation_area_bins.csv")
    result = []
    for name, values in predictions.items():
        threshold = .9 if name == BASELINE_NAME else .2 if name == SSD_NAME else .5
        metrics = evaluate_detection(values, samples, score_threshold=threshold, iou_threshold=.5,
                                     ap_score_threshold=.001, area_thresholds=(253., 918.), image_size=(480, 640))
        if name != EXTENSION_NAME:
            prior = [row for row in historical_csv if row["method"] == name]
            if len(prior) != 1 or float(prior[0]["score_threshold"]) != threshold:
                raise ValueError("Historical comparison method/threshold differs.")
            check_metric_row(prior[0], metrics)
            for area, numbers in metrics["by_area"].items():
                prior_area = [row for row in historical_area if row["method"] == name and row["area"] == area]
                if len(prior_area) != 1:
                    raise ValueError("Historical area comparison differs.")
                for key, expected in numbers.items():
                    compare_numbers(prior_area[0][key], expected, f"{name}/{area}/{key}")
        else:
            if report["metrics"] != metrics or report["by_sequence"] != {"zurich_city_00_a": metrics}:
                raise ValueError("Extension metrics do not reproduce from predictions.")
            rows = csv_rows(evaluation / "metrics.csv")
            if len(rows) != 2 or {r["sequence"] for r in rows} != {"ALL", "zurich_city_00_a"}:
                raise ValueError("Extension CSV populations differ.")
            for row in rows:
                check_metric_row(row, metrics, area_columns=True)
        row = {"method": name, "split": "validation", "sequence": "zurich_city_00_a", "examples": 937,
               "score_threshold": threshold, **{key: metrics[key] for key in METRIC_KEYS}}
        for area, numbers in metrics["by_area"].items():
            row.update({f"{area}_{key}": value for key, value in numbers.items()})
        result.append(row)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0])); writer.writeheader(); writer.writerows(result)
    extension = result[-1]
    protected_after = {name: digest(root / name) for name in protected}
    if protected_after != protected_before:
        raise ValueError("A protected historical scientific artifact changed during verification.")
    verification = {"status": "PASS_EXTENSION_VALIDATION_COMPARISON", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "scope": "Readback/reaggregation only; no inference, training, threshold selection or official-test evaluation.",
                    "selected_epoch": audit["selected_epoch"], "run_signature": metadata["run_signature"],
                    "selected_checkpoint_sha256": digest(run_dir / "best.pt"), "parent_archive_sha256": PARENT_ARCHIVE_SHA,
                    "parent_files_verified": 5, "inherited_epochs_identical": 5, "event_count_files": event_stats,
                    "validation_examples": 937, "historical_GT_caches_identical": 3,
                    "historical_metric_rows_reproduced": 3, "historical_area_rows_reproduced": 9,
                    "extension_metric_rows_reproduced": 2,
                    "protected_scientific_artifacts_unchanged": len(protected),
                    "protected_before_sha256": protected_before, "protected_after_sha256": protected_after,
                    "recorded_GPU_AP50": audit["best_validation_AP50"], "local_CPU_replay_AP50": extension["AP50"],
                    "GPU_to_CPU_AP50_delta_percentage_points": 100 * (extension["AP50"] - audit["best_validation_AP50"]),
                    "evaluation_device": report["evaluation_device"], "training_versions": report["training_versions"],
                    "evaluation_versions": report["evaluation_versions"],
                    "validation_comparison_AP50_delta_percentage_points": 100 * (extension["AP50"] - result[2]["AP50"]),
                    "GPU_recorded_budget_AP50_delta_percentage_points": audit["delta_AP50_percentage_points"],
                    "remaining_limits": ["Single seed and one validation sequence; not an independent replication.", "Extension selected on validation after the historical official test; no new blind-test claim.", "No detector latency measured by this verification.", "Legacy source inventory/backbone binding limits remain recorded in the evaluation report."],
                    "source_sha256": {str(path.relative_to(root)): digest(path) for path in (
                        audit_path, frozen_path, evaluation / "report.json", evaluation / "predictions.json", evaluation / "metrics.csv",
                        prediction_dir / "baseline_predictions.json", prediction_dir / "ssdlite_predictions.json", prediction_dir / "fasterrcnn_predictions.json",
                        root / "results/metrics/phase4_validation_comparison.csv", root / "results/metrics/phase4_validation_area_bins.csv")},
                    "comparison_csv_sha256": digest(output / "comparison.csv"), "script_sha256": digest(__file__),
                    "new_training": False, "detector_inference_executed": False, "official_test_evaluated": False}
    (output / "verification.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/imported/extension15_20261116/fasterrcnn_seed42_lr0p001_extension15")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/metrics/extension15_validation_20261116")
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/extension15_comparison_20261116")
    parser.add_argument("--parent-archive", type=Path, default=Path('archives/fasterrcnn_trial.zip'))
    args = parser.parse_args()
    result = run_verification(args.root.resolve(), args.run_dir, args.evaluation, args.output, args.parent_archive)
    print(json.dumps({k: result[k] for k in ("status", "selected_epoch", "local_CPU_replay_AP50", "validation_comparison_AP50_delta_percentage_points")}))
