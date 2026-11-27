"""Compare the completed fresh faster_reference run with its controlled variants.

Read-only on archived validation caches: it checks each cache against its audit
(trial, signature, selected checkpoint SHA, versions, protocol), requires the
same 937 validation identities and boxes, re-aggregates the metrics with the
project evaluator and tabulates the recorded per-epoch validation AP50. No
forward pass, no training, no threshold selection, no official test.
"""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfe_events.detection_metrics import evaluate_detection  # noqa: E402

REFERENCE = {"trial": "faster_reference",
             "run": "results/imported/reference_complete_20261119/controlled_faster_reference_v1",
             "audit": "results/metrics/reference_training_20261119/audit.json",
             "validation": "results/metrics/reference_validation_20261119"}
VARIANTS = {
    "faster_small_anchors": {
        "trial": "faster_small_anchors",
        "run": "results/imported/small_anchors_20261117/controlled_faster_small_anchors_v1",
        "audit": "results/metrics/small_anchors_training_20261117/audit.json",
        "validation": "results/metrics/small_anchors_validation_20261117"},
    "faster_seed7": {
        "trial": "faster_seed7",
        "run": "results/imported/seed7_20261121/controlled_faster_seed7_v1",
        "audit": "results/metrics/seed7_training_20261121/audit.json",
        "validation": "results/metrics/seed7_validation_20261121"},
    "faster_seed123": {
        "trial": "faster_seed123",
        "run": "results/imported/seed123_20261121/controlled_faster_seed123_v1",
        "audit": "results/metrics/seed123_training_20261121/audit.json",
        "validation": "results/metrics/seed123_validation_20261121"},
    "faster_resolution320": {
        "trial": "faster_resolution320",
        "run": "results/imported/resolution320_20261122/controlled_faster_resolution320_v1",
        "audit": "results/metrics/resolution320_training_20261122/audit.json",
        "validation": "results/metrics/resolution320_validation_20261122"},
}
HISTORICAL_CURVES = {"historical_trial02_lr0p001": "results/metrics/fasterrcnn_seed42_lr0p001_trial02/epochs.csv"}
SAME_PROTOCOL_GAP = "results/metrics/same_protocol_run_variation_20261119/same_protocol_ap50.csv"
PROTOCOL = {"score_threshold": .5, "iou_threshold": .5, "ap_score_threshold": .001,
            "area_thresholds": (253., 918.), "image_size": (480, 640)}
METRICS = ("TP", "FP", "FN", "precision", "recall", "F1", "mean_iou", "AP50")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def curve(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return {int(r["epoch"]): float(r["validation_AP50"]) for r in csv.DictReader(stream)}


def load_run(root, spec):
    """Return (audit, report, cache) after checking that they describe one run."""
    audit, validation = read(root / spec["audit"]), root / spec["validation"]
    report, cache = read(validation / "report.json"), read(validation / "predictions.json")
    run = root / spec["run"]
    if audit["status"] != "PASS_COMPLETED_CONTROLLED_RUN_AUDIT" or audit["trial_id"] != spec["trial"]:
        raise ValueError(f"{spec['trial']}: audit is not a passing completed run")
    for name, expected in audit["file_sha256"].items():
        if digest(run / name) != expected:
            raise ValueError(f"{spec['trial']}: imported file differs from audit: {name}")
    if digest(validation / "predictions.json") != report["predictions_sha256"]:
        raise ValueError(f"{spec['trial']}: prediction cache hash differs from its report")
    for record in (report, cache):
        if (record["trial_id"] != spec["trial"] or record["run_signature"] != audit["run_signature"]
                or record["selected_epoch"] != audit["selected_epoch"]
                or record.get("official_test_evaluated") is not False):
            raise ValueError(f"{spec['trial']}: validation export does not match the audited run")
    if (report["status"] != "COMPLETE_CONTROLLED_VALIDATION" or cache["split"] != "validation"
            or cache["checkpoint_sha256"] != audit["file_sha256"]["best.pt"]
            or report["training_versions"] != audit["training_versions"]
            or len(cache["predictions"]) != 937 or len(cache["samples"]) != 937):
        raise ValueError(f"{spec['trial']}: incomplete or unbound validation export")
    return audit, report, cache


def same_ground_truth(first, second):
    keys = ("sequence", "annotation_index", "t_end_us", "split", "boxes")
    if [[s[k] for k in keys] for s in first] != [[s[k] for k in keys] for s in second]:
        raise ValueError("Validation identities or GT boxes differ between runs")


def metric_row(name, predictions, samples, recorded):
    metrics = evaluate_detection(predictions, samples, **PROTOCOL)
    if any(metrics[k] != recorded[k] for k in METRICS) or metrics["by_area"] != recorded["by_area"]:
        raise ValueError(f"{name}: re-aggregated metrics differ from the exported report")
    row = {"method": name, "split": "validation", "sequence": "zurich_city_00_a", "examples": len(samples),
           "score_threshold": PROTOCOL["score_threshold"], **{k: metrics[k] for k in METRICS}}
    for area, values in metrics["by_area"].items():
        row.update({f"{area}_{k}": values[k] for k in ("gt_count", "TP", "recall", "AP50")})
    return row


def seed_dispersion(seeds):
    """Mean, sample standard deviation and range over runs that differ only by seed (percent)."""
    import statistics
    out = {"seeds": " ".join(str(seed) for seed, _ in sorted(seeds, key=lambda item: item[0])), "runs": len(seeds)}
    for key in ("precision", "recall", "F1", "AP50"):
        values = [100 * row[key] for _, row in seeds]
        out.update({f"{key}_mean_pct": statistics.fmean(values),
                    f"{key}_std_pct": statistics.stdev(values) if len(values) > 1 else None,
                    f"{key}_min_pct": min(values), f"{key}_max_pct": max(values)})
    return out


SSDLITE = {
    "reference": {"trial": "ssdlite_reference",
                  "run": "results/imported/ssdlite_reference_20261122/controlled_ssdlite_reference_v1",
                  "audit": "results/metrics/ssdlite_reference_training_20261122/audit.json",
                  "validation": "results/metrics/ssdlite_reference_validation_20261122"},
    "variants": {name: {"trial": name, "run": f"results/imported/{name}_DATE/controlled_{name}_v1",
                        "audit": f"results/metrics/{name}_training_DATE/audit.json",
                        "validation": f"results/metrics/{name}_validation_DATE"}
                 for name in ("ssdlite_seed7", "ssdlite_seed123", "ssdlite_batch8")},
    "historical": {"historical_ssdlite_trial01_lr0p005": "results/metrics/ssdlite_seed42_lr0p005_trial01/epochs.csv"},
    "score_threshold": .2,
}


def resolve_dated(root, spec):
    """Replace the DATE placeholder by the latest imported date found on disk (or keep it unresolved)."""
    if "DATE" not in spec["audit"]:
        return spec
    pattern = spec["audit"].replace("DATE", "*")
    found = sorted(Path(root).glob(pattern))
    if not found:
        return spec
    date = found[-1].parent.name.rsplit("_", 1)[-1]
    return {key: value.replace("DATE", date) if isinstance(value, str) else value for key, value in spec.items()}


def configure(family, root=ROOT):
    """Select the comparison family: Faster R-CNN (default) or SSDLite320 with its own reference."""
    global REFERENCE, VARIANTS, HISTORICAL_CURVES, SAME_PROTOCOL_GAP
    if family == "ssdlite":
        REFERENCE = SSDLITE["reference"]
        VARIANTS = {name: resolve_dated(root, spec) for name, spec in SSDLITE["variants"].items()}
        HISTORICAL_CURVES = SSDLITE["historical"]
        SAME_PROTOCOL_GAP = None
        PROTOCOL["score_threshold"] = SSDLITE["score_threshold"]
    elif family != "faster":
        raise ValueError("family must be faster or ssdlite")


def compare(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory; previous results are preserved.")
    ref_audit, ref_report, ref_cache = load_run(root, REFERENCE)
    rows = [metric_row(REFERENCE["trial"], ref_cache["predictions"], ref_cache["samples"], ref_report["metrics"])]
    audits = {REFERENCE["trial"]: ref_audit}
    available = {name: spec for name, spec in VARIANTS.items()
                 if (root / spec["audit"]).is_file() and (root / spec["validation"] / "report.json").is_file()}
    for name, spec in available.items():
        audit, report, cache = load_run(root, spec)
        changed = audit["settings"].get("changed_factor")
        expected = {k: v for k, v in ref_audit["settings"].items() if k not in ("changed_factor", "reference_trial")}
        observed = {k: v for k, v in audit["settings"].items() if k not in ("changed_factor", "reference_trial")}
        allowed = {"seed": {"seed"}, "batch_size": {"batch_size"}}.get(changed, {"variant"})
        if (audit["training_versions"] != ref_audit["training_versions"]
                or {k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k)} - allowed):
            raise ValueError(f"{name}: versions or settings differ beyond its declared factor ({changed})")
        same_ground_truth(ref_cache["samples"], cache["samples"])
        rows.append(metric_row(name, cache["predictions"], cache["samples"], report["metrics"]))
        audits[name] = audit
    for row in rows:
        row.update({f"delta_vs_reference_{k}_pct_points": 100 * (row[k] - rows[0][k])
                    for k in ("precision", "recall", "F1", "AP50")})
    curves = {REFERENCE["trial"]: curve(root / REFERENCE["run"] / "epochs.csv"),
              **{n: curve(root / s["run"] / "epochs.csv") for n, s in available.items()},
              **{n: curve(root / p) for n, p in HISTORICAL_CURVES.items()}}
    epochs = sorted(set.intersection(*(set(c) for c in curves.values())))
    epoch_rows = [{"epoch": e, **{f"{n}_AP50_pct": 100 * c[e] for n, c in curves.items()}} for e in epochs]
    seeds = [(audits[r["method"]]["settings"]["seed"], r) for r in rows
             if r["method"] == REFERENCE["trial"] or audits[r["method"]]["settings"].get("changed_factor") == "seed"]
    dispersion = [seed_dispersion(seeds)] if len(seeds) >= 2 else []
    output.mkdir(parents=True)
    tables = [("comparison.csv", rows), ("epochs_ap50.csv", epoch_rows)]
    if dispersion:
        tables.append(("seed_dispersion.csv", dispersion))
    for filename, table in tables:
        with (output / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    gaps = None
    if SAME_PROTOCOL_GAP:
        with (root / SAME_PROTOCOL_GAP).open(encoding="utf-8") as stream:
            gaps = [float(r["absolute_difference_pct_points"]) for r in csv.DictReader(stream)]
    proof = {
        "status": "PASS_REFERENCE_VARIANT_COMPARISON", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Descriptive validation comparison of signed controlled runs; no forward, training, "
                 "threshold selection or official-test evaluation.",
        "reference": {"trial": REFERENCE["trial"], "run_signature": ref_audit["run_signature"],
                      "selected_epoch": ref_audit["selected_epoch"], "sessions": len(ref_audit["sessions"]),
                      "gpu_names": sorted({s["hardware"]["gpu_name"] for s in ref_audit["sessions"]})},
        "seed_dispersion": dispersion,
        "variants": {n: {"run_signature": a["run_signature"], "selected_epoch": a["selected_epoch"],
                         "changed_factor": a["settings"].get("changed_factor"), "seed": a["settings"]["seed"]}
                     for n, a in audits.items() if n != REFERENCE["trial"]},
        "shared": {"training_versions": ref_audit["training_versions"], "seed": ref_audit["settings"]["seed"],
                   "validation_examples": 937, "ground_truth_identical": True},
        "metrics_reaggregated_equal_to_exports": len(rows),
        "observed_same_protocol_AP50_gaps_pct_points": gaps,
        "limits": ["Variants other than seed runs have a single seed; one validation sequence",
                   "Seed dispersion uses the sample standard deviation of very few runs",
                   "One observed same-protocol pair (gaps listed) is not a standard deviation",
                   "Posthoc validation after the historical test; no new blind-test claim"],
        "source_sha256": {p: digest(root / p) for p in (
            REFERENCE["audit"], f"{REFERENCE['validation']}/report.json", f"{REFERENCE['validation']}/predictions.json",
            *(s["audit"] for s in available.values()), *(f"{s['validation']}/predictions.json" for s in available.values()),
            *([SAME_PROTOCOL_GAP] if SAME_PROTOCOL_GAP else []), *HISTORICAL_CURVES.values())},
        "comparison_csv_sha256": digest(output / "comparison.csv"),
        "epochs_csv_sha256": digest(output / "epochs_ap50.csv"), "script_sha256": digest(__file__),
        "new_training": False, "detector_inference_executed": False, "official_test_evaluated": False,
    }
    (output / "verification.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows, epoch_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/reference_comparison_20261119")
    parser.add_argument("--family", choices=("faster", "ssdlite"), default="faster")
    args = parser.parse_args()
    configure(args.family, args.root)
    rows, epoch_rows = compare(args.root, args.output)
    print(json.dumps({"comparison": rows, "epochs": epoch_rows}, indent=1))
