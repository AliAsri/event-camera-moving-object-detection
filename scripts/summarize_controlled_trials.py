"""Aggregate independent seed validation exports with identical controlled science."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_controlled_detection as controlled
from evaluate_controlled_validation import PROTOCOL

COMPARISON_KEYS = ("training_versions", "evaluation_versions", "training_code_sha256", "registry_sha256",
                   "backbone", "upstream_manifest_sha256", "validation_identity_sha256", "protocol",
                   "training_gpu_names", "evaluation_device")
METRICS = ("AP50", "precision", "recall", "F1")


def validate_cached_export(report, cache):
    """Bind a seed report to the selected checkpoint and every validation identity."""
    samples = cache.get("samples", [])
    identities = [(s["sequence"], s["annotation_index"], s["t_end_us"]) for s in samples]
    if (cache.get("run_signature") != report.get("run_signature")
            or cache.get("trial_id") != report.get("trial_id") or cache.get("settings") != report.get("settings")
            or cache.get("split") != "validation" or cache.get("official_test_evaluated") is not False
            or cache.get("selected_epoch") != report.get("selected_epoch")
            or cache.get("checkpoint_sha256") != report["source_sha256"]["best.pt"]
            or cache.get("model") != report.get("model")
            or cache.get("upstream_manifest_sha256") != report.get("upstream_manifest_sha256")
            or len(samples) != 937 or len(cache.get("predictions", [])) != 937
            or len(set(identities)) != 937 or any(s.get("split") != "validation" for s in samples)
            or {s[0] for s in identities} != {"zurich_city_00_a"}
            or sha256(json.dumps(identities).encode()).hexdigest() != report.get("validation_identity_sha256")):
        raise ValueError("Validation cache identities, selected checkpoint or model differ from the report.")


def summarize(records):
    """One configuration, distinct initialization seeds; n=1 has undefined sample SD."""
    if not records:
        raise ValueError("At least one completed validation export is required.")
    key, seeds, signatures, observations = None, set(), set(), []
    expected = controlled.expected_trials()
    for report in records:
        if (report.get("status") != "COMPLETE_CONTROLLED_VALIDATION"
                or report.get("source_kind") != "CONTROLLED_TRIAL"
                or report.get("official_test_evaluated") is not False
                or report.get("new_training") is not False or report.get("validation_examples") != 937):
            raise ValueError("Only complete 937-image validation exports are accepted.")
        settings = report["settings"]
        if settings != expected.get(report["trial_id"]) or settings["changed_factor"] not in ("none", "seed"):
            raise ValueError("Aggregate reference/seed replicas only, never unlike ablations.")
        threshold = .5 if settings["model"] == controlled.FASTER else .2
        if report.get("protocol") != {**PROTOCOL, "score_threshold": threshold}:
            raise ValueError("Validation metric protocol is not the fixed operating/AP protocol.")
        scientific = {k: v for k, v in settings.items() if k not in ("seed", "changed_factor", "reference_trial")}
        current = {"settings_without_seed": scientific, **{k: report[k] for k in COMPARISON_KEYS}}
        if key is not None and current != key:
            raise ValueError("Seed exports differ in science, versions, inputs, hardware or evaluation protocol.")
        key = current
        if settings["seed"] in seeds or report["run_signature"] in signatures:
            raise ValueError("Repeated seed or run signature cannot be counted as an independent replicate.")
        seeds.add(settings["seed"]); signatures.add(report["run_signature"])
        values = {k: report["metrics"][k] for k in METRICS}
        values["small_recall"] = report["metrics"]["by_area"]["small"]["recall"]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError("Metrics must be finite fractions on the same validation population.")
        observations.append(values)
    stats = {name: {"n": len(observations), "mean": statistics.mean(row[name] for row in observations),
                    "sample_standard_deviation": statistics.stdev(row[name] for row in observations) if len(observations)>1 else None}
             for name in observations[0]}
    return {"status": "COMPLETE_SEED_SUMMARY", "scope": "Posthoc validation-only independent seed aggregation",
            "seed_count": len(seeds), "seeds": sorted(seeds), "comparability": key, "metrics": stats,
            "metric_units": "fractions",
            "standard_deviation_definition": "Sample SD (n-1); null for one seed; no missing-seed imputation.",
            "official_test_evaluated": False, "new_training": False}


def run(paths, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new seed-summary output.")
    records, provenance = [], []
    for path in map(Path, paths):
        raw = path.read_bytes(); report = json.loads(raw)
        prediction = path.parent / "predictions.json"
        raw_prediction = prediction.read_bytes()
        cache = json.loads(raw_prediction)
        if (sha256(raw_prediction).hexdigest() != report["predictions_sha256"]
                or sha256((path.parent/"metrics.csv").read_bytes()).hexdigest() != report["metrics_csv_sha256"]):
            raise ValueError("Validation prediction export differs from its report.")
        validate_cached_export(report, cache)
        records.append(report)
        provenance.append({"path": str(path), "sha256": sha256(raw).hexdigest()})
    report = {**summarize(records), "input_reports": provenance}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.reports, args.output), ensure_ascii=False))
