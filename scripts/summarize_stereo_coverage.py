"""Summarize archived stereo coverage with an explicit missing-as-failure policy."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
POLICY = "CUSTOM_GT_MISSING_AS_FAILURE_3PX"
COUNTS = ("pixel_count", "gt_valid_count", "pred_valid_count", "intersection_count",
          "gt_without_valid_pred_count", "bad3_count")


def _integer(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be a nonnegative integer")
    if isinstance(value, str) and not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return result


def _percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def summarize_rows(rows):
    """Pool disjoint pixel counts, never per-frame percentages.

    bad3_count records observed absolute disparity error > 3 px on the valid
    intersection. A missing prediction is a policy failure, not a measured
    disparity error. Empty GT/intersection denominators remain undefined.
    """
    groups, identities = {}, {}
    for row in rows:
        names = ("source_status", "sequence", "method")
        if any(not isinstance(row.get(name), str) or not row[name] for name in names):
            raise ValueError("source_status, sequence and method must be nonempty strings")
        try:
            counts = {name: _integer(row[name], name) for name in COUNTS}
            window = _integer(row["window_us"], "window_us", positive=True)
            index = _integer(row["gt_index"], "gt_index")
            end_us = _integer(row["end_us"], "end_us")
        except KeyError as error:
            raise ValueError(f"Missing required column: {error.args[0]}") from error
        pixels, gt, pred, intersection, missing, bad = (counts[name] for name in COUNTS)
        if (gt > pixels or pred > pixels or intersection > min(gt, pred)
                or gt + pred - intersection > pixels
                or missing != gt - intersection or bad > intersection):
            raise ValueError("Inconsistent coverage or bad3_count")
        key = (*(row[name] for name in names), window)
        group = groups.setdefault(key, {"counts": dict.fromkeys(COUNTS, 0), "indices": set()})
        if index in group["indices"]:
            raise ValueError("Duplicate GT index within one window")
        group["indices"].add(index)
        identity = (*(row[name] for name in names), index)
        gt_signature = (end_us, pixels, gt)
        if identity in identities and identities[identity] != gt_signature:
            raise ValueError("GT identity/counts differ across windows")
        identities[identity] = gt_signature
        for name, value in counts.items():
            group["counts"][name] += value
    if not groups:
        raise ValueError("No stereo records to summarize")
    output = []
    for (status, sequence, method, window), group in sorted(groups.items()):
        counts = group["counts"]
        gt, intersection = counts["gt_valid_count"], counts["intersection_count"]
        failure_count = counts["bad3_count"] + counts["gt_without_valid_pred_count"]
        output.append({"source_status": status, "sequence": sequence, "method": method,
                       "window_us": window, "evaluated_frames": len(group["indices"]),
                       "policy": POLICY, "official_dsec_metric": False, **counts,
                       "conditional_3pe_pct": _percentage(counts["bad3_count"], intersection),
                       "pred_valid_on_gt_pct": _percentage(intersection, gt),
                       "gt_without_valid_pred_pct": _percentage(counts["gt_without_valid_pred_count"], gt),
                       "custom_failure_count": failure_count,
                       "custom_failure_gt_pct": _percentage(failure_count, gt)})
    return output


def generate(source, csv_output, report_output):
    source, csv_output, report_output = map(Path, (source, csv_output, report_output))
    if len({path.resolve() for path in (source, csv_output, report_output)}) != 3:
        raise ValueError("Input and the two output paths must be distinct")
    for path in (csv_output, report_output):
        if path.exists():
            raise FileExistsError(f"Choose a new output path: {path}")
    raw = source.read_bytes()
    rows = summarize_rows(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    report = {
        "status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(source), "input_sha256": sha256(raw).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "metrics_csv": str(csv_output), "policy": POLICY, "official_dsec_metric": False,
        "formula": "100 * (bad3_count + gt_without_valid_pred_count) / gt_valid_count",
        "observed_error_rule": "absolute disparity error strictly greater than 3 px on valid GT/prediction intersection",
        "missing_prediction_rule": "Policy failure; actual disparity error is unobserved and is not imputed.",
        "aggregation": "Sum pixel counts before division; no mean of per-frame percentages.",
        "undefined_denominator": "null in JSON, empty field in CSV; never zero error",
        "no_new_sgbm_inference_or_training": True,
        "common_pixel_comparison": "NOT_RUN: archived per-frame aggregate counts do not identify common pixels across windows",
        "rows": rows,
    }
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
    parser.add_argument("--input", type=Path, default=ROOT / "results/metrics/phase3_per_timestamp.csv")
    parser.add_argument("--metrics-output", type=Path,
                        default=ROOT / "results/metrics/priority_stereo_coverage_policy.csv")
    parser.add_argument("--report-output", type=Path,
                        default=ROOT / "results/reports/priority_stereo_coverage_policy.json")
    args = parser.parse_args()
    report = generate(args.input, args.metrics_output, args.report_output)
    print(json.dumps({"status": report["status"], "policy": POLICY,
                      "official_dsec_metric": False, "rows": len(report["rows"])}, indent=2))


if __name__ == "__main__":
    main()
