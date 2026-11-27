"""Tabulate the event-SGBM case studies per sequence (zurich_city_04_e, thun_00_a).

Read-only on the two runs' CSVs. Each row keeps its own sequence: no pooled
"general performance" is produced. Parameters are identical between runs;
this script checks it from the two metadata files.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"zurich_city_04_e": ROOT / "results",
        "thun_00_a": ROOT / "results/stereo_thun_00a_20261122"}
OUTPUT = ROOT / "results/stereo_thun_00a_20261122/two_sequences"
COLUMNS = ("evaluated_frames", "mae_px", "rmse_px", "1pe_pct", "2pe_pct", "3pe_pct", "gt_valid_pct",
           "pred_valid_pct", "intersection_pct", "pred_valid_on_gt_pct", "depth_mae_m", "depth_rmse_m")
IGNORED = {"sequence", "preview_gt_index", "download_manifest", "parameter_policy"}


def summary(metrics_csv, sequence):
    with Path(metrics_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["sequence"] for r in rows} != {sequence}:
        raise ValueError(f"{metrics_csv} does not describe only {sequence}")
    return [{"sequence": sequence, "window_ms": int(r["window_us"]) // 1000, **{k: r[k] for k in COLUMNS}} for r in rows]


def main():
    configs = {s: json.loads((base / "reports/phase3_metadata.json").read_text(encoding="utf-8"))["config"]
               for s, base in RUNS.items()}
    shared = [{k: v for k, v in c.items() if k not in IGNORED} for c in configs.values()]
    if shared[0] != shared[1]:
        raise ValueError("The two stereo runs do not use identical parameters")
    rows = [row for s, base in RUNS.items() for row in summary(base / "metrics/phase3_sequence_metrics.csv", s)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "stereo_per_sequence.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources = {str((base / name).relative_to(ROOT)).replace("\\", "/"): sha256((base / name).read_bytes()).hexdigest()
               for base in RUNS.values() for name in ("metrics/phase3_sequence_metrics.csv", "reports/phase3_metadata.json")}
    (OUTPUT / "provenance.json").write_text(json.dumps({
        "source_status": "DSEC_OFFICIAL_REAL_DATA", "sequences": list(RUNS), "identical_parameters": True,
        "scope": "Two training-sequence case studies reported per sequence; no pooled metric, no tuning on thun_00_a",
        "sources_sha256": sources}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
