"""Tabulate validation AP50 of two archived runs that share one training protocol.

The historical Faster R-CNN trial (LR 0.001, seed 42, batch 2) and the fresh
controlled reference use the same declared settings. Their per-epoch gaps give
an observed run-to-run difference on the same validation split. With one pair
this is a single observation, not a variance estimate. Read-only on archives.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "historical_trial02": "results/metrics/fasterrcnn_seed42_lr0p001_trial02/epochs.csv",
    "fresh_reference": "results/imported/reference_complete_20261119/controlled_faster_reference_v1/epochs.csv",
}


def read_ap50(path):
    with (ROOT / path).open(encoding="utf-8-sig") as stream:
        return {int(row["epoch"]): float(row["validation_AP50"]) for row in csv.DictReader(stream)}


def compare(first, second):
    """Return rows for epochs present in both runs, AP50 in percent."""
    rows = []
    for epoch in sorted(first.keys() & second.keys()):
        a, b = 100 * first[epoch], 100 * second[epoch]
        rows.append({"epoch": epoch, "historical_trial02_AP50_pct": a, "fresh_reference_AP50_pct": b,
                     "difference_pct_points": b - a, "absolute_difference_pct_points": abs(b - a)})
    return rows


def main():
    curves = {name: read_ap50(path) for name, path in RUNS.items()}
    rows = compare(curves["historical_trial02"], curves["fresh_reference"])
    output = ROOT / "results/metrics/same_protocol_run_variation_20261119"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "same_protocol_ap50.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source_status": "ARCHIVED_COLAB_RUNS_READ_ONLY",
        "sources": {name: {"path": path, "sha256": sha256((ROOT / path).read_bytes()).hexdigest()}
                    for name, path in RUNS.items()},
        "shared_protocol": "fasterrcnn_mobilenet_v3_large_fpn, LR 0.001, seed 42, batch 2, SGD, no augmentation, c_max 12, 10 ms",
        "known_differences": ("Different Colab sessions; both run_metadata.json record Tesla T4 and identical "
                              "torch/torchvision/numpy/h5py/hdf5plugin/pycocotools versions; cuDNN deterministic "
                              "mode and torch.use_deterministic_algorithms were not enabled; the controlled "
                              "runner code differs from the historical runner (same declared settings)"),
        "scope": "Single pair of runs on one validation sequence; not a standard deviation",
        "epochs_compared": [row["epoch"] for row in rows],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
