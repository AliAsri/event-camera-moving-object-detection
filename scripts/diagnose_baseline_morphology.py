"""Evaluate a declared morphology grid on validation without changing the frozen baseline."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from predict_mod_baseline import validation_rows
from pfe_events.detection_baseline import detect_active_regions
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.io import DsecReaderCache
from pfe_events.mod_data import load_mod_boxes
from pfe_events.rectification import rectify_events
from pfe_events.representations import event_counts

GRID = tuple(product((3, 5, 8), (20, 40), (0, 3, 5)))
FROZEN_CONFIG_SHA = "34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387"


def verify_selection(config_path, manifest_path):
    raw = Path(config_path).read_bytes()
    if sha256(raw).hexdigest() != FROZEN_CONFIG_SHA:
        raise ValueError("Frozen evaluation configuration differs from the approved snapshot.")
    selection = json.loads(raw)
    if sha256(Path(manifest_path).read_bytes()).hexdigest() != selection["source_manifest_sha256"]:
        raise ValueError("Validation manifest provenance differs from the frozen selection.")
    return selection


def collect_predictions(rows, *, grid=GRID, window_us=10000):
    """Read each validation window once; only the declared morphology varies."""
    if not rows or any(row.get("split") != "validation" for row in rows):
        raise ValueError("Only nonempty validation rows are accepted.")
    identities = [(row["sequence"], row["annotation_index"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate validation samples.")
    if tuple(grid) != GRID:
        raise ValueError("Use the declared 18-configuration grid.")
    predictions = {settings: [] for settings in grid}
    targets = []
    with DsecReaderCache(2, 2) as reader:
        for index, row in enumerate(rows, 1):
            end = row["t_end_us"]
            events = reader.read_window(row["event_path"], end-window_us, end)
            events, _ = rectify_events(events, reader.load_map(row["rectify_map_path"]))
            counts = event_counts(events)
            for settings in grid:
                result = detect_active_regions(counts, *settings)
                predictions[settings].append({key: value.tolist() for key, value in result.items()})
            boxes = load_mod_boxes(row["annotation_path"])
            targets.append({"boxes": boxes, "labels": np.ones(len(boxes), dtype=np.int64)})
            if index % 100 == 0 or index == len(rows):
                print(json.dumps({"stage": "validation_baseline", "completed": index,
                                  "total": len(rows)}), flush=True)
    return predictions, targets


def evaluate_grid(predictions, targets, selection):
    baseline, evaluation = selection["baseline"], selection["evaluation"]
    frozen = (baseline["min_count"], baseline["min_area"], baseline["morph_kernel"])
    if set(predictions) != set(GRID):
        raise ValueError("Incomplete or unexpected morphology grid.")
    output = []
    for settings in GRID:
        if len(predictions[settings]) != len(targets):
            raise ValueError("All candidates must contain the same validation images.")
        metrics = evaluate_detection(predictions[settings], targets,
                    score_threshold=baseline["score_threshold"],
                    iou_threshold=evaluation["iou_threshold"],
                    ap_score_threshold=evaluation["ap_score_threshold"],
                    area_thresholds=evaluation["area_thresholds"], image_size=selection["image_size"])
        output.append({"split": "validation", "image_count": len(targets),
                       "min_count": settings[0], "min_area": settings[1], "morph_kernel": settings[2],
                       "frozen_reference": settings == frozen, "new_selection": False,
                       "score_threshold": baseline["score_threshold"],
                       **{key: metrics[key] for key in ("TP", "FP", "FN", "precision", "recall", "F1", "AP50")}})
    return output


def run(manifest, config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing diagnostics are preserved.")
    selection = verify_selection(config, manifest)
    rows, provenance = validation_rows(manifest)
    cv2.setNumThreads(1)
    predictions, targets = collect_predictions(rows, window_us=selection["event_representation"]["window_us"])
    result = evaluate_grid(predictions, targets, selection)
    # The original six rows are an independent replay check, not a new selection.
    original_path = ROOT / "results/metrics/phase4_validation_baseline_grid.csv"
    with original_path.open(encoding="utf-8", newline="") as stream:
        original = {(int(r["min_count"]), int(r["min_area"])): float(r["AP50"])
                    for r in csv.DictReader(stream)}
    replay = [{"min_count": r["min_count"], "min_area": r["min_area"],
               "AP50_delta": r["AP50"]-original[(r["min_count"], r["min_area"]) ]}
              for r in result if r["morph_kernel"] == 0]
    if any(abs(r["AP50_delta"]) > 1e-12 for r in replay):
        raise ValueError("Original baseline rows do not reproduce; no diagnostic published.")
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "validation_grid.csv"
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader(); writer.writerows(result)
    report = {"status": "COMPLETE_POSTHOC_VALIDATION_DIAGNOSTIC",
              "created_utc": datetime.now(timezone.utc).isoformat(), "source_status": provenance["source_status"],
              "scope": "Validation-only activity-region grid; no ego-motion compensation or model training.",
              "source_manifest_sha256": provenance["manifest_sha256"], "frozen_config_sha256": FROZEN_CONFIG_SHA,
              "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "original_grid_sha256": sha256(original_path.read_bytes()).hexdigest(),
              "grid_csv_sha256": sha256(destination.read_bytes()).hexdigest(),
              "validation_images": len(rows), "gt_count": sum(len(t["boxes"]) for t in targets),
              "declared_grid": [list(values) for values in GRID], "original_six_replay": replay,
              "new_baseline_selected": False, "frozen_baseline": selection["baseline"],
              "new_training": False, "official_test_evaluated": False,
              "versions": {"opencv": cv2.__version__, "numpy": np.__version__}, "rows": result}
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                                       encoding="utf-8")
    print(json.dumps({"status": report["status"], "configurations": len(result),
                      "original_six_reproduced": True, "new_selection": False}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/derived/dsec_mod/manifest.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4_final_evaluation.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/priority_baseline_morphology_20261115")
    args = parser.parse_args()
    run(args.manifest, args.config, args.output)
