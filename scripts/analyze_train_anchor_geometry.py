"""Compare declared anchor geometry on train GT without a detector forward."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou, clip_boxes_to_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfe_events.mod_data import _manifest_split, load_mod_boxes


def anchors_for_trace(architecture, sizes):
    """Use native AnchorGenerator on the archived feature grids, not learned features."""
    shapes = architecture["feature_shapes"]
    ratios = architecture["anchor_aspect_ratios"]
    if (shapes != [[15, 20], [15, 20], [8, 10]] or len(sizes) != len(shapes)
            or any(len(s) * len(r) != 15 for s, r in zip(sizes, ratios))):
        raise ValueError("Expected the archived three-level 15-anchors-per-location geometry.")
    generator = AnchorGenerator(tuple(tuple(s) for s in sizes), tuple(tuple(r) for r in ratios))
    image = ImageList(torch.zeros((1, 3, 480, 640)), [(480, 640)])
    placeholder_grids = [torch.zeros((1, 1, h, w)) for h, w in shapes]
    anchors = generator(image, placeholder_grids)[0].to(torch.float64)
    if anchors.shape != (10200, 4):
        raise ValueError("Anchor cardinality changed; this is not the declared control.")
    return anchors


def best_anchor_ious(anchors, boxes, *, chunk=128):
    """Native continuous-coordinate IoU in bounded GT chunks, including empty GT."""
    anchors = torch.as_tensor(anchors, dtype=torch.float64)
    boxes = torch.as_tensor(boxes, dtype=torch.float64).reshape(-1, 4)
    if (anchors.ndim != 2 or anchors.shape[1:] != (4,) or not len(anchors)
            or not torch.isfinite(anchors).all() or not torch.isfinite(boxes).all()
            or torch.any(anchors[:, 2:] <= anchors[:, :2]) or torch.any(boxes[:, 2:] <= boxes[:, :2])
            or isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError("Require finite nondegenerate anchors/GT and a positive chunk size.")
    if not len(boxes):
        return np.empty(0, dtype=np.float64)
    return torch.cat([box_iou(boxes[start:start+chunk], anchors).max(dim=1).values
                      for start in range(0, len(boxes), chunk)]).numpy()


def train_boxes(rows):
    if not rows or any(row.get("split") != "train" for row in rows):
        raise ValueError("Only nonempty train rows may enter the geometry diagnostic.")
    populations = [load_mod_boxes(row["annotation_path"]) for row in rows]
    return np.concatenate(populations, axis=0)


def run(registry_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory.")
    registry_raw = Path(registry_path).read_bytes()
    registry = json.loads(registry_raw)
    sizes = registry["trials"]["faster_small_anchors"]["variant"]["anchor_sizes"]
    if registry.get("status") != "PREPARED_NOT_RUN" or sizes != [[8, 16, 32, 64, 128]] * 3:
        raise ValueError("Use the predeclared small-anchor trial.")
    trace_path = ROOT / "results/metrics/phase4_rpn_diagnostic/summary.json"
    trace_raw = trace_path.read_bytes()
    architecture = json.loads(trace_raw)["architecture"]
    config_raw = (ROOT / "configs/phase4_final_evaluation.json").read_bytes()
    config = json.loads(config_raw)
    manifest = ROOT / config["manifest"]
    rows, provenance = _manifest_split(manifest, "train", require_rgb=False)
    if provenance["manifest_sha256"] != config["source_manifest_sha256"]:
        raise ValueError("Manifest differs from the frozen split.")
    boxes = train_boxes(rows)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    bins = np.searchsorted(config["evaluation"]["area_thresholds"], areas, side="left")
    torch.set_num_threads(2)
    output_rows = []
    vectors = {"train_gt_areas": areas}
    for name, anchor_sizes in (("native_reference", architecture["anchor_sizes"]), ("small_anchors", sizes)):
        raw = anchors_for_trace(architecture, anchor_sizes)
        for geometry, anchors in (("raw_training_anchors", raw),
                                   ("clipped_diagnostic_anchors", clip_boxes_to_image(raw, (480, 640)))):
            # Clipping can create zero-area boxes outside the frame; they cannot cover GT.
            valid = torch.all(anchors[:, 2:] > anchors[:, :2], dim=1)
            values = best_anchor_ious(anchors[valid], boxes)
            vectors[name + "_" + geometry] = values
            for label, mask in (("all", np.ones(len(boxes), dtype=bool)),
                                 ("small", bins == 0), ("medium", bins == 1), ("large", bins == 2)):
                count = int(mask.sum())
                covered = int(np.count_nonzero(values[mask] >= .5))
                output_rows.append({"split": "train", "variant": name, "geometry": geometry,
                                    "group": label, "gt_count": count, "covered_iou50": covered,
                                    "coverage_iou50_pct": 100*covered/count if count else None,
                                    "mean_best_iou": float(values[mask].mean()) if count else None,
                                    "anchors_per_image": len(raw), "detector_forward": False})
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "coverage.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader(); writer.writerows(output_rows)
    np.savez_compressed(output / "per_gt_max_iou.npz", **vectors)
    report = {"status": "COMPLETE_TRAIN_GEOMETRY_ONLY", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Fixed native grids from the archived backbone trace; no detector forward or learned RPN proposals.",
              "train_images": len(rows), "train_gt_boxes": len(boxes), "manifest_sha256": provenance["manifest_sha256"],
              "registry_sha256": sha256(registry_raw).hexdigest(), "feature_trace_sha256": sha256(trace_raw).hexdigest(),
              "config_sha256": sha256(config_raw).hexdigest(), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_geometry": architecture, "small_anchor_sizes": sizes, "IoU_dtype": "float64",
              "gt_order": "manifest train rows sorted by sequence/index; boxes in annotation order",
              "coverage_csv_sha256": sha256(csv_path.read_bytes()).hexdigest(),
              "per_gt_sha256": sha256((output/"per_gt_max_iou.npz").read_bytes()).hexdigest(),
              "training_updates": 0, "detector_forward_calls": 0, "held_out_annotations_used": False,
              "limitations": ["Geometric coverage is not recall of trained RPN/ROI predictions.",
                              "Low-quality matches remain enabled during native RPN training; IoU<0.5 does not imply no positive anchor.",
                              "No trained weights may be evaluated with changed anchors as if this were a trained control."],
              "rows": output_rows}
    (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "train_images": len(rows), "gt_boxes": len(boxes)}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs/controlled_detection_trials.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/metrics/priority_anchor_train_geometry_20261115")
    args = parser.parse_args()
    run(args.registry, args.output)
