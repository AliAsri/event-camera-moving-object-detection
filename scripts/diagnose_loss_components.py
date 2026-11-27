"""Measure Faster R-CNN loss components of saved checkpoints on a fixed subset.

The archived training logs only contain the summed loss, which rises from one
epoch to the next while validation AP50 improves. This CPU diagnostic replays
the native training-mode loss (no gradient, no optimizer) for several saved
checkpoints on the SAME rows with the SAME sampling seeds, and records the
foreground fraction of the ROI mini-batch, to see which component moves.

It never trains, never touches the official test split and never changes
selected weights, thresholds or reported results.
"""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pfe_events.detection_models import build_detector  # noqa: E402
from pfe_events.mod_data import ModFrameDataset  # noqa: E402

FASTER = "fasterrcnn_mobilenet_v3_large_fpn"
LOSS_KEYS = ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg")


def evenly_spaced(count, samples):
    """Deterministic, sorted, duplicate-free positions over [0, count)."""
    if count < 1 or samples < 1:
        raise ValueError("count and samples must be positive")
    if samples >= count:
        return list(range(count))
    return sorted({int(v) for v in np.floor(np.linspace(0, count - 1, samples))})


def summarize(records):
    """Average per-image component losses and ROI foreground statistics."""
    if not records:
        raise ValueError("No records to summarize")
    out = {key: float(np.mean([r[key] for r in records])) for key in LOSS_KEYS}
    out["loss_total"] = float(sum(out[key] for key in LOSS_KEYS))
    out["roi_sampled_mean"] = float(np.mean([r["roi_sampled"] for r in records]))
    out["roi_foreground_mean"] = float(np.mean([r["roi_foreground"] for r in records]))
    sampled = sum(r["roi_sampled"] for r in records)
    out["roi_foreground_fraction"] = float(sum(r["roi_foreground"] for r in records) / sampled) if sampled else None
    out["images"] = len(records)
    out["images_with_gt"] = int(sum(r["gt_count"] > 0 for r in records))
    return out


def _record_roi_labels(model, store):
    """Wrap the native sampler to count foreground ROIs; return an undo function."""
    original = model.roi_heads.select_training_samples

    def wrapper(proposals, targets):
        result = original(proposals, targets)
        labels = result[2]
        store["sampled"] = int(sum(len(item) for item in labels))
        store["foreground"] = int(sum(int((item > 0).sum()) for item in labels))
        return result

    model.roi_heads.select_training_samples = wrapper
    return lambda: setattr(model.roi_heads, "select_training_samples", original)


def measure(model, dataset, positions, seed):
    model.train()
    store, records = {}, []
    undo = _record_roi_labels(model, store)
    try:
        with torch.no_grad():
            for position in positions:
                image, target = dataset[position]
                target = {"boxes": target["boxes"], "labels": target["labels"]}
                torch.manual_seed(seed + position)
                losses = model([image], [target])
                records.append({**{key: float(losses[key]) for key in LOSS_KEYS},
                                "roi_sampled": store["sampled"], "roi_foreground": store["foreground"],
                                "gt_count": int(len(target["boxes"]))})
    finally:
        undo()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "data/derived/dsec_mod/manifest.json"))
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="label=path to a Faster R-CNN checkpoint with model_state (repeatable)")
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone-cache", default=str(PROJECT_ROOT / ".venv/torch_cache/hub"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(args.backbone_cache)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dataset = ModFrameDataset(args.manifest, args.split, 12.0, window_us=10000, tau_us=10000, require_rgb=False)
    positions = evenly_spaced(len(dataset), args.samples)
    rows, sources = [], []
    for item in args.checkpoint:
        label, path = item.split("=", 1)
        raw = Path(path).read_bytes()
        state = torch.load(path, map_location="cpu", weights_only=True)
        settings = state.get("settings", {})
        if settings.get("model") != FASTER or settings.get("variant") not in (None, {}):
            raise ValueError(f"{label}: only the default-anchor Faster R-CNN checkpoints are compared")
        model = build_detector(FASTER, pretrained_backbone=True, trainable_backbone_layers=3, score_thresh=.001)
        model.load_state_dict(state["model_state"], strict=True)
        summary = summarize(measure(model, dataset, positions, args.seed))
        rows.append({"label": label, "completed_epoch": state.get("completed_epoch"),
                     "learning_rate": settings.get("lr"), "split": args.split, **summary})
        sources.append({"label": label, "path": str(Path(path).resolve().relative_to(PROJECT_ROOT)),
                        "sha256": sha256(raw).hexdigest(), "completed_epoch": state.get("completed_epoch")})
        print(json.dumps(rows[-1]), flush=True)

    with (output / "loss_components.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source_status": "DSEC_MOD_REAL_DATA_CPU_DIAGNOSTIC",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Explain the rising summed training loss using native loss components of saved checkpoints",
        "split": args.split, "positions": positions, "samples": len(positions), "seed": args.seed,
        "sampling_seed_rule": "torch.manual_seed(seed + dataset_position) before each forward, identical across checkpoints",
        "mode": "model.train() under torch.no_grad(); batch size 1; no optimizer, no backward",
        "checkpoints": sources, "manifest_sha256": dataset.provenance["manifest_sha256"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
        "limits": ("End-of-epoch weights on a fixed subset, not the running mean over an epoch; "
                   "batch 1 instead of 2; ROI/RPN sampling is random but seeded identically."),
        "test_split_used": False, "training_performed": False,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
