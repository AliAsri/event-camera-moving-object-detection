"""Diagnose the selected Faster R-CNN on validation, without training or tuning."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

from colab_setup import sha256_file
from predict_mod_detector import ROOT, load_selected_model, verify_manifest_inputs
from train_detection import _drop_zero_area_predictions, atomic_json
from pfe_events.detection_metrics import _match_pairs, evaluate_detection
from pfe_events.mod_data import ModFrameDataset
from pfe_events.rpn_diagnostics import analyze_gt_stages, capture_fasterrcnn_stages, classify_disappearance


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(gt_rows, image_rows, stages):
    coverage, outcomes, geometry = [], [], []
    for area_bin in ("all", "small", "medium", "large"):
        group = [row for row in gt_rows if area_bin == "all" or row["area_bin"] == area_bin]
        n = len(group)
        for name in stages:
            for threshold in (.3, .5, .7):
                count = sum(row[f"{name}_best_iou"] >= threshold for row in group)
                coverage.append({"area_bin": area_bin, "stage": name, "iou_threshold": threshold,
                                 "gt_count": n, "covered_gt": count, "coverage": count / n if n else None})
        counts = Counter(row["observed_outcome"] for row in group)
        outcomes.extend({"area_bin": area_bin, "observed_outcome": name, "gt_count": n,
                         "count": count, "fraction": count / n if n else None}
                        for name, count in sorted(counts.items()))
        geometry.append({"area_bin": area_bin, "gt_count": n,
            "rpn_and_roi_covered": sum(row["rpn_covered"] and row["roi_covered"] for row in group),
            "rpn_covered_roi_uncovered": sum(row["rpn_covered"] and not row["roi_covered"] for row in group),
            "rpn_uncovered_roi_rescued": sum(not row["rpn_covered"] and row["roi_covered"] for row in group),
            "rpn_and_roi_uncovered": sum(not row["rpn_covered"] and not row["roi_covered"] for row in group),
            "aligned_roi_but_no_operating_score": sum(row["roi_covered"] and
                row["max_foreground_score_aligned_roi"] < .5 for row in group),
            "operating_score_eligible_but_no_final_box": sum(
                row["roi_operational_pre_nms_best_iou"] >= .5 and
                row["roi_operational_best_iou"] < .5 for row in group),
            "detected_one_to_one": sum(row["matched"] for row in group)})
    candidates = [{"stage": name, "images": len(image_rows),
                   "candidates_total": sum(row[name] for row in image_rows),
                   "candidates_mean": float(np.mean([row[name] for row in image_rows])),
                   "candidates_min": min(row[name] for row in image_rows),
                   "candidates_max": max(row[name] for row in image_rows)} for name in stages]
    return coverage, outcomes, geometry, candidates


def gt_records(target, trace, identity, matched):
    analysis = analyze_gt_stages(target["boxes"].numpy(), trace["stages"])
    regressed = trace["stages"]["roi_regressed"]
    ious = box_iou(target["boxes"].double(), torch.from_numpy(regressed).double()).numpy()
    scores = trace["scores"]["roi_regressed"]
    rows = []
    for item in analysis["per_gt"]:
        index = item["gt_index"]
        row = {**identity, **{key: item[key] for key in ("gt_index", "area_px2", "area_bin")},
               **dict(zip(("x1", "y1", "x2", "y2"), target["boxes"][index].tolist(), strict=True)),
               "matched": index in matched,
               "observed_outcome": classify_disappearance(item["best_iou"], matched=index in matched),
               "rpn_covered": item["best_iou"]["rpn_final"] >= .5,
               "roi_covered": item["best_iou"]["roi_regressed"] >= .5,
               "roi_aligned_candidate_count": int((ious[index] >= .5).sum()),
               "max_foreground_score_aligned_roi": float(scores[ious[index] >= .5].max())
                   if np.any(ious[index] >= .5) else None}
        for name in trace["stages"]:
            candidate = item["best_index"][name]
            row[f"{name}_best_iou"] = item["best_iou"][name]
            row[f"{name}_best_anchor_id"] = int(trace["lineage"][name][candidate]) if candidate >= 0 else -1
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/metrics/phase4_rpn_diagnostic")
    parser.add_argument("--limit", type=int, help="Smoke test only; a full diagnostic always uses all 937 images")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 937:
        raise ValueError("limit must be in [1, 937]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Choose an empty output directory to preserve diagnostic provenance")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_diagnostic(args)
    except BaseException as error:
        progress_path = args.output_dir / "progress.json"
        progress = json.loads(progress_path.read_bytes()) if progress_path.is_file() else {"images": 0}
        atomic_json(progress_path, {**progress,
            "status": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
            "total_images": args.limit or 937, "error_type": type(error).__name__, "error": str(error),
            "optimizer_updates": 0, "test_evaluation": "NOT_RUN"})
        raise


def run_diagnostic(args):
    config_path = ROOT / "configs/phase4_final_evaluation.json"
    config_sha = sha256_file(config_path)
    config = json.loads(config_path.read_bytes())
    descriptor = next(row for row in config["detectors"] if row["model"].startswith("fasterrcnn"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model, provenance = load_selected_model(ROOT, args.archive, descriptor)
    repr_config = config["event_representation"]
    if {key: provenance["settings"][key] for key in repr_config} != repr_config:
        raise ValueError("Selected event representation differs from the frozen protocol")
    dataset = ModFrameDataset(ROOT / config["manifest"], "validation", require_rgb=False, **repr_config)
    if (len(dataset) != 937 or {row["sequence"] for row in dataset.rows} != {"zurich_city_00_a"}
            or dataset.provenance["manifest_sha256"] != config["source_manifest_sha256"]):
        raise ValueError("Expected the fixed original validation split")
    inventory_path = ROOT / "deliverables/ssdlite_colab/data_files_manifest.json"
    verified = verify_manifest_inputs(dataset.rows, config["data_root"], json.loads(inventory_path.read_bytes()))
    reference_path = ROOT / "data/derived/phase4_validation/fasterrcnn_predictions.json"
    reference = json.loads(reference_path.read_bytes())
    if (reference["checkpoint"]["sha256"] != descriptor["checkpoint_sha256"]
            or len(reference["predictions"]) != len(dataset)):
        raise ValueError("Cached reference predictions differ from the selected checkpoint/split")
    n = args.limit or len(dataset)
    start = perf_counter()
    gt_rows, image_rows, predictions, targets = [], [], [], []
    architecture = None
    for i in range(n):
        image, target = dataset[i]
        identity = {key: dataset.rows[i][key] for key in ("sequence", "annotation_index", "t_end_us")}
        cached_target = reference["samples"][i]
        if (any(cached_target[key] != value for key, value in identity.items())
                or not np.array_equal(target["boxes"].numpy(), np.asarray(cached_target["boxes"]).reshape(-1, 4))):
            raise ValueError(f"Reference identity or GT differs at image {i}")
        with torch.inference_mode(), capture_fasterrcnn_stages(model, operating_score=descriptor["score_threshold"]) as trace:
            prediction = model([image])[0]
        if trace["transformed_image_size"] != list(image.shape[-2:]) or list(image.shape[-2:]) != [480, 640]:
            raise ValueError("Native and transformed coordinates must both be 480x640")
        [cleaned], removed = _drop_zero_area_predictions([prediction])
        for key in ("boxes", "scores", "labels"):
            values = np.asarray(reference["predictions"][i][key])
            if key == "boxes":
                values = values.reshape(-1, 4)
            if not np.array_equal(cleaned[key].numpy(), values):
                raise ValueError(f"Instrumented inference differs from cached native {key} at image {i}")
        selected = cleaned["boxes"][cleaned["scores"] >= descriptor["score_threshold"]].numpy()
        matches = _match_pairs(selected.astype(np.float64), target["boxes"].numpy().astype(np.float64), .5)
        gt_rows.extend(gt_records(target, trace, identity, {item[1] for item in matches}))
        image_rows.append({**identity, "gt_count": len(target["boxes"]), "native_exact": True,
                           "cached_native_exact": True, "degenerate_native_removed": removed,
                           **{name: len(boxes) for name, boxes in trace["stages"].items()}})
        predictions.append({key: value.numpy() for key, value in cleaned.items()})
        targets.append({key: value.numpy() for key, value in target.items()})
        if architecture is None:
            shapes = trace["feature_shapes"]
            architecture = {"feature_shapes": shapes,
                "anchor_grid_strides_yx": [[480 // shape[0], 640 // shape[1]] for shape in shapes],
                "anchor_sizes": model.rpn.anchor_generator.sizes,
                "anchor_aspect_ratios": model.rpn.anchor_generator.aspect_ratios,
                "rpn_pre_nms_top_n_per_level": model.rpn.pre_nms_top_n(),
                "rpn_post_nms_top_n": model.rpn.post_nms_top_n(),
                "rpn_nms_threshold": model.rpn.nms_thresh, "rpn_score_threshold": model.rpn.score_thresh,
                "rpn_min_size": model.rpn.min_size,
                "rpn_allow_low_quality_matches": model.rpn.proposal_matcher.allow_low_quality_matches,
                "roi_native_score_threshold": model.roi_heads.score_thresh,
                "roi_nms_threshold": model.roi_heads.nms_thresh,
                "roi_detections_per_image": model.roi_heads.detections_per_img,
                "operational_score_threshold": descriptor["score_threshold"]}
        if (i + 1) % 25 == 0 or i + 1 == n:
            atomic_json(args.output_dir / "progress.json", {"status": "RUNNING", "images": i + 1,
                        "total_images": n, "optimizer_updates": 0, "test_evaluation": "NOT_RUN"})
            print(f"Diagnostic validation {i + 1}/{n}", flush=True)
    stages = list(trace["stages"])
    coverage, outcomes, geometry, candidates = summarize(gt_rows, image_rows, stages)
    metrics = evaluate_detection(predictions, targets, score_threshold=descriptor["score_threshold"],
                                 area_thresholds=tuple(config["evaluation"]["area_thresholds"]), compute_ap=False)
    if sum(row["matched"] for row in gt_rows) != metrics["TP"]:
        raise ValueError("Per-GT one-to-one matches differ from canonical operating metrics")
    for area_bin, values in metrics["by_area"].items():
        if sum(row["matched"] for row in gt_rows if row["area_bin"] == area_bin) != values["TP"]:
            raise ValueError("Per-area matched GT differ from canonical operating metrics")
    if args.limit is None and (len(gt_rows) != 3276 or metrics["TP"] != 626 or metrics["FP"] != 448):
        raise ValueError("Full validation totals differ from the frozen native replay")
    if sha256_file(config_path) != config_sha:
        raise ValueError("Frozen evaluation configuration changed during diagnosis")
    tables = {"ground_truth": gt_rows, "images": image_rows, "coverage": coverage,
              "observed_outcomes": outcomes, "geometry_and_score": geometry, "candidate_counts": candidates}
    for name, rows in tables.items():
        write_csv(args.output_dir / f"{name}.csv", rows)
    result = {"source_status": "REAL_VALIDATION_RPN_DIAGNOSTIC" if args.limit is None else "REAL_VALIDATION_SMOKE_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(), "split": "validation", "sequence": "zurich_city_00_a",
        "images": n, "gt_count": len(gt_rows), "operating_metrics": metrics, "architecture": architecture,
        "selected_model": provenance, "verified_inputs": verified, "frozen_config_sha256": config_sha,
        "reference_predictions_sha256": sha256_file(reference_path),
        "script_sha256": sha256_file(__file__),
        "diagnostic_module_sha256": sha256_file(ROOT / "src/pfe_events/rpn_diagnostics.py"),
        "tables": {f"{name}.csv": sha256_file(args.output_dir / f"{name}.csv") for name in tables},
        "all_native_rpn_and_roi_exact": True, "all_cached_native_outputs_exact": True,
        "device": "cpu", "torch_threads": torch.get_num_threads(), "batch_size": 1,
        "wall_seconds_including_data_and_diagnostics": perf_counter() - start,
        "backward_calls": 0, "optimizer_updates": 0, "test_evaluation": "NOT_RUN",
        "definitions": {
            "coverage": "Independent per-GT maximum IoU, not one-to-one recall or AP",
            "small": "GT area <= 253 px^2", "medium": "253 < GT area <= 918 px^2", "large": "GT area > 918 px^2",
            "coordinates": "Clipped nondegenerate native 640x480 xyxy; transformed size identical",
            "anchors_clipped": "Descriptive clipped-anchor geometry, not the raw anchors used by the training matcher",
            "lineage": "Best candidate anchor ID in each stage; IDs remain native RPN anchor indices",
            "roi_regressed": "Foreground-class boxes after ROI regression, before any score filtering",
            "roi_operational_pre_nms": "Additional score>=0.5 view before native NMS; not a modified forward pass",
            "outcomes": "Last observed useful native stage; descriptive, not counterfactual causal attribution",
            "negative_images": "Included in inference, candidate counts and operating FP totals",
            "limitations": ["One validation sequence", "Post-hoc diagnosis after the frozen official test",
                            "ROI regression can rescue RPN IoU<0.5", "No training or latency comparison"]}}
    atomic_json(args.output_dir / "summary.json", result)
    atomic_json(args.output_dir / "progress.json", {"status": "COMPLETED", "images": n, "total_images": n,
                                                   "optimizer_updates": 0, "test_evaluation": "NOT_RUN"})
    print(json.dumps({"output": str(args.output_dir), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
