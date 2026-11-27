"""Validation-only observations of native torchvision Faster R-CNN stages."""

from contextlib import contextmanager

import numpy as np
import torch
from torchvision.ops import boxes as box_ops

from .detection_metrics import _boxes, _threshold


def analyze_gt_stages(gt_boxes, stages, *, area_thresholds=(253, 918), iou_threshold=.5):
    """Measure independent GT coverage, never a one-to-one detection recall.

    Empty candidate sets have best IoU zero and best index -1. Ties keep the
    first candidate. Stage boxes must be clipped nondegenerate native xyxy.
    """
    reference = _boxes(gt_boxes)
    _threshold(iou_threshold, "iou_threshold", is_iou=True)
    limits = [_threshold(value, "area threshold") for value in area_thresholds]
    if len(limits) != 2 or not 0 < limits[0] < limits[1]:
        raise ValueError("area thresholds must be positive and strictly ordered")
    areas = np.prod(reference[:, 2:] - reference[:, :2], axis=1)
    bins = np.searchsorted(limits, areas, side="left")
    rows = [{"gt_index": i, "area_px2": float(area),
             "area_bin": ("small", "medium", "large")[bins[i]],
             "best_iou": {}, "best_index": {}} for i, area in enumerate(areas)]
    counts = {}
    for name, values in stages.items():
        candidates = _boxes(values)
        counts[name] = len(candidates)
        if len(candidates) and len(reference):
            ious = box_ops.box_iou(torch.from_numpy(reference), torch.from_numpy(candidates)).numpy()
            indices = ious.argmax(axis=1)
            best = ious[np.arange(len(reference)), indices]
        else:
            indices = np.full(len(reference), -1)
            best = np.zeros(len(reference))
        for row, index, overlap in zip(rows, indices, best, strict=True):
            row["best_iou"][name] = float(overlap)
            row["best_index"][name] = int(index)
    return {"stage_counts": counts, "per_gt": rows}


def classify_disappearance(best_iou, *, matched=False, iou_threshold=.5):
    """Name the last observed useful stage, without counterfactual causality.

    Search backwards because ROI regression can rescue an imprecise RPN box.
    Coverage of a GT by any box differs from deterministic one-to-one matching.
    """
    threshold = _threshold(iou_threshold, "iou_threshold", is_iou=True)
    names = ("rpn_final", "roi_regressed", "roi_score_native", "roi_valid",
             "roi_nms", "roi_cap", "roi_operational")
    if any(name not in best_iou for name in names):
        raise ValueError("All RPN/ROI stages are required for attribution")
    if any(not np.isfinite(best_iou[name]) or not 0 <= best_iou[name] <= 1 for name in names):
        raise ValueError("Stage IoUs must be finite in [0, 1]")
    if matched:
        return "detected"
    outcomes = ("roi_regression_alignment_lost", "roi_native_score_removed",
                "roi_min_size_removed", "roi_nms_removed", "detection_cap_removed",
                "operational_score_removed", "final_available_unmatched")
    for name, outcome in reversed(tuple(zip(names, outcomes, strict=True))):
        if best_iou[name] >= threshold:
            return outcome
    return "no_aligned_rpn_or_roi"


def _stage(trace, name, boxes, ids, scores=None):
    """Retain aligned lineage IDs; zero-area boxes cannot cover positive GT."""
    if not torch.isfinite(boxes).all() or (scores is not None and not torch.isfinite(scores).all()):
        raise ValueError("Nonfinite native candidates")
    keep = box_ops.remove_small_boxes(boxes, 1e-12)
    trace["stages"][name] = boxes[keep].detach().cpu().numpy()
    trace["lineage"][name] = ids[keep].detach().cpu().numpy()
    if scores is not None:
        trace["scores"][name] = scores[keep].detach().cpu().numpy()


def _trace_rpn(rpn, trace, proposals, objectness, image_shapes, per_level):
    if len(image_shapes) != 1:
        raise ValueError("RPN diagnostic requires batch size one")
    shape = image_shapes[0]
    trace["transformed_image_size"] = list(shape)
    boxes = box_ops.clip_boxes_to_image(proposals[0], shape)
    logits = objectness.detach().reshape(1, -1)
    scores = logits[0].sigmoid()
    ids = torch.arange(len(boxes), device=boxes.device)
    levels = torch.cat([torch.full((n,), i, dtype=torch.int64, device=boxes.device)
                        for i, n in enumerate(per_level)])
    anchors = box_ops.clip_boxes_to_image(trace.pop("_anchors"), shape)
    _stage(trace, "anchors_clipped", anchors, ids)
    _stage(trace, "rpn_decoded_clipped", boxes, ids, scores)
    selected = rpn._get_top_n_idx(logits, per_level)[0]
    boxes, ids, scores, levels = boxes[selected], ids[selected], scores[selected], levels[selected]
    _stage(trace, "rpn_topk", boxes, ids, scores)
    selected = box_ops.remove_small_boxes(boxes, rpn.min_size)
    boxes, ids, scores, levels = boxes[selected], ids[selected], scores[selected], levels[selected]
    _stage(trace, "rpn_valid", boxes, ids, scores)
    selected = torch.where(scores >= rpn.score_thresh)[0]
    boxes, ids, scores, levels = boxes[selected], ids[selected], scores[selected], levels[selected]
    _stage(trace, "rpn_objectness", boxes, ids, scores)
    selected = box_ops.batched_nms(boxes, scores, levels, rpn.nms_thresh)
    boxes, ids, scores = boxes[selected], ids[selected], scores[selected]
    _stage(trace, "rpn_nms", boxes, ids, scores)
    boxes, ids, scores = boxes[:rpn.post_nms_top_n()], ids[:rpn.post_nms_top_n()], scores[:rpn.post_nms_top_n()]
    _stage(trace, "rpn_final", boxes, ids, scores)
    for k in (100, 300):
        _stage(trace, f"rpn_final_top{k}", boxes[:k], ids[:k], scores[:k])
    return boxes, scores


def _trace_roi(roi, trace, class_logits, regression, proposals, image_shapes, operating_score):
    if len(proposals) != 1 or class_logits.shape[1] != 2:
        raise ValueError("Diagnostic requires one image and background/foreground classes")
    boxes = roi.box_coder.decode(regression, proposals).reshape(-1, 2, 4)[:, 1, :]
    boxes = box_ops.clip_boxes_to_image(boxes, image_shapes[0])
    scores = class_logits.softmax(-1)[:, 1]
    ids = torch.as_tensor(trace["lineage"]["rpn_final"], device=boxes.device)
    if len(ids) != len(boxes):
        raise ValueError("ROI candidate and RPN lineage sizes differ")
    _stage(trace, "roi_regressed", boxes, ids, scores)
    selected = torch.where(scores > roi.score_thresh)[0]
    boxes, ids, scores = boxes[selected], ids[selected], scores[selected]
    _stage(trace, "roi_score_native", boxes, ids, scores)
    selected = box_ops.remove_small_boxes(boxes, 1e-2)
    boxes, ids, scores = boxes[selected], ids[selected], scores[selected]
    _stage(trace, "roi_valid", boxes, ids, scores)
    eligible = torch.where(scores >= operating_score)[0]
    _stage(trace, "roi_operational_pre_nms", boxes[eligible], ids[eligible], scores[eligible])
    selected = box_ops.batched_nms(boxes, scores, torch.ones_like(ids), roi.nms_thresh)
    boxes, ids, scores = boxes[selected], ids[selected], scores[selected]
    _stage(trace, "roi_nms", boxes, ids, scores)
    boxes, ids, scores = boxes[:roi.detections_per_img], ids[:roi.detections_per_img], scores[:roi.detections_per_img]
    _stage(trace, "roi_cap", boxes, ids, scores)
    selected = torch.where(scores >= operating_score)[0]
    _stage(trace, "roi_operational", boxes[selected], ids[selected], scores[selected])
    return boxes, scores


@contextmanager
def capture_fasterrcnn_stages(model, *, operating_score=.5):
    """Observe native batch-one eval; restore instance hooks even on failure.

    Native outputs remain authoritative. Diagnostic reconstruction delegates
    decode, top-k, clipping and NMS to torchvision and checks exact equality.
    No weights/settings are changed and no gradient graph is constructed here.
    """
    if model.training:
        raise ValueError("Stage capture requires eval mode")
    if not 0 <= operating_score <= 1:
        raise ValueError("operating_score must be in [0, 1]")
    trace = {"stages": {}, "lineage": {}, "scores": {}}
    original_rpn, original_roi = model.rpn.filter_proposals, model.roi_heads.postprocess_detections
    sentinel = object()
    previous_rpn = model.rpn.__dict__.get("filter_proposals", sentinel)
    previous_roi = model.roi_heads.__dict__.get("postprocess_detections", sentinel)

    def anchors_hook(module, inputs, output):
        trace["_anchors"] = output[0].detach()

    def head_hook(module, inputs, output):
        trace["feature_shapes"] = [list(value.shape[-2:]) for value in inputs[0]]

    def rpn_wrapper(proposals, objectness, image_shapes, per_level):
        expected_boxes, expected_scores = _trace_rpn(model.rpn, trace, proposals, objectness, image_shapes, per_level)
        result = original_rpn(proposals, objectness, image_shapes, per_level)
        if not torch.equal(expected_boxes, result[0][0]) or not torch.equal(expected_scores, result[1][0]):
            raise ValueError("Diagnostic RPN stages differ from native proposals")
        trace["rpn_native_exact"] = True
        return result

    def roi_wrapper(logits, regression, proposals, image_shapes):
        expected_boxes, expected_scores = _trace_roi(model.roi_heads, trace, logits, regression, proposals,
                                                     image_shapes, operating_score)
        result = original_roi(logits, regression, proposals, image_shapes)
        if (not torch.equal(expected_boxes, result[0][0]) or not torch.equal(expected_scores, result[1][0])
                or not torch.all(result[2][0] == 1)):
            raise ValueError("Diagnostic ROI stages differ from native detections")
        trace["roi_native_exact"] = True
        return result

    handles = [model.rpn.anchor_generator.register_forward_hook(anchors_hook),
               model.rpn.head.register_forward_hook(head_hook)]
    model.rpn.filter_proposals = rpn_wrapper
    model.roi_heads.postprocess_detections = roi_wrapper
    try:
        yield trace
    finally:
        for handle in handles:
            handle.remove()
        for module, name, previous in ((model.rpn, "filter_proposals", previous_rpn),
                                        (model.roi_heads, "postprocess_detections", previous_roi)):
            if previous is sentinel:
                delattr(module, name)
            else:
                setattr(module, name, previous)
