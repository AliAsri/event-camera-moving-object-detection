"""Class-agnostic box counts and COCO AP50 with separate score thresholds."""

from collections.abc import Mapping
from contextlib import redirect_stdout
from io import StringIO
from numbers import Real

import numpy as np

from .representations import _image_shape


AREA_LABELS = ("small", "medium", "large")


def _boxes(boxes):
    array = np.asarray(boxes)
    if array.ndim == 1 and not array.size:
        array = array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4 or array.dtype.kind not in "iuf":
        raise ValueError("boxes must be a real numeric array with shape (N, 4)")
    array = array.astype(np.float64, copy=False)
    if (not np.all(np.isfinite(array)) or np.any(array < 0)
            or np.any(array[:, 2] <= array[:, 0]) or np.any(array[:, 3] <= array[:, 1])):
        raise ValueError("boxes must have finite nonnegative nondegenerate xyxy coordinates")
    return array


def _threshold(value, name, *, is_iou=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or (is_iou and not 0 < value <= 1)):
        raise ValueError(f"{name} must be finite" + (" and in (0, 1]" if is_iou else ""))
    return float(value)


def match_boxes(pred_boxes, gt_boxes, iou_threshold=.5):
    """Greedily match admissible pairs by descending continuous-coordinate IoU.

    Equal IoUs are ordered by prediction index, then GT index. Each index can
    be used once. The inclusive threshold defaults to IoU >= .50. Return TP,
    FP, FN and matched_ious in selection order. No prediction scores enter this
    deterministic operating-point matching; it is separate from native COCO AP.
    """
    prediction, reference = _boxes(pred_boxes), _boxes(gt_boxes)
    threshold = _threshold(iou_threshold, "iou_threshold", is_iou=True)
    matches = _match_pairs(prediction, reference, threshold)
    count = len(matches)
    return {"TP": count, "FP": len(prediction) - count, "FN": len(reference) - count,
            "matched_ious": [iou for _, _, iou in matches]}


def _match_pairs(prediction, reference, threshold):
    lower = np.maximum(prediction[:, None, :2], reference[None, :, :2])
    upper = np.minimum(prediction[:, None, 2:], reference[None, :, 2:])
    intersection = np.prod(np.maximum(upper - lower, 0), axis=2)
    prediction_area = np.prod(prediction[:, 2:] - prediction[:, :2], axis=1)
    reference_area = np.prod(reference[:, 2:] - reference[:, :2], axis=1)
    union = prediction_area[:, None] + reference_area[None, :] - intersection
    ious = intersection / union
    pred_indices, gt_indices = np.nonzero(ious >= threshold)
    order = np.lexsort((gt_indices, pred_indices, -ious[pred_indices, gt_indices]))
    used_predictions, used_ground_truth = set(), set()
    matches = []
    for index in order:
        pred_index, gt_index = int(pred_indices[index]), int(gt_indices[index])
        if pred_index in used_predictions or gt_index in used_ground_truth:
            continue
        used_predictions.add(pred_index)
        used_ground_truth.add(gt_index)
        matches.append((pred_index, gt_index, float(ious[pred_index, gt_index])))
    return matches


def _record(record, image_size, *, prediction):
    if not isinstance(record, Mapping) or "boxes" not in record:
        raise ValueError("each image record must provide boxes")
    boxes = _boxes(record["boxes"])
    height, width = image_size
    if np.any(boxes[:, [0, 2]] > width) or np.any(boxes[:, [1, 3]] > height):
        raise ValueError("boxes must stay inside image_size (half-open xmax/ymax allowed)")
    if "labels" in record:
        labels = np.asarray(record["labels"])
        if labels.shape != (len(boxes),) or (len(labels) and labels.dtype.kind not in "iu") or np.any(labels != 1):
            raise ValueError("labels must be integer foreground label 1 for every box")
    result = {"boxes": boxes}
    if prediction:
        if "scores" not in record:
            raise ValueError("prediction records must provide scores")
        scores = np.asarray(record["scores"])
        if (scores.shape != (len(boxes),) or scores.dtype.kind not in "iuf"
                or not np.all(np.isfinite(scores))):
            raise ValueError("scores must be finite real values aligned with boxes")
        result["scores"] = scores.astype(np.float64, copy=False)
    return result


def _xywh(box):
    x1, y1, x2, y2 = map(float, box)
    return [x1, y1, x2 - x1, y2 - y1]


def _coco_ap50(predictions, targets, image_size, ap_score_threshold, area_thresholds):
    """Delegate AP entirely to pycocotools; preserve images without objects."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    height, width = image_size
    images = [{"id": index + 1, "height": height, "width": width} for index in range(len(targets))]
    annotations, detections = [], []
    for image_id, (prediction, target) in enumerate(zip(predictions, targets), start=1):
        for box in target["boxes"]:
            bbox = _xywh(box)
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })
        for box, score in zip(prediction["boxes"], prediction["scores"]):
            if score >= ap_score_threshold:
                detections.append({"image_id": image_id, "category_id": 1,
                                   "bbox": _xywh(box), "score": float(score)})
    categories = [{"id": 1, "name": "moving_object"}]
    with redirect_stdout(StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {"info": {}, "images": images, "categories": categories,
                                "annotations": annotations}
        ground_truth.createIndex()
        if detections:
            predicted = ground_truth.loadRes(detections)
        else:
            # COCO.loadRes([]) indexes element zero; build a genuine empty result.
            predicted = COCO()
            predicted.dataset = {"info": {}, "images": images, "categories": categories,
                                 "annotations": []}
            predicted.createIndex()
        evaluator = COCOeval(ground_truth, predicted, "bbox")
        evaluator.params.iouThrs = np.array([.5])
        evaluator.params.recThrs = np.linspace(0, 1, 101)
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.params.catIds = [1]
        if area_thresholds is not None:
            small, medium = area_thresholds
            maximum = height * width
            # COCO includes both endpoints. Move each exclusive lower bound by one float64 step.
            evaluator.params.areaRng = [[0, maximum], [0, small], [np.nextafter(small, np.inf), medium],
                                        [np.nextafter(medium, np.inf), maximum]]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    by_area = {name: float(score) if score >= 0 else None
               for name, score in zip(AREA_LABELS, evaluator.stats[3:6])}
    return float(evaluator.stats[1]), by_area


def evaluate_detection(predictions, targets, *, score_threshold=0.0, iou_threshold=.5,
                       image_size=(480, 640), ap_score_threshold=.001, area_thresholds=None,
                       compute_ap=True):
    """Evaluate corresponding per-image predictions and targets in xyxy pixels.

    Operating-point precision/recall/F1 use score >= score_threshold, then the
    IoU-greedy one-to-one match_boxes protocol, identical for all methods.
    COCO AP50 independently uses score >= ap_score_threshold, IoU=.50, 101
    recall samples and at most 100 detections per image. COCO's own score-ranked
    matching is retained for AP; AP does not reuse the operating-point matches.

    Negative images remain in both evaluations. With no GT, recall, F1 and AP50
    are undefined (None). With GT but no predictions, precision/recall/F1/AP50
    are zero. An empty prediction denominator without GT gives precision=None.
    mean_iou is None without matched pairs. No inputs are modified.

    Optional area_thresholds=(small_max, medium_max) returns COCO AP50 by
    area and recall by GT area using the same global one-to-one matches.
    Set compute_ap=False during operating threshold sweeps to skip COCOeval.
    """
    image_size = _image_shape(image_size)
    operating_threshold = _threshold(score_threshold, "score_threshold")
    ap_threshold = _threshold(ap_score_threshold, "ap_score_threshold")
    iou_threshold = _threshold(iou_threshold, "iou_threshold", is_iou=True)
    if area_thresholds is not None:
        small, medium = (_threshold(value, "area threshold") for value in area_thresholds)
        if not 0 < small < medium < image_size[0] * image_size[1]:
            raise ValueError("area thresholds must be strictly ordered inside the native image area")
        area_thresholds = (small, medium)
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must contain the same number of images")
    predicted = [_record(item, image_size, prediction=True) for item in predictions]
    reference = [_record(item, image_size, prediction=False) for item in targets]
    gt_count = pred_count = 0
    matched_ious = []
    gt_by_area = np.zeros(3, dtype=np.int64)
    tp_by_area = np.zeros(3, dtype=np.int64)
    for prediction, target in zip(predicted, reference):
        selected = prediction["boxes"][prediction["scores"] >= operating_threshold]
        boxes = target["boxes"]
        matches = _match_pairs(selected, boxes, iou_threshold)
        gt_count += len(boxes)
        pred_count += len(selected)
        matched_ious.extend(iou for _, _, iou in matches)
        if area_thresholds is not None:
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            bins = np.searchsorted(area_thresholds, areas, side="left")
            gt_by_area += np.bincount(bins, minlength=3)
            tp_by_area += np.bincount(bins[[index for _, index, _ in matches]], minlength=3)
    tp = len(matched_ious)
    precision = tp / pred_count if pred_count else (0.0 if gt_count else None)
    recall = tp / gt_count if gt_count else None
    f1 = 2 * tp / (pred_count + gt_count) if gt_count else None
    ap50, area_ap = (None, {})
    if compute_ap and gt_count:
        ap50, area_ap = _coco_ap50(predicted, reference, image_size, ap_threshold, area_thresholds)
    result = {
        "TP": tp, "FP": pred_count - tp, "FN": gt_count - tp,
        "precision": precision, "recall": recall, "F1": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else None,
        "AP50": ap50,
    }
    if area_thresholds is not None:
        result["by_area"] = {
            name: {"gt_count": int(count), "TP": int(matched),
                   "recall": float(matched / count) if count else None, "AP50": area_ap.get(name)}
            for name, count, matched in zip(AREA_LABELS, gt_by_area, tp_by_area)
        }
    return result
