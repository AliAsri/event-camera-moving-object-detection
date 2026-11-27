"""SYNTHETIC_TEST_ONLY: one-class matching and native COCO AP50."""

import numpy as np
import pytest

from pfe_events.detection_metrics import evaluate_detection, match_boxes


def prediction(boxes=(), scores=()):
    return {
        "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        "scores": np.asarray(scores, dtype=np.float32),
    }


def target(boxes=()):
    return {"boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4)}


def test_perfect_detection_has_unit_ap_and_suppresses_coco_stdout(capsys):
    metrics = evaluate_detection([prediction([[1, 2, 11, 12]], [.9])], [target([[1, 2, 11, 12]])])
    assert metrics == {
        "TP": 1, "FP": 0, "FN": 0, "precision": 1, "recall": 1,
        "F1": 1, "mean_iou": 1, "AP50": pytest.approx(1),
    }
    assert capsys.readouterr().out == ""


def test_duplicate_prediction_matches_ground_truth_only_once():
    box = [0, 0, 10, 10]
    metrics = evaluate_detection([prediction([box, box], [.9, .8])], [target([box])])
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (1, 1, 0)
    assert metrics["precision"] == .5
    assert metrics["recall"] == 1
    assert metrics["F1"] == pytest.approx(2 / 3)


def test_iou_exactly_half_is_an_inclusive_match():
    matched = match_boxes([[0, 0, 2, 1]], [[0, 0, 1, 1]])
    assert (matched["TP"], matched["FP"], matched["FN"]) == (1, 0, 0)
    assert matched["matched_ious"] == [.5]


def test_ties_use_prediction_then_ground_truth_index_deterministically():
    # All three admissible edges have IoU=.5. The specified greedy tie order
    # first selects pred0/gt0, leaving pred1 unmatched (not maximum cardinality).
    matched = match_boxes([[1, 0, 3, 1], [0, 0, 2, 1]], [[1, 0, 2, 1], [2, 0, 3, 1]])
    assert (matched["TP"], matched["FP"], matched["FN"]) == (1, 1, 1)
    assert matched["matched_ious"] == [.5]


def test_no_predictions_with_ground_truth_has_zero_recall_f1_ap():
    metrics = evaluate_detection([prediction()], [target([[1, 1, 2, 2]])])
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (0, 0, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["F1"] == metrics["AP50"] == 0
    assert metrics["mean_iou"] is None


def test_no_ground_truth_does_not_report_fabricated_recall_or_ap():
    metrics = evaluate_detection([prediction([[1, 1, 2, 2]], [.9])], [target()])
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (0, 1, 0)
    assert metrics["precision"] == 0
    assert metrics["recall"] is metrics["F1"] is metrics["AP50"] is None


@pytest.mark.parametrize("predictions,targets", [([], []), ([prediction()], [target()])])
def test_empty_data_keeps_undefined_rates_as_none(predictions, targets):
    metrics = evaluate_detection(predictions, targets)
    assert metrics["TP"] == metrics["FP"] == metrics["FN"] == 0
    assert all(metrics[key] is None for key in ("precision", "recall", "F1", "AP50", "mean_iou"))


def test_background_image_false_positives_affect_operating_metrics_and_ap():
    metrics = evaluate_detection(
        [prediction([[1, 1, 11, 11]], [.8]), prediction([[20, 20, 30, 30]], [.9])],
        [target([[1, 1, 11, 11]]), target()],
    )
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (1, 1, 0)
    assert metrics["AP50"] == pytest.approx(.5)


def test_operating_score_threshold_does_not_filter_ap_predictions():
    predictions = [prediction([[1, 1, 11, 11], [20, 20, 30, 30]], [.4, .9])]
    targets = [target([[1, 1, 11, 11]])]
    low = evaluate_detection(predictions, targets, score_threshold=.2)
    high = evaluate_detection(predictions, targets, score_threshold=.5)
    assert low["TP"] == 1 and high["TP"] == 0
    assert low["AP50"] == high["AP50"] == pytest.approx(.5)


def test_ap50_stays_at_half_when_operating_iou_threshold_changes():
    metrics = evaluate_detection([prediction([[0, 0, 2, 1]], [.9])], [target([[0, 0, 1, 1]])], iou_threshold=.75)
    assert metrics["TP"] == 0
    assert metrics["AP50"] == pytest.approx(1)


def test_ap_uses_native_maximum_of_100_detections_per_image():
    boxes = [[20, 20, 30, 30]] * 100 + [[1, 1, 11, 11]]
    metrics = evaluate_detection([prediction(boxes, [.9] * 100 + [.1])], [target([[1, 1, 11, 11]])])
    assert metrics["TP"] == 1
    assert metrics["FP"] == 100
    assert metrics["AP50"] == 0


def test_area_ap_and_recall_use_exclusive_lower_bounds_and_global_matching():
    boxes = [[0, 0, 23, 11], [40, 0, 74, 27], [100, 0, 134, 28]]  # 253, 918, 952 px²
    predictions = [prediction([boxes[0], boxes[1]], [.9, .4])]
    targets = [target(boxes)]
    report = evaluate_detection(predictions, targets, score_threshold=.5, area_thresholds=(253, 918))
    assert report["AP50"] == evaluate_detection(predictions, targets)["AP50"]
    assert report["by_area"] == {
        "small": {"gt_count": 1, "TP": 1, "recall": 1, "AP50": pytest.approx(1)},
        "medium": {"gt_count": 1, "TP": 0, "recall": 0, "AP50": pytest.approx(1)},
        "large": {"gt_count": 1, "TP": 0, "recall": 0, "AP50": 0},
    }


def test_operating_metrics_accept_empty_json_labels_and_skip_ap():
    report = evaluate_detection([{"boxes": [], "scores": [], "labels": []}],
                                [target([[0, 0, 1, 1]])], compute_ap=False, area_thresholds=(253, 918))
    assert report["AP50"] is None and report["FN"] == 1
    assert report["by_area"]["small"]["recall"] == 0
    assert report["by_area"]["medium"]["recall"] is None


def test_native_boundary_box_uses_continuous_half_open_coordinates():
    metrics = evaluate_detection([prediction([[639, 479, 640, 480]], [.9])], [target([[639, 479, 640, 480]])])
    assert metrics["TP"] == 1
    assert metrics["AP50"] == pytest.approx(1)


@pytest.mark.parametrize("boxes", [
    [[0, 0, 0, 1]], [[2, 0, 1, 1]], [[-1, 0, 1, 1]],
    [[0, 0, np.nan, 1]], [[0, 0, np.inf, 1]], [[0, 0, 1]],
])
def test_matching_rejects_invalid_boxes(boxes):
    with pytest.raises(ValueError):
        match_boxes(boxes, [])


@pytest.mark.parametrize("boxes", [[[0, 0, 641, 480]], [[0, 0, 640, 481]]])
def test_evaluation_rejects_boxes_outside_image(boxes):
    with pytest.raises(ValueError):
        evaluate_detection([prediction(boxes, [.9])], [target()])


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_rejected(score):
    with pytest.raises(ValueError):
        evaluate_detection([prediction([[0, 0, 1, 1]], [score])], [target()])


def test_mismatched_images_or_scores_rejected():
    with pytest.raises(ValueError):
        evaluate_detection([prediction()], [])
    with pytest.raises(ValueError):
        evaluate_detection([prediction([[0, 0, 1, 1]], [])], [target()])


@pytest.mark.parametrize("labels", [[0], [2], [1, 1], [1.0]])
def test_only_integer_foreground_label_one_is_allowed(labels):
    item = prediction([[0, 0, 1, 1]], [.9])
    item["labels"] = np.asarray(labels)
    with pytest.raises(ValueError):
        evaluate_detection([item], [target()])


@pytest.mark.parametrize("value", [0, -1, 1.1, np.nan, True])
def test_invalid_iou_threshold_rejected(value):
    with pytest.raises(ValueError):
        match_boxes([], [], iou_threshold=value)
