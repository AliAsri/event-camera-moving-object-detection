"""SYNTHETIC_TEST_ONLY: valid intersections, coverage and additive errors."""

import numpy as np
import pytest

from pfe_events.stereo_metrics import depth_metrics, disparity_metrics


def test_disparity_errors_and_coverage_are_separate():
    gt = np.array([[10, 0, np.nan], [10, 10, 10]])
    pred = np.array([[11, 10, 15], [12, np.inf, 0]])
    mask = np.ones_like(gt, dtype=bool)
    result = disparity_metrics(pred, gt, mask, mask)
    assert result["pixel_count"] == 6
    assert result["gt_valid_count"] == result["pred_valid_count"] == 4
    assert result["intersection_count"] == 2
    assert result["gt_without_valid_pred_count"] == 2
    assert result["sum_abs_error"] == 3.0
    assert result["sum_squared_error"] == 5.0
    assert result["mae_px"] == 1.5
    assert result["rmse_px"] == pytest.approx(np.sqrt(2.5))
    assert result["bad1_count"] == 1
    assert result["bad2_count"] == result["bad3_count"] == 0
    assert result["1pe_pct"] == 50.0
    assert result["gt_valid_pct"] == pytest.approx(100 * 4 / 6)
    assert result["pred_valid_pct"] == pytest.approx(100 * 4 / 6)
    assert result["intersection_pct"] == pytest.approx(100 * 2 / 6)
    assert result["pred_valid_on_gt_pct"] == 50.0


def test_pixel_error_thresholds_are_strictly_greater():
    gt = np.full((1, 4), 10.0)
    pred = np.array([[11, 12, 13, 14]], dtype=float)
    mask = np.ones_like(gt, dtype=bool)
    result = disparity_metrics(pred, gt, mask, mask)
    assert [result[f"bad{n}_count"] for n in (1, 2, 3)] == [3, 2, 1]
    assert [result[f"{n}pe_pct"] for n in (1, 2, 3)] == [75.0, 50.0, 25.0]


def test_explicit_masks_are_respected():
    pred = np.array([[11.0, 1000.0]])
    gt = np.full_like(pred, 10.0)
    result = disparity_metrics(pred, gt, np.array([[True, False]]),
                               np.array([[True, True]]))
    assert result["mae_px"] == 1.0
    assert result["pred_valid_on_gt_pct"] == 50.0


def test_no_intersection_reports_none_errors_and_zero_coverage():
    gt = np.full((2, 2), 10.0)
    pred = np.full_like(gt, np.nan)
    mask = np.ones_like(gt, dtype=bool)
    result = disparity_metrics(pred, gt, mask, mask)
    for key in ["mae_px", "rmse_px", "1pe_pct", "2pe_pct", "3pe_pct"]:
        assert result[key] is None
    assert result["intersection_count"] == 0
    assert result["sum_abs_error"] == result["sum_squared_error"] == 0.0
    assert result["pred_valid_on_gt_pct"] == 0.0
    assert result["gt_without_valid_pred_count"] == 4


def test_no_gt_does_not_invent_recall_or_error():
    pred = np.full((2, 2), 10.0)
    gt = np.zeros_like(pred)
    mask = np.ones_like(gt, dtype=bool)
    result = disparity_metrics(pred, gt, mask, mask)
    assert result["pred_valid_on_gt_pct"] is None
    assert result["mae_px"] is None
    assert result["gt_valid_pct"] == 0.0
    assert result["pred_valid_pct"] == 100.0


def test_empty_image_has_none_percentages():
    image = np.empty((0, 0))
    mask = np.empty((0, 0), dtype=bool)
    result = disparity_metrics(image, image, mask, mask)
    assert result["pixel_count"] == result["intersection_count"] == 0
    for key in ["gt_valid_pct", "pred_valid_pct", "intersection_pct", "pred_valid_on_gt_pct"]:
        assert result[key] is None


def test_additive_statistics_allow_pixel_weighted_aggregation():
    gt = np.full((1, 4), 10.0)
    pred = np.array([[11, 13, 13, 13]], dtype=float)
    mask = np.ones_like(gt, dtype=bool)
    whole = disparity_metrics(pred, gt, mask, mask)
    pieces = [disparity_metrics(pred[:, section], gt[:, section],
                               mask[:, section], mask[:, section])
              for section in [slice(0, 1), slice(1, 4)]]
    for key in ["sum_abs_error", "sum_squared_error", "intersection_count", "bad1_count"]:
        assert whole[key] == sum(piece[key] for piece in pieces)
    assert whole["mae_px"] == 2.5


def test_depth_metrics_use_metres_and_same_coverage_rules():
    pred = np.array([[3.0, 2.0, np.nan]])
    gt = np.array([[2.0, 4.0, 8.0]])
    mask = np.ones_like(gt, dtype=bool)
    result = depth_metrics(pred, gt, mask, mask)
    assert result["mae_m"] == 1.5
    assert result["rmse_m"] == pytest.approx(np.sqrt(2.5))
    assert result["sum_abs_error"] == 3.0
    assert result["sum_squared_error"] == 5.0
    assert result["intersection_count"] == 2
    assert result["pred_valid_on_gt_pct"] == pytest.approx(200 / 3)


@pytest.mark.parametrize("defect", ["shape", "mask_shape", "mask_dtype", "dimensions"])
def test_invalid_metric_inputs_are_rejected(defect):
    pred, gt = np.ones((2, 2)), np.ones((2, 2))
    pred_mask, gt_mask = np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool)
    if defect == "shape":
        pred = np.ones((2, 3))
    elif defect == "mask_shape":
        pred_mask = np.ones((2, 3), dtype=bool)
    elif defect == "mask_dtype":
        gt_mask = gt_mask.astype(int)
    elif defect == "dimensions":
        pred, gt = pred.ravel(), gt.ravel()
        pred_mask, gt_mask = pred_mask.ravel(), gt_mask.ravel()
    with pytest.raises(ValueError):
        disparity_metrics(pred, gt, pred_mask, gt_mask)
