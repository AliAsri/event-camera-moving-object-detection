"""Intersection-only stereo errors with explicit GT and prediction coverage."""

import numpy as np


def _inputs(pred, gt, pred_valid, gt_valid):
    """Combine explicit masks with finite positive numeric validity."""
    prediction, reference = np.asarray(pred), np.asarray(gt)
    prediction_mask, reference_mask = np.asarray(pred_valid), np.asarray(gt_valid)
    if (prediction.ndim != 2 or reference.shape != prediction.shape
            or prediction.dtype.kind not in "iuf" or reference.dtype.kind not in "iuf"):
        raise ValueError("pred and gt must be real two-dimensional arrays of the same shape")
    if (prediction_mask.shape != prediction.shape or reference_mask.shape != reference.shape
            or prediction_mask.dtype != np.bool_ or reference_mask.dtype != np.bool_):
        raise ValueError("validity masks must be boolean and match the image shape")
    prediction = prediction.astype(np.float64, copy=False)
    reference = reference.astype(np.float64, copy=False)
    prediction_mask = prediction_mask & np.isfinite(prediction) & (prediction > 0)
    reference_mask = reference_mask & np.isfinite(reference) & (reference > 0)
    return prediction, reference, prediction_mask, reference_mask


def _percentage(numerator, denominator):
    """Use None for an undefined denominator, never an invented zero error."""
    return float(100 * numerator / denominator) if denominator else None


def _error_summary(pred, gt, pred_valid, gt_valid):
    prediction, reference, prediction_mask, reference_mask = _inputs(pred, gt, pred_valid, gt_valid)
    intersection = prediction_mask & reference_mask
    pixels = int(prediction.size)
    prediction_count = int(np.count_nonzero(prediction_mask))
    reference_count = int(np.count_nonzero(reference_mask))
    count = int(np.count_nonzero(intersection))
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.abs(prediction[intersection] - reference[intersection])
        total_absolute = float(np.sum(errors, dtype=np.float64))
        total_squared = float(np.sum(errors * errors, dtype=np.float64))
    if not np.isfinite(total_absolute) or not np.isfinite(total_squared):
        raise ValueError("Error sums overflow float64")
    result = {
        "pixel_count": pixels, "gt_valid_count": reference_count,
        "pred_valid_count": prediction_count, "intersection_count": count,
        "gt_without_valid_pred_count": reference_count - count,
        "sum_abs_error": total_absolute, "sum_squared_error": total_squared,
        "gt_valid_pct": _percentage(reference_count, pixels),
        "pred_valid_pct": _percentage(prediction_count, pixels),
        "intersection_pct": _percentage(count, pixels),
        "pred_valid_on_gt_pct": _percentage(count, reference_count),
    }
    return result, errors


def disparity_metrics(pred, gt, pred_valid, gt_valid) -> dict:
    """Measure disparity errors in pixels on the valid intersection only.

    1PE/2PE/3PE mean strictly greater than 1/2/3 pixels, as percentages of
    intersection pixels. GT-valid pixels lacking a valid prediction appear in
    gt_without_valid_pred_count and pred_valid_on_gt_pct, not as zero errors.
    Counts/error sums are additive for pixel-weighted aggregation; empty sums
    are zero identities, while undefined MAE/RMSE/error rates are None.
    """
    result, errors = _error_summary(pred, gt, pred_valid, gt_valid)
    count = result["intersection_count"]
    result["mae_px"] = float(result["sum_abs_error"] / count) if count else None
    result["rmse_px"] = float(np.sqrt(result["sum_squared_error"] / count)) if count else None
    for threshold in (1, 2, 3):
        bad = int(np.count_nonzero(errors > threshold))
        result[f"bad{threshold}_count"] = bad
        result[f"{threshold}pe_pct"] = _percentage(bad, count)
    return result


def depth_metrics(pred, gt, pred_valid, gt_valid) -> dict:
    """Measure metric depth MAE/RMSE on the same explicit valid intersection.

    Inputs must already be metres from a verified calibration convention.
    sum_abs_error is in metres and sum_squared_error in square metres.
    Coverage denominators and missing-prediction handling match disparity.
    """
    result, _ = _error_summary(pred, gt, pred_valid, gt_valid)
    count = result["intersection_count"]
    result["mae_m"] = float(result["sum_abs_error"] / count) if count else None
    result["rmse_m"] = float(np.sqrt(result["sum_squared_error"] / count)) if count else None
    return result
