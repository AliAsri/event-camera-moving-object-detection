"""SYNTHETIC_TEST_ONLY: common-mask comparisons and pixel-weighted aggregation."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("common_stereo", Path(__file__).resolve().parents[1] / "scripts/compare_stereo_common_pixels.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def comparison():
    gt = np.ones((1, 4), dtype=np.float32) * 10
    predictions = {window: (np.array([[10, 12, 14, 18]], dtype=np.float32), np.ones((1, 4), bool)) for window in MODULE.WINDOWS}
    predictions[25000][1][0, 0] = False
    predictions[50000][1][0, 1] = False
    return gt, np.ones_like(gt, dtype=bool), predictions


def rows_for(index, end, count, absolute):
    return [{"window_us": window, "gt_index": index, "end_us": end, "image_pixel_count": 20,
             "gt_valid_count": 10, "common_pixel_count": count, "mask_sha256": f"mask{index}",
             "sum_abs_error": absolute, "sum_squared_error": absolute * absolute,
             "bad1_count": 0, "bad2_count": 0, "bad3_count": 0} for window in MODULE.WINDOWS]


def test_all_three_windows_use_exactly_the_same_intersection():
    gt, valid, predictions = comparison()
    mask, rows = MODULE.compare_maps(gt, valid, predictions)
    assert np.array_equal(mask, [[False, False, True, True]])
    assert {row["common_pixel_count"] for row in rows} == {2}
    assert {row["mae_px"] for row in rows} == {6}
    assert {row["bad3_count"] for row in rows} == {2}
    assert {row["gt_valid_count"] for row in rows} == {4}


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_numeric_invalidity_is_respected_even_with_true_external_mask(value):
    gt, valid, predictions = comparison()
    predictions[100000][0][0, 2] = value
    mask, rows = MODULE.compare_maps(gt, valid, predictions)
    assert np.array_equal(mask, [[False, False, False, True]])
    assert all(row["common_pixel_count"] == 1 for row in rows)


def test_invalid_gt_never_enters_common_population():
    gt, valid, predictions = comparison()
    gt[0, 2] = 0
    mask, rows = MODULE.compare_maps(gt, valid, predictions)
    assert not mask[0, 2] and all(row["gt_valid_count"] == 3 for row in rows)


def test_empty_common_mask_has_undefined_errors():
    gt, valid, predictions = comparison()
    predictions[100000][1][:] = False
    mask, rows = MODULE.compare_maps(gt, valid, predictions)
    assert not mask.any()
    assert all(row["mae_px"] is None and row["rmse_px"] is None and row["3pe_pct"] is None for row in rows)


def test_exact_declared_windows_required():
    gt, valid, predictions = comparison()
    predictions.pop(100000)
    with pytest.raises(ValueError, match="Exactly"):
        MODULE.compare_maps(gt, valid, predictions)


def test_wrong_shape_and_nonboolean_masks_refused():
    gt, valid, predictions = comparison()
    predictions[100000] = (np.ones((2, 2)), np.ones((2, 2), bool))
    with pytest.raises(ValueError):
        MODULE.compare_maps(gt, valid, predictions)
    gt, valid, predictions = comparison()
    with pytest.raises(ValueError):
        MODULE.compare_maps(gt, valid.astype(int), predictions)


def test_aggregate_is_pixel_weighted_not_mean_of_frame_mae():
    rows = rows_for(1, 100, 1, 10) + rows_for(2, 200, 9, 9)
    result = MODULE.aggregate_rows(rows)
    assert all(row["mae_px"] == 1.9 for row in result)
    assert all(row["common_on_gt_pct"] == 50 for row in result)


@pytest.mark.parametrize("defect", ["missing_window", "duplicate", "timestamp", "common_count", "mask_hash", "invalid_count", "bad_count", "nonfinite_sum"])
def test_inconsistent_common_population_refused(defect):
    rows = rows_for(1, 100, 5, 2)
    if defect == "missing_window":
        rows.pop()
    elif defect == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif defect == "timestamp":
        rows[-1]["end_us"] = 101
    elif defect == "common_count":
        rows[-1]["common_pixel_count"] = 4
    elif defect == "mask_hash":
        rows[-1]["mask_sha256"] = "other"
    elif defect == "invalid_count":
        rows[-1]["gt_valid_count"] = -1
    elif defect == "bad_count":
        rows[0]["bad1_count"] = 6
    elif defect == "nonfinite_sum":
        rows[0]["sum_squared_error"] = np.inf
    with pytest.raises(ValueError):
        MODULE.aggregate_rows(rows)


def test_empty_aggregate_is_refused_and_zero_common_is_not_zero_error():
    with pytest.raises(ValueError):
        MODULE.aggregate_rows([])
    result = MODULE.aggregate_rows(rows_for(1, 100, 0, 0))
    assert all(row["mae_px"] is None and row["1pe_pct"] is None for row in result)


def test_run_refuses_existing_outputs_before_reading_real_data(tmp_path):
    path = tmp_path / "results/metrics/priority_stereo_common_summary.csv"
    path.parent.mkdir(parents=True)
    path.write_text("keep me")
    with pytest.raises(FileExistsError):
        MODULE.run(tmp_path)
    assert path.read_text() == "keep me"
