"""SYNTHETIC_TEST_ONLY: unbiased feature-based vertical residual checks."""

import cv2
import numpy as np
import pytest

from pfe_events.epipolar import measure_epipolar_residual


def textured_image():
    """Create a deterministic image with distinctive local feature patches."""
    rng = np.random.default_rng(42)
    image = np.zeros((240, 320), dtype=np.uint8)
    for _ in range(160):
        x, y = rng.integers([20, 20], [300, 220])
        radius = int(rng.integers(2, 8))
        cv2.circle(image, (int(x), int(y)), radius,
                   int(rng.integers(60, 256)), thickness=-1)
    cv2.putText(image, "PFE 42", (35, 120), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, 255, 2, cv2.LINE_AA)
    return image


@pytest.mark.parametrize("vertical_shift", [0, 3, 12, 40])
def test_known_horizontal_and_vertical_translation_are_measured(vertical_shift):
    left = textured_image()
    transform = np.float32([[1, 0, -8], [0, 1, -vertical_shift]])
    right = cv2.warpAffine(left, transform, (left.shape[1], left.shape[0]))
    result = measure_epipolar_residual(left, right)
    assert result["status"] == "MEASURED_TENTATIVE_CORRESPONDENCES"
    assert result["match_count"] >= 8
    assert result["geometry_filter"] == "NONE"
    assert result["summary"]["median_abs_dy_px"] == pytest.approx(vertical_shift, abs=0.35)
    assert result["summary"]["mean_signed_dy_px"] == pytest.approx(vertical_shift, abs=0.35)
    assert np.median([match["dx_px"] for match in result["matches"]]) == pytest.approx(8, abs=0.35)
    assert all(match["ratio_left_to_right"] < 0.75
               and match["ratio_right_to_left"] < 0.75 for match in result["matches"])
    consensus = result["fundamental_consensus"]
    assert consensus["status"] == "MEASURED_GENERAL_F_CONSENSUS"
    assert consensus["model"] == "GENERAL_FUNDAMENTAL_MATRIX"
    assert consensus["inlier_summary"]["median_abs_dy_px"] == pytest.approx(vertical_shift, abs=0.35)
    assert consensus["inlier_summary"]["mean_signed_dy_px"] == pytest.approx(vertical_shift, abs=0.35)
    assert consensus["inlier_count"] == sum(match["fundamental_inlier"] for match in result["matches"])


def test_no_vertical_filter_can_hide_a_large_residual(monkeypatch):
    left_points = [cv2.KeyPoint(20.0 + i * 10, 60.0, 4) for i in range(4)]
    right_points = [cv2.KeyPoint(12.0 + i * 10, 20.0, 4) for i in range(4)]
    descriptors = np.eye(4, 128, dtype=np.float32)
    detections = iter(((left_points, descriptors), (right_points, descriptors)))

    class Detector:
        def detectAndCompute(self, image, mask):
            return next(detections)

    monkeypatch.setattr(cv2, "SIFT_create", lambda **kwargs: Detector())
    image = np.zeros((100, 100), dtype=np.uint8)
    result = measure_epipolar_residual(image, image)
    assert result["match_count"] == 4
    assert result["summary"]["median_abs_dy_px"] == 40
    assert result["summary"]["mean_signed_dy_px"] == 40
    assert all(match["dy_px"] == 40 for match in result["matches"])
    assert result["fundamental_consensus"]["status"] == "NOT_ENOUGH_INLIERS"


def test_no_features_produce_missing_statistics_instead_of_false_zero():
    image = np.zeros((100, 100), dtype=np.uint8)
    result = measure_epipolar_residual(image, image)
    assert result["status"] == "NOT_ENOUGH_MATCHES"
    assert result["match_count"] == 0
    assert result["matches"] == []
    assert all(value is None for value in result["summary"].values())
    assert result["fundamental_consensus"]["status"] == "NOT_ENOUGH_INLIERS"
    assert all(value is None for value in result["fundamental_consensus"]["inlier_summary"].values())


def test_degenerate_f_diagnostic_preserves_raw_matches_and_missing_statistics(monkeypatch):
    monkeypatch.setattr(cv2, "findFundamentalMat", lambda *args, **kwargs: (None, None))
    image = textured_image()
    result = measure_epipolar_residual(image, image)
    assert result["match_count"] > 8
    assert result["summary"]["median_abs_dy_px"] == 0
    assert all(match["fundamental_inlier"] is None for match in result["matches"])
    assert result["fundamental_consensus"]["status"] == "NOT_ENOUGH_INLIERS"
    assert all(value is None for value in result["fundamental_consensus"]["inlier_summary"].values())


def test_orb_is_the_native_fallback_when_sift_is_unavailable(monkeypatch):
    monkeypatch.delattr(cv2, "SIFT_create")
    image = np.zeros((100, 100), dtype=np.uint8)
    assert measure_epipolar_residual(image, image)["detector"] == "ORB"


@pytest.mark.parametrize("ratio", [0, 1, -0.1, np.nan, True])
def test_invalid_ratio_threshold_is_rejected(ratio):
    image = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError, match="ratio_threshold"):
        measure_epipolar_residual(image, image, ratio_threshold=ratio)


@pytest.mark.parametrize("defect", ["float", "rgb", "shape", "empty"])
def test_inputs_must_be_matching_nonempty_uint8_grayscale_images(defect):
    left = right = np.zeros((100, 100), dtype=np.uint8)
    if defect == "float":
        left = left.astype(np.float32)
    elif defect == "rgb":
        left = np.zeros((100, 100, 3), dtype=np.uint8)
    elif defect == "shape":
        right = np.zeros((90, 100), dtype=np.uint8)
    else:
        left = right = np.zeros((0, 100), dtype=np.uint8)
    with pytest.raises(ValueError, match="uint8|shape|nonempty"):
        measure_epipolar_residual(left, right)
