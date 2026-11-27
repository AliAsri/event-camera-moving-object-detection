"""SYNTHETIC_TEST_ONLY: event-camera calibration and metric depth."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from pfe_events.depth import disparity_to_depth, load_event_calibration


def synthetic_calibration():
    """Build a pinhole event stereo pair with a 0.2 m baseline."""
    identity = np.eye(4)
    translation = identity.copy()
    translation[0, 3] = -0.2
    intrinsics = {}
    for key, side, rectified in [("cam0", "left", False), ("cam3", "right", False),
                                  ("camRect0", "left", True), ("camRect3", "right", True)]:
        intrinsics[key] = {"camera_type": "event", "camera_location": side,
                           "camera_model": "pinhole", "is_rectified": rectified,
                           "resolution": [640, 480], "camera_matrix": [100.0, 100.0, 0.0, 0.0]}
    q = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 100], [0, 0, 5, 0]]
    return {"intrinsics": intrinsics,
            "extrinsics": {"T_10": identity.tolist(), "T_21": translation.tolist(),
                           "T_32": identity.tolist(), "R_rect0": np.eye(3).tolist(),
                           "R_rect3": np.eye(3).tolist()},
            "disparity_to_depth": {"cams_03": q, "cams_12": (np.eye(4) * 999).tolist()}}


def write_calibration(tmp_path, calibration):
    path = tmp_path / "synthetic_cam_to_cam.yaml"
    path.write_text(yaml.safe_dump(calibration), encoding="utf-8")
    return path


def test_load_event_pair_and_ignore_rgb_q(tmp_path):
    calibration = synthetic_calibration()
    result = load_event_calibration(write_calibration(tmp_path, calibration))
    np.testing.assert_allclose(result["Q"], calibration["disparity_to_depth"]["cams_03"])
    assert result["baseline_m"] == pytest.approx(0.2)
    assert result["focal_px"] == 100.0
    assert result["image_size"] == (480, 640)
    assert result["length_unit"] == "m"
    assert "convention" in result["unit_basis"].lower()
    assert result["checks"]["baseline_consistent"]


def test_calibration_q_principal_point_offset_is_supported(tmp_path):
    calibration = synthetic_calibration()
    calibration["intrinsics"]["camRect3"]["camera_matrix"][2] = 2.0
    calibration["disparity_to_depth"]["cams_03"][3][3] = 10.0
    result = load_event_calibration(write_calibration(tmp_path, calibration))
    assert result["Q"][3, 3] == 10.0


@pytest.mark.parametrize("defect", ["missing_event_q", "rgb_event_camera", "resolution",
                                    "baseline", "q_focal", "q_sign", "transform",
                                    "rotation", "camera_model", "q_nonfinite"])
def test_reject_wrong_camera_pair_or_geometry(tmp_path, defect):
    calibration = deepcopy(synthetic_calibration())
    if defect == "missing_event_q":
        del calibration["disparity_to_depth"]["cams_03"]
    elif defect == "rgb_event_camera":
        calibration["intrinsics"]["cam0"]["camera_type"] = "frame"
    elif defect == "resolution":
        calibration["intrinsics"]["camRect3"]["resolution"] = [1440, 1080]
    elif defect == "baseline":
        calibration["extrinsics"]["T_21"][0][3] = -0.4
    elif defect == "q_focal":
        calibration["disparity_to_depth"]["cams_03"][2][3] = 200
    elif defect == "q_sign":
        calibration["disparity_to_depth"]["cams_03"][3][2] = -5
    elif defect == "transform":
        calibration["extrinsics"]["T_32"][3][3] = 2
    elif defect == "rotation":
        calibration["extrinsics"]["R_rect3"][0][0] = 2
    elif defect == "camera_model":
        calibration["intrinsics"]["cam3"]["camera_model"] = "fisheye"
    elif defect == "q_nonfinite":
        calibration["disparity_to_depth"]["cams_03"][2][3] = float("nan")
    with pytest.raises(ValueError):
        load_event_calibration(write_calibration(tmp_path, calibration))


def test_known_depth_z_equals_focal_times_baseline_over_disparity():
    q = np.asarray(synthetic_calibration()["disparity_to_depth"]["cams_03"])
    depth, valid = disparity_to_depth(np.array([[2.0, 4.0, 10.0]]), q)
    np.testing.assert_allclose(depth, [[10.0, 5.0, 2.0]])
    assert depth.dtype == np.float32
    assert valid.dtype == np.bool_ and valid.all()


def test_full_q_reprojection_uses_nonzero_q33():
    q = np.asarray(synthetic_calibration()["disparity_to_depth"]["cams_03"], dtype=float)
    q[3, 3] = 2.0
    disparity = np.array([[1.0, 2.0, 4.0]])
    depth, valid = disparity_to_depth(disparity, q)
    np.testing.assert_allclose(depth, 100.0 / (5 * disparity + 2), rtol=1e-6)
    assert valid.all()
    assert not np.allclose(depth, 20.0 / disparity)


def test_invalid_disparity_and_external_mask_produce_nan():
    q = np.asarray(synthetic_calibration()["disparity_to_depth"]["cams_03"])
    disparity = np.array([[0.0, -1.0, np.nan, np.inf, 2.0, 4.0]])
    mask = np.array([[True, True, True, True, False, True]])
    depth, valid = disparity_to_depth(disparity, q, valid_mask=mask)
    np.testing.assert_array_equal(valid, [[False, False, False, False, False, True]])
    assert np.isnan(depth[0, :5]).all()
    assert depth[0, 5] == 5.0


def test_nonpositive_or_nonfinite_reprojected_z_is_invalid():
    q = np.asarray(synthetic_calibration()["disparity_to_depth"]["cams_03"], dtype=float)
    q[3, 3] = -5.0
    depth, valid = disparity_to_depth(np.array([[0.5, 1.0, 2.0]]), q)
    np.testing.assert_array_equal(valid, [[False, False, True]])
    assert np.isnan(depth[0, :2]).all()
    assert depth[0, 2] == 20.0


def test_no_arbitrary_far_depth_cutoff():
    q = np.asarray(synthetic_calibration()["disparity_to_depth"]["cams_03"])
    depth, valid = disparity_to_depth(np.array([[0.001]]), q)
    assert valid[0, 0]
    assert depth[0, 0] == pytest.approx(20_000, rel=1e-6)


@pytest.mark.parametrize("disparity,q,mask", [
    (np.ones(3), np.eye(4), None),
    (np.ones((1, 3)), np.eye(3), None),
    (np.ones((1, 3)), np.eye(4), np.ones((1, 3), dtype=int)),
    (np.ones((1, 3)), np.eye(4), np.ones((2, 3), dtype=bool)),
])
def test_reprojection_rejects_invalid_shapes_or_mask(disparity, q, mask):
    with pytest.raises(ValueError):
        disparity_to_depth(disparity, q, valid_mask=mask)


def test_empty_depth_map():
    depth, valid = disparity_to_depth(np.empty((0, 0)), np.eye(4))
    assert depth.shape == valid.shape == (0, 0)
