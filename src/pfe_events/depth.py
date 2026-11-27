"""DSEC event-pair calibration and depth from the full rectified Q matrix."""

from pathlib import Path

import cv2
import numpy as np
import yaml


def _matrix(value, shape, name):
    """Require a finite numeric matrix with an explicit shape."""
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric matrix") from error
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return matrix


def _rotation(value, name):
    """Check a proper rotation with a numerical, not physical, tolerance."""
    rotation = _matrix(value, (3, 3), name)
    if (not np.allclose(rotation @ rotation.T, np.eye(3), rtol=1e-5, atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=1e-5, atol=1e-7)):
        raise ValueError(f"{name} must be a proper rotation")
    return rotation


def load_event_calibration(yamlpath: str | Path) -> dict:
    """Load cam0/cam3 geometry and reject an inconsistent event-camera Q.

    DSEC calibration translations use the dataset metre convention; the YAML
    itself need not declare an SI unit. Comparing Q and extrinsics checks their
    geometric consistency, not the physical scale independently. T_30 is
    T_32 @ T_21 @ T_10, then its translation is rotated by R_rect3.
    The relative 1e-5 / absolute 1e-7 tolerances concern serialized calibration
    algebra only; they are not an empirical epipolar-alignment tolerance.
    """
    with Path(yamlpath).open(encoding="utf-8") as stream:
        calibration = yaml.safe_load(stream)
    if not isinstance(calibration, dict):
        raise ValueError("Calibration YAML must contain a mapping")
    try:
        intrinsics = calibration["intrinsics"]
        extrinsics = calibration["extrinsics"]
        q = _matrix(calibration["disparity_to_depth"]["cams_03"], (4, 4), "cams_03 Q")
        cameras = {key: intrinsics[key] for key in ("cam0", "cam3", "camRect0", "camRect3")}
    except (KeyError, TypeError) as error:
        raise ValueError("Calibration requires event cameras cam0/cam3 and cams_03 Q") from error
    for key, camera in cameras.items():
        expected_side = "left" if key.endswith("0") else "right"
        if (not isinstance(camera, dict) or camera.get("camera_type") != "event"
                or camera.get("camera_location") != expected_side
                or camera.get("camera_model") != "pinhole"
                or camera.get("is_rectified") is not key.startswith("camRect")
                or camera.get("resolution") != [640, 480]):
            raise ValueError(f"{key} must describe the expected 640x480 pinhole event camera")
    try:
        left = _matrix(cameras["camRect0"]["camera_matrix"], (4,), "camRect0 intrinsics")
        right = _matrix(cameras["camRect3"]["camera_matrix"], (4,), "camRect3 intrinsics")
        transforms = []
        for key in ("T_10", "T_21", "T_32"):
            transform = _matrix(extrinsics[key], (4, 4), key)
            if not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-7):
                raise ValueError(f"{key} must be a homogeneous rigid transform")
            _rotation(transform[:3, :3], key)
            transforms.append(transform)
        rect_left = _rotation(extrinsics["R_rect0"], "R_rect0")
        rect_right = _rotation(extrinsics["R_rect3"], "R_rect3")
    except (KeyError, TypeError) as error:
        raise ValueError("Calibration requires rectified event intrinsics and extrinsics") from error
    if (np.any(left[:2] <= 0) or np.any(right[:2] <= 0)
            or not np.allclose(left[:2], right[:2], rtol=1e-5, atol=1e-7)
            or not np.isclose(left[0], left[1], rtol=1e-5, atol=1e-7)
            or not np.isclose(left[3], right[3], rtol=1e-5, atol=1e-7)):
        raise ValueError("Rectified event intrinsics must use compatible positive focal lengths and cy")
    transform_30 = transforms[2] @ transforms[1] @ transforms[0]
    rectified_translation = rect_right @ transform_30[:3, 3]
    rectified_rotation = rect_right @ transform_30[:3, :3] @ rect_left.T
    baseline_transform = float(-rectified_translation[0])
    if (baseline_transform <= 0
            or not np.allclose(rectified_translation[1:], 0, rtol=0, atol=1e-7)
            or not np.allclose(rectified_rotation, np.eye(3), rtol=1e-5, atol=1e-7)):
        raise ValueError("Event rectification must give a horizontal negative-x right-camera translation")
    if q[3, 2] <= 0:
        raise ValueError("Event Q requires a positive inverse baseline for left-minus-right disparity")
    baseline_q = float(1.0 / q[3, 2])
    if not np.isclose(baseline_q, baseline_transform, rtol=1e-5, atol=1e-7):
        raise ValueError("Event Q baseline differs from T_30 after event-camera rectification")
    expected_q = np.array([
        [1, 0, 0, -left[2]], [0, 1, 0, -left[3]], [0, 0, 0, left[0]],
        [0, 0, 1 / baseline_transform, (right[2] - left[2]) / baseline_transform],
    ], dtype=np.float64)
    if not np.allclose(q, expected_q, rtol=1e-5, atol=1e-7):
        raise ValueError("cams_03 Q does not match the rectified event-camera intrinsics")
    return {
        "Q": q, "focal_px": float(left[0]), "baseline_m": baseline_q,
        "baseline_from_extrinsics_m": baseline_transform, "image_size": (480, 640),
        "left_camera": "cam0", "right_camera": "cam3", "q_key": "cams_03",
        "length_unit": "m",
        "unit_basis": "DSEC metre convention; Q/extrinsics consistency does not independently establish SI scale",
        "source_path": str(yamlpath),
        "checks": {
            "baseline_consistent": True, "event_q_matches_intrinsics": True,
            "rectified_rotation_max_abs_error": float(np.abs(rectified_rotation - np.eye(3)).max()),
            "rectified_translation_yz_max_abs_m": float(np.abs(rectified_translation[1:]).max()),
            "baseline_relative_difference": float(abs(baseline_q - baseline_transform) / baseline_transform),
            "numerical_rtol": 1e-5, "numerical_atol": 1e-7,
        },
    }


def disparity_to_depth(disparity, Q, valid_mask=None):
    """Return float32 metric Z and a boolean mask from full OpenCV Q reprojection.

    Only finite positive disparities allowed by valid_mask can contribute.
    Nonpositive/nonfinite Z is masked as NaN. No distance cutoff is applied.
    In particular, Q[3,3] is retained rather than assuming Z=f*B/disparity.
    Metric output assumes Q uses the DSEC metre calibration convention.
    """
    values = np.asarray(disparity)
    q = _matrix(Q, (4, 4), "Q")
    if values.ndim != 2 or values.dtype.kind not in "iuf":
        raise ValueError("disparity must be a two-dimensional real numeric array")
    valid = np.isfinite(values) & (values > 0)
    if valid_mask is not None:
        external = np.asarray(valid_mask)
        if external.dtype != np.bool_ or external.shape != values.shape:
            raise ValueError("valid_mask must be boolean with the disparity shape")
        valid &= external
    depth = np.full(values.shape, np.nan, dtype=np.float32)
    if values.size == 0:
        return depth, valid
    with np.errstate(over="ignore", under="ignore"):
        safe_disparity = np.where(valid, values, 0).astype(np.float32)
    valid &= np.isfinite(safe_disparity) & (safe_disparity > 0)
    safe_disparity[~valid] = 0
    projected = cv2.reprojectImageTo3D(safe_disparity, q, handleMissingValues=False)
    z = projected[:, :, 2]
    valid &= np.isfinite(z) & (z > 0)
    depth[valid] = z[valid]
    return depth, valid


def box_depth_statistics(boxes, depth, pred_valid, depth_gt, gt_valid, *, minimum_pixels=10):
    """Summarize metric Z in identical continuous-coordinate box ROIs.

    Pixel centers (x+.5,y+.5) must lie inside the half-open box. Predicted and
    reference medians use their own valid positive finite Z populations; paired
    depth error and paired medians use their common pixels in that SAME ROI.
    This is box-level support information, not foreground segmentation or an
    independent depth-sensor evaluation. Insufficient support stays None.
    """
    if isinstance(minimum_pixels, (bool, np.bool_)) or not isinstance(minimum_pixels, (int, np.integer)) or minimum_pixels < 1:
        raise ValueError("minimum_pixels must be a positive integer")
    pred, reference = np.asarray(depth), np.asarray(depth_gt)
    pm, gm = np.asarray(pred_valid), np.asarray(gt_valid)
    if (pred.ndim != 2 or reference.shape != pred.shape or pred.dtype.kind not in "iuf"
            or reference.dtype.kind not in "iuf" or pm.dtype != np.bool_ or gm.dtype != np.bool_
            or pm.shape != pred.shape or gm.shape != pred.shape):
        raise ValueError("Depth arrays and boolean masks must have the same two-dimensional shape")
    values = np.asarray(boxes)
    if values.shape == (0,):
        values = values.reshape(0, 4)
    h, w = pred.shape
    if (values.ndim != 2 or values.shape[1:] != (4,) or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values[:, 2:] <= values[:, :2])
            or np.any(values[:, [0, 2]] > w) or np.any(values[:, [1, 3]] > h)):
        raise ValueError("Boxes must be finite nondegenerate xyxy inside the depth image")
    pm = pm & np.isfinite(pred) & (pred > 0)
    gm = gm & np.isfinite(reference) & (reference > 0)
    output = []
    for box in values:
        x1, y1, x2, y2 = np.clip(np.ceil(box.astype(np.float64)-.5), [0, 0, 0, 0], [w, h, w, h]).astype(int)
        p, g = pred[y1:y2, x1:x2], reference[y1:y2, x1:x2]
        pv, gv = pm[y1:y2, x1:x2], gm[y1:y2, x1:x2]
        both = pv & gv
        area, pc, gc, cc = p.size, int(pv.sum()), int(gv.sum()), int(both.sum())
        median = lambda data, mask, count: float(np.median(data[mask])) if count >= minimum_pixels else None
        output.append({
            "box_xyxy": box.astype(float).tolist(), "pixel_bounds_xyxy": [int(v) for v in (x1,y1,x2,y2)],
            "roi_pixel_count": int(area), "pred_valid_count": pc, "gt_valid_count": gc, "common_valid_count": cc,
            "pred_valid_roi_pct": 100*pc/area if area else None,
            "pred_valid_on_gt_pct": 100*cc/gc if gc else None,
            "pred_median_z_m": median(p,pv,pc), "gt_median_z_m": median(g,gv,gc),
            "common_pred_median_z_m": median(p,both,cc), "common_gt_median_z_m": median(g,both,cc),
            "common_mae_z_m": float(np.abs(p[both].astype(np.float64)-g[both]).mean()) if cc >= minimum_pixels else None,
            "minimum_pixels": int(minimum_pixels),
            "support_status": "EMPTY_ROI" if not area else "SUPPORTED" if pc >= minimum_pixels else "INSUFFICIENT_PRED_SUPPORT",
            "comparison_scope": "identical_roi_common_valid_pixels",
        })
    return output
