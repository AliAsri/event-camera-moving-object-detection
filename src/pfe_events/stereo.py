"""Classical stereo on rectified event time surfaces and explicit disparity units."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .representations import event_frame, quantize_uint8


_DEFAULT_PARAMS = {
    "min_disparity": 0,
    "num_disparities": 128,
    "block_size": 5,
    "P1": 200,
    "P2": 800,
    "uniqueness_ratio": 10,
    "disp12_max_diff": 1,
    "pre_filter_cap": 31,
    "speckle_window_size": 50,
    "speckle_range": 2,
    "mode": "SGBM_3WAY",
}


def _fixed_point_map(raw, dtype):
    """Check the encoding instead of silently casting another representation."""
    array = np.asarray(raw)
    if array.ndim != 2:
        raise ValueError("disparity must be a two-dimensional map")
    if array.dtype != dtype:
        raise ValueError(f"disparity dtype must be {np.dtype(dtype).name}")
    return array


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if not -(2**31) <= int(value) < 2**31:
        raise ValueError(f"{name} must fit a signed 32-bit integer")
    return int(value)


def decode_gt_disparity(raw_uint16):
    """Decode DSEC uint16 PNG values to float32 pixels using /256.0.

    A stored zero remains zero and has a False validity mask. Metrics must use
    that mask; no dense ground truth is inferred for unlabelled pixels.
    """
    raw = _fixed_point_map(raw_uint16, np.uint16)
    return raw.astype(np.float32) / 256.0, raw > 0


def decode_sgbm_disparity(raw_int16, min_disparity=0):
    """Decode OpenCV fixed-point /16.0 disparity; mark invalid values as NaN.

    The OpenCV sentinel is raw <= (min_disparity - 1) * 16. Nonpositive
    disparities are also invalid for this project's positive-depth convention.
    """
    raw = _fixed_point_map(raw_int16, np.int16)
    minimum = _integer(min_disparity, "min_disparity")
    disparity = raw.astype(np.float32) / 16.0
    valid = (raw.astype(np.int64) > (minimum - 1) * 16) & (disparity > 0)
    disparity[~valid] = np.nan
    return disparity, valid


def stereo_image(events, end_us, *, tau_us=50000, image_size=(480, 640)):
    """Quantize a latest-event time surface to a single uint8 stereo image.

    Apply the same end time, tau_us and image size to both rectified views.
    The caller slices the independently configurable stereo window beforehand.
    Polarity does not change this representation. No per-image scaling occurs.
    """
    surface = event_frame(events, end_us, tau_us=tau_us, image_size=image_size)[2]
    return quantize_uint8(surface)


def _sgbm_parameters(params, shape):
    """Validate a small explicit configuration before entering native OpenCV."""
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping of SGBM parameters")
    unknown = set(params) - set(_DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"unknown SGBM parameters: {sorted(unknown)}")
    values = {**_DEFAULT_PARAMS, **params}
    for key in values.keys() - {"mode"}:
        values[key] = _integer(values[key], key)
    minimum, count, block = (values[key] for key in ("min_disparity", "num_disparities", "block_size"))
    if count <= 0 or count % 16:
        raise ValueError("num_disparities must be positive and divisible by 16")
    if minimum < -2047 or minimum + count > 2047:
        raise ValueError("disparity search range must fit OpenCV int16 fixed-point encoding")
    if block < 1 or block % 2 == 0 or block > min(shape):
        raise ValueError("block_size must be positive, odd and fit the image")
    if shape[1] <= count + max(minimum, 0) + block // 2:
        raise ValueError("image width is too small for the disparity search range")
    if not 0 < values["P1"] < values["P2"] <= 32767:
        raise ValueError("smoothness penalties must satisfy 0 < P1 < P2 <= 32767")
    if not 0 <= values["uniqueness_ratio"] <= 100:
        raise ValueError("uniqueness_ratio must be between 0 and 100")
    if not 1 <= values["pre_filter_cap"] <= 255:
        raise ValueError("pre_filter_cap must be between 1 and 255")
    if values["speckle_window_size"] < 0 or values["speckle_range"] < 0:
        raise ValueError("speckle parameters must be nonnegative")
    return values


def compute_sgbm(left_u8, right_u8, params):
    """Compute left-view disparity in pixels with native OpenCV StereoSGBM.

    Inputs must be equally sized nonempty 2D uint8 images, already synchronized
    and rectified. Config keys use snake_case except OpenCV's P1 and P2.
    Unspecified values use the defaults at the top of this module. mode may be
    SGBM, HH, SGBM_3WAY or HH4 (string or matching OpenCV integer constant).
    Return (float32 disparity, boolean validity mask); invalid disparity is NaN.
    """
    left, right = np.asarray(left_u8), np.asarray(right_u8)
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape or not left.size:
        raise ValueError("stereo images must be nonempty 2D arrays with the same shape")
    if left.dtype != np.uint8 or right.dtype != np.uint8:
        raise ValueError("stereo images must have dtype uint8")
    values = _sgbm_parameters(params, left.shape)

    import cv2

    modes = {
        "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
        "HH": cv2.STEREO_SGBM_MODE_HH,
        "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        "HH4": cv2.STEREO_SGBM_MODE_HH4,
    }
    mode = values["mode"]
    if isinstance(mode, str):
        if mode not in modes:
            raise ValueError("mode must be SGBM, HH, SGBM_3WAY or HH4")
        mode = modes[mode]
    else:
        mode = _integer(mode, "mode")
        if mode not in modes.values():
            raise ValueError("unknown OpenCV SGBM mode")
    matcher = cv2.StereoSGBM_create(
        minDisparity=values["min_disparity"],
        numDisparities=values["num_disparities"],
        blockSize=values["block_size"],
        P1=values["P1"], P2=values["P2"],
        uniquenessRatio=values["uniqueness_ratio"],
        disp12MaxDiff=values["disp12_max_diff"],
        preFilterCap=values["pre_filter_cap"],
        speckleWindowSize=values["speckle_window_size"],
        speckleRange=values["speckle_range"], mode=mode,
    )
    raw = matcher.compute(np.ascontiguousarray(left), np.ascontiguousarray(right))
    return decode_sgbm_disparity(raw, values["min_disparity"])
