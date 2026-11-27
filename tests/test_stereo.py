"""SYNTHETIC_TEST_ONLY: disparity encodings and a known stereo translation."""

import numpy as np
import pytest

from pfe_events.stereo import (
    compute_sgbm,
    decode_gt_disparity,
    decode_sgbm_disparity,
    stereo_image,
)


def test_gt_fixed_point_factor_is_256_and_zero_is_invalid():
    raw = np.array([[0, 256, 384, 65535]], dtype=np.uint16)
    disparity, valid = decode_gt_disparity(raw)
    np.testing.assert_array_equal(disparity, [[0, 1, 1.5, 65535 / 256]])
    np.testing.assert_array_equal(valid, [[False, True, True, True]])
    assert disparity.dtype == np.float32
    assert valid.dtype == np.bool_


def test_sgbm_fixed_point_factor_is_16_and_invalid_predictions_are_nan():
    raw = np.array([[-32, -16, -1, 0, 8, 16, 128]], dtype=np.int16)
    disparity, valid = decode_sgbm_disparity(raw)
    np.testing.assert_array_equal(valid, [[False, False, False, False, True, True, True]])
    assert np.isnan(disparity[~valid]).all()
    np.testing.assert_array_equal(disparity[valid], [0.5, 1, 8])
    assert disparity.dtype == np.float32


def test_sgbm_minimum_disparity_sentinel_even_when_positive():
    raw = np.array([[16, 48, 49, 64, 128]], dtype=np.int16)
    disparity, valid = decode_sgbm_disparity(raw, min_disparity=4)
    np.testing.assert_array_equal(valid, [[False, False, True, True, True]])
    np.testing.assert_array_equal(disparity[valid], [49 / 16, 4, 8])


def test_negative_minimum_disparity_does_not_make_negative_depth_valid():
    raw = np.array([[-48, -32, -16, 0, 16]], dtype=np.int16)
    disparity, valid = decode_sgbm_disparity(raw, min_disparity=-2)
    np.testing.assert_array_equal(valid, [[False, False, False, False, True]])
    assert disparity[0, -1] == 1


@pytest.mark.parametrize("decoder,dtype", [(decode_gt_disparity, np.float32), (decode_sgbm_disparity, np.uint16)])
def test_decoders_reject_incorrect_fixed_point_dtype(decoder, dtype):
    with pytest.raises(ValueError, match="dtype"):
        decoder(np.zeros((2, 3), dtype=dtype))


@pytest.mark.parametrize("decoder,dtype", [(decode_gt_disparity, np.uint16), (decode_sgbm_disparity, np.int16)])
def test_decoders_require_a_disparity_map(decoder, dtype):
    with pytest.raises(ValueError, match="two-dimensional"):
        decoder(np.zeros(3, dtype=dtype))


def test_stereo_time_surface_quantization_is_shared_and_polarity_independent():
    end = 10**16 + 100
    left = {
        "x": np.array([0, 1, 1]), "y": np.array([0, 0, 0]),
        "t": np.array([end, end - 2, end - 1], dtype=np.int64),
        "p": np.array([0, 1, -1]),
    }
    right = {key: value.copy() for key, value in left.items()}
    right["p"] = np.array([1, -1, 1])
    left_image = stereo_image(left, end, tau_us=1, image_size=(1, 3))
    right_image = stereo_image(right, end, tau_us=1, image_size=(1, 3))
    np.testing.assert_array_equal(left_image, [[255, 94, 0]])
    np.testing.assert_array_equal(left_image, right_image)
    assert left_image.dtype == np.uint8


def test_stereo_image_rejects_future_events():
    events = {"x": np.array([0]), "y": np.array([0]), "t": np.array([11]), "p": np.array([1])}
    with pytest.raises(ValueError, match="future"):
        stereo_image(events, 10)


@pytest.mark.parametrize("left,right", [
    (np.zeros((20, 160), dtype=np.float32), np.zeros((20, 160), dtype=np.uint8)),
    (np.zeros((20, 160), dtype=np.uint8), np.zeros((21, 160), dtype=np.uint8)),
    (np.zeros((20, 160, 3), dtype=np.uint8), np.zeros((20, 160, 3), dtype=np.uint8)),
    (np.zeros((0, 160), dtype=np.uint8), np.zeros((0, 160), dtype=np.uint8)),
])
def test_sgbm_rejects_incompatible_images(left, right):
    with pytest.raises(ValueError):
        compute_sgbm(left, right, {})


@pytest.mark.parametrize("params", [
    {"num_disparities": 15}, {"num_disparities": 0},
    {"block_size": 4}, {"block_size": 0},
    {"P1": 800, "P2": 200}, {"P1": -1},
    {"uniqueness_ratio": -1}, {"speckle_window_size": -1},
    {"speckle_range": -1}, {"pre_filter_cap": 0},
    {"min_disparity": 0.5}, {"num_disparities": True},
    {"mode": "unknown"}, {"not_a_parameter": 1},
])
def test_sgbm_rejects_invalid_configuration(params):
    image = np.zeros((30, 256), dtype=np.uint8)
    with pytest.raises(ValueError):
        compute_sgbm(image, image, params)


def test_sgbm_search_range_must_fit_image():
    image = np.zeros((30, 128), dtype=np.uint8)
    with pytest.raises(ValueError, match="width"):
        compute_sgbm(image, image, {})


def test_sgbm_recovers_known_eight_pixel_shift_in_texture_interior():
    rng = np.random.default_rng(7)
    left = rng.integers(0, 256, size=(64, 192), dtype=np.uint8)
    right = rng.integers(0, 256, size=left.shape, dtype=np.uint8)
    right[:, :-8] = left[:, 8:]
    disparity, valid = compute_sgbm(left, right, {
        "num_disparities": 32, "speckle_window_size": 0,
        "uniqueness_ratio": 5,
    })
    interior = np.s_[8:-8, 48:-16]
    assert valid[interior].mean() > 0.95
    assert np.median(disparity[interior][valid[interior]]) == pytest.approx(8, abs=0.1)
    assert disparity.shape == valid.shape == left.shape
    assert np.isnan(disparity[~valid]).all()
