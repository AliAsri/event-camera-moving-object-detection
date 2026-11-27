"""SYNTHETIC_TEST_ONLY: lookup maps and event rejection accounting."""

import numpy as np
import pytest

from pfe_events.rectification import rectify_events


def identity_map(height=480, width=640):
    y, x = np.indices((height, width))
    return np.stack((x, y), axis=-1).astype(np.float32)


def make_events(x, y):
    return {
        "x": np.asarray(x), "y": np.asarray(y),
        "t": np.arange(len(x), dtype=np.int64) + 10**16,
        "p": np.arange(len(x), dtype=np.int8) % 2,
    }


def test_native_identity_map_preserves_coordinates_and_alignment():
    events = make_events([0, 639, 17], [0, 479, 32])
    output, stats = rectify_events(events, identity_map())
    for key in ("x", "y", "t", "p"):
        np.testing.assert_array_equal(output[key], events[key])
    assert stats["input_count"] == stats["kept_count"] == 3
    assert stats["dropped_count"] == 0


def test_map_is_indexed_y_x_and_rounds_half_up():
    lookup = identity_map(3, 4)
    lookup[1, 2] = [0.5, 1.5]
    output, stats = rectify_events(make_events([2], [1]), lookup, image_size=(3, 4))
    np.testing.assert_array_equal(output["x"], [1])
    np.testing.assert_array_equal(output["y"], [2])
    assert stats["kept_count"] == 1


def test_invalid_raw_coordinates_are_dropped_before_map_indexing():
    events = make_events([-1, 4, 0.5, np.nan, np.inf, 2, 0], [0, 0, 0, 0, 0, 3, 0])
    output, stats = rectify_events(events, identity_map(3, 4), image_size=(3, 4))
    np.testing.assert_array_equal(output["t"], events["t"][-1:])
    np.testing.assert_array_equal(output["p"], events["p"][-1:])
    assert stats["input_count"] == 7
    assert stats["kept_count"] == 1
    assert stats["raw_nonfinite_count"] == 2
    assert stats["raw_noninteger_count"] == 1
    assert stats["raw_out_of_bounds_count"] == 3
    assert stats["dropped_count"] == 6


def test_invalid_rectified_coordinates_dropped_before_rounding():
    lookup = identity_map(3, 4)
    lookup[0] = [[-0.1, 0], [3.1, 0], [np.nan, 0], [0, np.inf]]
    output, stats = rectify_events(make_events([0, 1, 2, 3, 3], [0, 0, 0, 0, 2]), lookup, image_size=(3, 4))
    np.testing.assert_array_equal(output["x"], [3])
    np.testing.assert_array_equal(output["y"], [2])
    assert stats["rectified_nonfinite_count"] == 2
    assert stats["rectified_out_of_bounds_count"] == 2
    assert stats["dropped_count"] == 4


def test_empty_events_are_supported():
    output, stats = rectify_events(make_events([], []), identity_map())
    assert all(array.size == 0 for array in output.values())
    assert stats["input_count"] == stats["kept_count"] == stats["dropped_count"] == 0


def test_map_shape_must_match_image_size():
    with pytest.raises(ValueError, match="shape"):
        rectify_events(make_events([], []), np.zeros((480, 640)))
    with pytest.raises(ValueError, match="shape"):
        rectify_events(make_events([], []), np.zeros((640, 480, 2)))


def test_input_arrays_must_be_aligned():
    events = make_events([0], [0])
    events["p"] = np.array([])
    with pytest.raises(ValueError):
        rectify_events(events, identity_map())
