"""SYNTHETIC_TEST_ONLY: event counts, fixed scaling and time surfaces."""

import numpy as np
import pytest

from pfe_events.representations import (
    event_counts,
    event_frame,
    polarity_masks,
    quantize_uint8,
)


def make_events(x=(), y=(), t=(), p=()):
    return {
        "x": np.asarray(x), "y": np.asarray(y),
        "t": np.asarray(t, dtype=np.int64), "p": np.asarray(p),
    }


@pytest.mark.parametrize("polarities", [[0, 1, 0, 1], [-1, 1, -1, 1]])
def test_polarity_encodings(polarities):
    positive, negative = polarity_masks(np.array(polarities))
    np.testing.assert_array_equal(positive, [False, True, False, True])
    np.testing.assert_array_equal(negative, [True, False, True, False])
    assert positive.dtype == negative.dtype == np.bool_


def test_duplicate_coordinates_accumulate_separate_polarities():
    events = make_events([1, 1, 1, 0], [0, 0, 0, 1], [1, 2, 3, 4], [1, 1, 0, -1])
    counts = event_counts(events, image_size=(2, 3))
    assert counts.shape == (2, 2, 3)
    assert counts.dtype == np.float32
    assert counts[0, 0, 1] == 2
    assert counts[1, 0, 1] == 1
    assert counts[1, 1, 0] == 1
    assert counts.sum() == 4


def test_fixed_normalization_does_not_depend_on_other_pixels_or_samples():
    first = make_events([0], [0], [99], [1])
    other = make_events([0] * 20 + [1], [0] * 21, [99] * 21, [1] * 21)
    first_before = event_frame(first, 100, c_max=5, image_size=(1, 2))
    other_frame = event_frame(other, 100, c_max=5, image_size=(1, 2))
    first_after = event_frame(first, 100, c_max=5, image_size=(1, 2))
    np.testing.assert_array_equal(first_before, first_after)
    assert first_before[0, 0, 0] == pytest.approx(0.2)
    assert other_frame[0, 0, 0] == 1
    assert other_frame[0, 0, 1] == pytest.approx(0.2)


def test_time_surface_uses_latest_unsorted_event_and_exact_integer_age():
    end = 10**16 + 100
    events = make_events([0, 0, 1], [0, 0, 0], [end - 1, end - 30, end - 2], [1, 0, 1])
    frame = event_frame(events, end, c_max=2, tau_us=1, image_size=(1, 3))
    np.testing.assert_allclose(frame[2, 0], [np.exp(-1), np.exp(-2), 0], rtol=1e-6)
    assert frame.dtype == np.float32
    assert np.all((frame >= 0) & (frame <= 1))


def test_exact_end_time_allowed_and_future_rejected():
    events = make_events([0], [0], [10], [1])
    assert event_frame(events, 10, image_size=(1, 1))[2, 0, 0] == 1
    with pytest.raises(ValueError, match="future"):
        event_frame(events, 9, image_size=(1, 1))


def test_empty_events_produce_zero_frames():
    empty = make_events()
    assert not event_counts(empty).any()
    frame = event_frame(empty, 100)
    assert frame.shape == (3, 480, 640)
    assert frame.dtype == np.float32
    assert not frame.any()


@pytest.mark.parametrize("parameter", ["c_max", "tau_us"])
@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, None, "wrong", 1j, True, []])
def test_invalid_frame_parameters(parameter, value):
    with pytest.raises(ValueError):
        event_frame(make_events(), 0, **{parameter: value})


@pytest.mark.parametrize("image_size", [(0, 2), (2, -1), (1.5, 2), (2,), (True, 2)])
def test_invalid_image_size(image_size):
    with pytest.raises(ValueError):
        event_counts(make_events(), image_size=image_size)


@pytest.mark.parametrize("x", [-1, 640, 0.5, np.nan, np.inf])
def test_counts_require_valid_raster_coordinates(x):
    with pytest.raises(ValueError):
        event_counts(make_events([x], [0], [1], [1]))


def test_mismatched_event_arrays_rejected():
    with pytest.raises(ValueError):
        event_counts(make_events([0], [], [1], [1]))


def test_noninteger_timestamps_rejected():
    events = make_events([0], [0], [1], [1])
    events["t"] = np.array([1.5])
    with pytest.raises(ValueError):
        event_frame(events, 2)
    with pytest.raises(ValueError):
        event_frame(make_events(), 1.5)


def test_timestamp_overflow_rejected_instead_of_wrapping():
    events = make_events([0], [0], [1], [1])
    events["t"] = np.array([2**64 - 1], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        event_frame(events, 2)


def test_quantization_rounds_and_clips_explicitly():
    np.testing.assert_array_equal(
        quantize_uint8(np.array([-1, 0, 0.5, 1, 2])), [0, 0, 128, 255, 255]
    )
    assert quantize_uint8(np.zeros((2, 3), dtype=np.float32)).dtype == np.uint8


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_quantization_rejects_nonfinite_values(value):
    with pytest.raises(ValueError):
        quantize_uint8(np.array([value]))
