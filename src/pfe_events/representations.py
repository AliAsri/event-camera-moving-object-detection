"""Raster representations for events on a documented microsecond clock."""

from numbers import Integral, Real

import numpy as np


def _image_shape(image_size):
    """Validate and return the raster shape as (height, width)."""
    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
               or value <= 0 for value in image_size)
    ):
        raise ValueError("image_size must contain two positive integers (height, width)")
    return int(image_size[0]), int(image_size[1])


def _event_arrays(events):
    """Check aligned numeric arrays; keep timestamps as int64 microseconds."""
    try:
        arrays = {key: np.asarray(events[key]) for key in ("x", "y", "t", "p")}
    except (KeyError, TypeError) as error:
        raise ValueError("events must provide x, y, t and p arrays") from error
    if any(array.ndim != 1 for array in arrays.values()):
        raise ValueError("event arrays must be one-dimensional")
    if len({array.size for array in arrays.values()}) != 1:
        raise ValueError("event arrays must have equal lengths")
    if any(array.dtype.kind not in "biuf" for array in arrays.values()):
        raise ValueError("event arrays must be real numeric arrays")
    if arrays["t"].dtype.kind not in "iu":
        raise ValueError("timestamps must be integer microseconds")
    if arrays["t"].dtype.kind == "u" and np.any(arrays["t"] > np.iinfo(np.int64).max):
        raise ValueError("timestamps must fit int64")
    arrays["t"] = arrays["t"].astype(np.int64, copy=False)
    if not np.all(np.isfinite(arrays["p"])):
        raise ValueError("polarities must be finite")
    return arrays


def polarity_masks(p):
    """Return positive (p > 0) and negative (p <= 0) boolean masks."""
    polarities = np.asarray(p)
    if polarities.ndim != 1 or polarities.dtype.kind not in "biuf":
        raise ValueError("polarities must be a one-dimensional real numeric array")
    if not np.all(np.isfinite(polarities)):
        raise ValueError("polarities must be finite")
    return polarities > 0, polarities <= 0


def _raster_coordinates(events, image_size):
    """Reject coordinates that have not been rasterized to valid pixels."""
    height, width = _image_shape(image_size)
    x, y = events["x"], events["y"]
    if (
        not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
        or np.any(x < 0) or np.any(x > width - 1)
        or np.any(y < 0) or np.any(y > height - 1)
        or np.any(x != np.floor(x)) or np.any(y != np.floor(y))
    ):
        raise ValueError("event coordinates must be finite integer pixels inside image_size")
    return x.astype(np.intp), y.astype(np.intp)


def event_counts(events, *, image_size=(480, 640)):
    """Accumulate positive and negative counts in a (2, H, W) float32 array.

    Input coordinates must already be valid raster pixels. Repeated events at
    the same pixel are all counted; time slicing belongs to the reader.
    """
    arrays = _event_arrays(events)
    height, width = _image_shape(image_size)
    x, y = _raster_coordinates(arrays, image_size)
    positive, negative = polarity_masks(arrays["p"])
    counts = np.zeros((2, height, width), dtype=np.float32)
    np.add.at(counts[0], (y[positive], x[positive]), 1)
    np.add.at(counts[1], (y[negative], x[negative]), 1)
    return counts


def event_frame(events, t_end_us, *, c_max=5.0, tau_us=10000.0, image_size=(480, 640)):
    """Return positive counts, negative counts and a time surface in [0, 1].

    Counts use the fixed scale min(count, c_max) / c_max. The time surface uses
    exp(-(t_end_us - latest_pixel_time) / tau_us), or zero without an event.
    Times are integer microseconds on the same clock. Unsorted events are
    supported. An event exactly at t_end_us is accepted (surface value 1);
    events after it raise ValueError. The DSEC reader independently returns
    half-open [start, end) windows. No temporal offset is applied here.
    """
    for name, value in (("c_max", c_max), ("tau_us", tau_us)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a finite positive scalar")
    if isinstance(t_end_us, (bool, np.bool_)) or not isinstance(t_end_us, Integral):
        raise ValueError("t_end_us must be integer microseconds")
    end = int(t_end_us)
    if not np.iinfo(np.int64).min <= end <= np.iinfo(np.int64).max:
        raise ValueError("t_end_us must fit int64")
    arrays = _event_arrays(events)
    if np.any(arrays["t"] > end):
        raise ValueError("events contain future timestamps after t_end_us")
    if arrays["t"].size and int(arrays["t"].min()) < end - np.iinfo(np.int64).max:
        raise ValueError("event ages must fit int64 microseconds")
    counts = event_counts(arrays, image_size=image_size)
    height, width = _image_shape(image_size)
    x, y = _raster_coordinates(arrays, image_size)
    latest = np.full((height, width), np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(latest, (y, x), arrays["t"])
    touched = (counts[0] > 0) | (counts[1] > 0)
    surface = np.zeros((height, width), dtype=np.float32)
    ages_us = np.int64(end) - latest[touched]
    surface[touched] = np.exp(-ages_us.astype(np.float64) / float(tau_us))
    scaled = np.minimum(counts.astype(np.float64), float(c_max)) / float(c_max)
    return np.concatenate((scaled.astype(np.float32), surface[None]), axis=0)


def quantize_uint8(image):
    """Clip a finite representation to [0, 1], then round half up to [0, 255]."""
    values = np.asarray(image)
    if values.dtype.kind not in "biuf" or not np.all(np.isfinite(values)):
        raise ValueError("image must contain finite real numeric values")
    return np.floor(np.clip(values.astype(np.float64), 0, 1) * 255 + 0.5).astype(np.uint8)
