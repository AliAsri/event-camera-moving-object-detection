"""Rectification by per-pixel DSEC lookup maps, with rejection accounting."""

import numpy as np

from .representations import _event_arrays, _image_shape


def rectify_events(events, rectify_map, *, image_size=(480, 640)):
    """Map raw coordinates via rectify_map[y, x] and rasterize half up.

    The map must have shape (H, W, 2), containing rectified (x, y) coordinates.
    Raw nonfinite, noninteger and out-of-bounds coordinates are discarded.
    Rectified nonfinite or out-of-bounds points are discarded BEFORE rounding,
    so a point just outside the field of view cannot re-enter the image.
    Remaining nonnegative coordinates use floor(value + 0.5). Timestamp and
    polarity arrays retain their alignment and order; time is not shifted.
    Rejection categories are disjoint and sum to dropped_count.
    """
    arrays = _event_arrays(events)
    height, width = _image_shape(image_size)
    lookup = np.asarray(rectify_map)
    if lookup.shape != (height, width, 2):
        raise ValueError(f"rectify_map shape must be {(height, width, 2)}")
    if lookup.dtype.kind not in "biuf":
        raise ValueError("rectify_map must contain real numeric coordinates")

    x, y = arrays["x"], arrays["y"]
    finite = np.isfinite(x) & np.isfinite(y)
    integer = np.zeros(x.shape, dtype=bool)
    integer[finite] = (x[finite] == np.floor(x[finite])) & (y[finite] == np.floor(y[finite]))
    inside = integer & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    raw_indices = np.flatnonzero(inside)
    rectified = lookup[y[inside].astype(np.intp), x[inside].astype(np.intp)]
    mapped_finite = np.all(np.isfinite(rectified), axis=1)
    mapped_inside = (
        mapped_finite
        & (rectified[:, 0] >= 0) & (rectified[:, 0] <= width - 1)
        & (rectified[:, 1] >= 0) & (rectified[:, 1] <= height - 1)
    )
    kept_indices = raw_indices[mapped_inside]
    raster = np.floor(rectified[mapped_inside].astype(np.float64) + 0.5).astype(np.int64)
    output = {
        "x": raster[:, 0], "y": raster[:, 1],
        "t": arrays["t"][kept_indices], "p": arrays["p"][kept_indices],
    }
    stats = {
        "input_count": int(x.size),
        "kept_count": int(kept_indices.size),
        "dropped_count": int(x.size - kept_indices.size),
        "raw_nonfinite_count": int(np.count_nonzero(~finite)),
        "raw_noninteger_count": int(np.count_nonzero(finite & ~integer)),
        "raw_out_of_bounds_count": int(np.count_nonzero(integer & ~inside)),
        "rectified_nonfinite_count": int(np.count_nonzero(~mapped_finite)),
        "rectified_out_of_bounds_count": int(np.count_nonzero(mapped_finite & ~mapped_inside)),
    }
    return output, stats
