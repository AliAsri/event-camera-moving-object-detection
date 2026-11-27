"""A baseline for active event regions, without independent-motion inference."""

from numbers import Integral, Real

import numpy as np


def detect_active_regions(counts, min_count=3, min_area=20, morph_kernel=0):
    """Detect connected activity regions from raw positive/negative event counts.

    counts has shape (2, H, W), with finite nonnegative values. Threshold the
    sum using activity >= min_count, optionally close with an odd square kernel,
    then retain eight-connected components with at least min_area mask pixels.

    Each box uses continuous half-open xyxy coordinates: [x, y, x+w, y+h]. Its
    score is density / (density + 1), where density is the original event count
    summed over the whole bounding rectangle, divided by its rectangle area.
    The score has a fixed scale independent of other regions or images. The
    area filter instead uses the component's mask area AFTER optional closing.

    Return float32 boxes (N, 4), float32 scores (N,), and int64 labels (N,)
    equal to one, sorted by y_min then x_min. Empty outputs retain these shapes.
    These are active-region proposals; ego-motion can activate static objects.
    """
    array = np.asarray(counts)
    if (array.ndim != 3 or array.shape[0] != 2 or min(array.shape[1:]) < 1
            or array.dtype.kind not in "iuf"):
        raise ValueError("counts must be a real numeric array with shape (2, H, W), H/W > 0")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("counts must be finite and nonnegative")
    if (isinstance(min_count, (bool, np.bool_)) or not isinstance(min_count, Real)
            or not np.isfinite(min_count) or min_count <= 0):
        raise ValueError("min_count must be a finite positive number")
    if (isinstance(min_area, (bool, np.bool_)) or not isinstance(min_area, Integral)
            or min_area <= 0):
        raise ValueError("min_area must be a positive integer")
    if (isinstance(morph_kernel, (bool, np.bool_)) or not isinstance(morph_kernel, Integral)
            or morph_kernel < 0 or (morph_kernel > 0 and morph_kernel % 2 == 0)):
        raise ValueError("morph_kernel must be zero or a positive odd integer")

    with np.errstate(over="ignore", invalid="ignore"):
        activity = np.sum(array, axis=0, dtype=np.float64)
    if not np.all(np.isfinite(activity)):
        raise ValueError("summing polarities overflowed float64")
    mask = (activity >= min_count).astype(np.uint8)

    import cv2

    if morph_kernel:
        kernel = np.ones((int(morph_kernel), int(morph_kernel)), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    proposals = []
    for component in range(1, count):
        x, y, width, height, area = map(int, stats[component])
        if area < min_area:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            total = float(np.sum(activity[y:y + height, x:x + width], dtype=np.float64))
        if not np.isfinite(total):
            raise ValueError("summing events in a box overflowed float64")
        density = total / (width * height)
        score = density / (density + 1)
        proposals.append((x, y, x + width, y + height, score))
    proposals.sort(key=lambda item: (item[1], item[0], item[3], item[2]))
    return {
        "boxes": np.asarray([item[:4] for item in proposals], dtype=np.float32).reshape(-1, 4),
        "scores": np.asarray([item[4] for item in proposals], dtype=np.float32),
        "labels": np.ones(len(proposals), dtype=np.int64),
    }
