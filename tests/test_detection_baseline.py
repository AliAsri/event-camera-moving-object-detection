"""SYNTHETIC_TEST_ONLY: active regions are not independent-motion labels."""

import numpy as np
import pytest

from pfe_events.detection_baseline import detect_active_regions


def test_known_components_combine_polarities_and_return_half_open_boxes():
    counts = np.zeros((2, 12, 16), dtype=np.float32)
    counts[0, 1:3, 2:5] = 2
    counts[1, 1:3, 2:5] = 1
    counts[0, 7:10, 10:14] = 5
    result = detect_active_regions(counts, min_count=3, min_area=2)
    np.testing.assert_array_equal(result["boxes"], [[2, 1, 5, 3], [10, 7, 14, 10]])
    np.testing.assert_allclose(result["scores"], [3 / 4, 5 / 6])
    np.testing.assert_array_equal(result["labels"], [1, 1])
    assert result["boxes"].dtype == result["scores"].dtype == np.float32
    assert result["labels"].dtype == np.int64


def test_last_native_pixel_has_box_maximum_640_480():
    counts = np.zeros((2, 480, 640), dtype=np.float32)
    counts[1, 479, 639] = 3
    result = detect_active_regions(counts, min_area=1)
    np.testing.assert_array_equal(result["boxes"], [[639, 479, 640, 480]])


def test_component_area_filter_uses_pixels_not_bounding_box_area():
    counts = np.zeros((2, 8, 8), dtype=np.float32)
    counts[0, 1, 1] = 3
    counts[0, 2, 2] = 3
    counts[0, 3, 3] = 3
    assert detect_active_regions(counts, min_area=4)["boxes"].shape == (0, 4)
    result = detect_active_regions(counts, min_area=3)
    np.testing.assert_array_equal(result["boxes"], [[1, 1, 4, 4]])
    # Eight-way connectivity merges the diagonal, but bbox density includes holes.
    assert result["scores"][0] == pytest.approx((9 / 9) / (9 / 9 + 1))


def test_closing_joins_regions_and_scores_original_counts():
    counts = np.zeros((2, 9, 12), dtype=np.float32)
    counts[0, 3:6, 3:5] = 4
    counts[0, 3:6, 6:8] = 4
    separate = detect_active_regions(counts, min_area=1)
    closed = detect_active_regions(counts, min_area=1, morph_kernel=3)
    assert len(separate["boxes"]) == 2
    np.testing.assert_array_equal(closed["boxes"], [[3, 3, 8, 6]])
    density = 48 / 15
    assert closed["scores"][0] == pytest.approx(density / (density + 1))


@pytest.mark.parametrize("min_count", [3, 4])
def test_threshold_includes_equality(min_count):
    counts = np.zeros((2, 5, 6), dtype=np.float32)
    counts[0, 2, 2] = 3
    result = detect_active_regions(counts, min_count=min_count, min_area=1)
    assert len(result["boxes"]) == int(min_count == 3)


def test_empty_detection_shapes_and_dtypes():
    result = detect_active_regions(np.zeros((2, 480, 640), dtype=np.float32))
    assert result["boxes"].shape == (0, 4)
    assert result["scores"].shape == result["labels"].shape == (0,)
    assert result["boxes"].dtype == result["scores"].dtype == np.float32
    assert result["labels"].dtype == np.int64


def test_score_is_monotonic_and_independent_of_other_regions():
    first = np.zeros((2, 8, 16), dtype=np.float32)
    first[0, 2:4, 2:4] = 3
    other = first.copy()
    other[0, 2:4, 10:12] = 100
    stronger = first * 2
    before = detect_active_regions(first, min_area=1)
    after = detect_active_regions(other, min_area=1)
    higher = detect_active_regions(stronger, min_area=1)
    assert before["scores"][0] == after["scores"][0]
    assert 0 < before["scores"][0] < higher["scores"][0] < 1
    np.testing.assert_array_equal(first[0, 2:4, 2:4], 3)


@pytest.mark.parametrize("counts", [
    np.zeros((12, 16)), np.zeros((3, 12, 16)), np.zeros((2, 0, 16)),
    np.full((2, 3, 4), -1), np.full((2, 3, 4), np.nan),
    np.full((2, 3, 4), np.inf), np.zeros((2, 3, 4), dtype=complex),
])
def test_invalid_count_arrays_rejected(counts):
    with pytest.raises(ValueError):
        detect_active_regions(counts)


@pytest.mark.parametrize("params", [
    {"min_count": 0}, {"min_count": -1}, {"min_count": np.inf},
    {"min_count": np.nan}, {"min_count": True}, {"min_count": "3"},
    {"min_area": 0}, {"min_area": -1}, {"min_area": 1.5}, {"min_area": True},
    {"morph_kernel": -1}, {"morph_kernel": 2}, {"morph_kernel": 1.5},
    {"morph_kernel": True},
])
def test_invalid_parameters_rejected(params):
    with pytest.raises(ValueError):
        detect_active_regions(np.zeros((2, 6, 8)), **params)
