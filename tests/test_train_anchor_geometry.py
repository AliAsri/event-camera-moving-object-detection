"""SYNTHETIC_TEST_ONLY: geometric coverage never substitutes for learned recall."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("train_anchor_geometry",
          Path(__file__).resolve().parents[1] / "scripts/analyze_train_anchor_geometry.py")
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


def test_native_iou_chunking_and_empty_gt():
    anchors = [[0, 0, 10, 10], [10, 10, 30, 30]]
    boxes = [[0, 0, 10, 10], [12, 12, 22, 22], [100, 100, 110, 110]]
    a = MODULE.best_anchor_ious(anchors, boxes, chunk=1)
    b = MODULE.best_anchor_ious(anchors, boxes, chunk=128)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, [1, .25, 0])
    assert MODULE.best_anchor_ious(anchors, []).shape == (0,)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_held_out_annotations_are_refused(split):
    with pytest.raises(ValueError, match="train"):
        MODULE.train_boxes([{"split": split}])


def test_declared_anchors_preserve_native_grid_and_head_cardinality():
    architecture = {"feature_shapes": [[15, 20], [15, 20], [8, 10]],
                    "anchor_aspect_ratios": [[.5, 1, 2]]*3}
    original = MODULE.anchors_for_trace(architecture, [[32, 64, 128, 256, 512]]*3)
    small = MODULE.anchors_for_trace(architecture, [[8, 16, 32, 64, 128]]*3)
    assert original.shape == small.shape == (10200, 4)
    with pytest.raises(ValueError, match="15-anchors"):
        MODULE.anchors_for_trace(architecture, [[8, 16]]*3)


def test_degenerate_geometry_is_not_given_fake_coverage():
    with pytest.raises(ValueError):
        MODULE.best_anchor_ious([[0, 0, 0, 10]], [[0, 0, 1, 1]])
