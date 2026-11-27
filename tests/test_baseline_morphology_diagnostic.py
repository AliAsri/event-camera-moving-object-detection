"""SYNTHETIC_TEST_ONLY: guard the validation-only morphology diagnostic."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("morphology_diagnostic",
            Path(__file__).resolve().parents[1] / "scripts/diagnose_baseline_morphology.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("split", ["train", "test"])
def test_non_validation_is_refused_before_event_access(split):
    with pytest.raises(ValueError, match="validation"):
        MODULE.collect_predictions([{"split": split}])


def test_duplicate_samples_are_refused_before_event_access():
    row = {"split": "validation", "sequence": "synthetic", "annotation_index": 1}
    with pytest.raises(ValueError, match="Duplicate"):
        MODULE.collect_predictions([row, row])


def test_changed_frozen_config_is_refused(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"baseline": {"morph_kernel": 5}}))
    with pytest.raises(ValueError, match="configuration"):
        MODULE.verify_selection(path, tmp_path / "unread_manifest.json")


def test_existing_output_is_not_overwritten(tmp_path):
    original = tmp_path / "original.txt"
    original.write_text("keep")
    with pytest.raises(FileExistsError):
        MODULE.run(tmp_path / "missing_manifest", tmp_path / "missing_config", tmp_path)
    assert original.read_text() == "keep"


def test_all_candidates_use_same_images_and_no_new_selection():
    predictions = {values: [{"boxes": [[0, 0, 10, 10]], "scores": [.95]}] for values in MODULE.GRID}
    targets = [{"boxes": [[0, 0, 10, 10]]}]
    config = {"baseline": {"min_count": 3, "min_area": 40, "morph_kernel": 0, "score_threshold": .9},
              "evaluation": {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253, 918]},
              "image_size": [480, 640]}
    result = MODULE.evaluate_grid(predictions, targets, config)
    assert len(result) == 18 and sum(row["frozen_reference"] for row in result) == 1
    assert all(row["TP"] == 1 and not row["new_selection"] for row in result)
    predictions[(3, 20, 0)] = []
    with pytest.raises(ValueError, match="same validation"):
        MODULE.evaluate_grid(predictions, targets, config)


def test_incomplete_grid_is_not_summarized():
    with pytest.raises(ValueError, match="grid"):
        MODULE.evaluate_grid({}, [], {"baseline": {"min_count": 3, "min_area": 40, "morph_kernel": 0},
                                      "evaluation": {}})
