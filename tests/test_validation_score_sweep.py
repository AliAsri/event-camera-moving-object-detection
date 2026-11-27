"""SYNTHETIC_TEST_ONLY: validation scope, frozen provenance and threshold effects."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "validation_score_sweep", Path(__file__).resolve().parents[1] / "scripts/diagnose_validation_score_thresholds.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def inputs():
    sample = {"sequence": "a", "annotation_index": 1, "t_end_us": 10000,
              "boxes": [[0, 0, 10, 10]], "labels": [1]}
    representation = {"c_max": 12, "window_us": 10000, "tau_us": 10000}
    record = {"source_status": "SYNTHETIC_TEST_ONLY", "model": {"name": MODULE.MODEL},
              "checkpoint": {"sha256": "selected"}, "source_manifest_sha256": "manifest",
              "event_representation": representation, "test_evaluation": "NOT_RUN",
              "validation_examples": 1, "samples": [sample],
              "predictions": [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]],
                               "scores": [.2, .4], "labels": [1, 1]}]}
    selection = {"status": "FROZEN_ON_VALIDATION", "event_representation": representation,
                 "detectors": [{"model": MODULE.MODEL, "checkpoint_sha256": "selected", "score_threshold": .5}],
                 "selection": {"sequence": "a", "examples": 1}, "image_size": [480, 640],
                 "evaluation": {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253, 918]}}
    manifest = {"rows": [{**sample, "split": "validation"}]}
    return record, selection, manifest


def test_lower_score_recovers_small_object_with_false_positive_cost():
    record, selection, manifest = inputs()
    original = deepcopy((record, selection, manifest))
    rows = MODULE.sweep(record, selection, manifest, "manifest")
    assert [r["score_threshold"] for r in rows] == [.1, .2, .3, .4, .5]
    assert rows[0]["small_TP"] == 1 and rows[0]["small_recall"] == 1
    assert rows[0]["precision"] == .5 and rows[0]["FP"] == 1
    assert rows[-1]["small_TP"] == 0 and rows[-1]["recall"] == 0
    assert (record, selection, manifest) == original
    assert all(r["frozen_score_threshold"] == .5 and r["diagnostic_only"] for r in rows)


@pytest.mark.parametrize("change", [{"split": "test"}, {"test_evaluation": "RUN"},
                                   {"source_status": "DSEC_MOD_REAL_TEST"}])
def test_test_data_scope_is_refused(change):
    record, selection, manifest = inputs()
    record.update(change)
    with pytest.raises(ValueError, match="validation"):
        MODULE.sweep(record, selection, manifest, "manifest")


@pytest.mark.parametrize("change", [{"source_manifest_sha256": "other"},
                                   {"checkpoint": {"sha256": "other"}},
                                   {"model": {"name": "ssdlite320"}}])
def test_wrong_cache_provenance_is_refused(change):
    record, selection, manifest = inputs()
    record.update(change)
    with pytest.raises(ValueError, match="provenance"):
        MODULE.sweep(record, selection, manifest, "manifest")


def test_wrong_manifest_identity_is_refused():
    record, selection, manifest = inputs()
    manifest["rows"][0]["annotation_index"] = 2
    with pytest.raises(ValueError, match="identities"):
        MODULE.sweep(record, selection, manifest, "manifest")


def test_existing_output_is_preserved_before_any_cache_read(tmp_path):
    output = tmp_path / "existing.csv"
    output.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        MODULE.generate(tmp_path, tmp_path / "absent.json", output, tmp_path / "report.json")
    assert output.read_text() == "preserve"


def test_modified_cache_bytes_are_rejected_without_run_metadata(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        MODULE.read_verified_cache(tmp_path, cache)
