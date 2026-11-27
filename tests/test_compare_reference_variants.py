"""SYNTHETIC_TEST_ONLY checks for the reference/variant comparison helpers."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_reference_variants", ROOT / "scripts/compare_reference_variants.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SAMPLE = {"sequence": "s", "annotation_index": 1, "t_end_us": 10, "split": "validation",
          "boxes": [[10.0, 10.0, 50.0, 50.0]], "labels": [1]}


def test_ground_truth_must_be_identical():
    module.same_ground_truth([SAMPLE], [dict(SAMPLE)])
    with pytest.raises(ValueError):
        module.same_ground_truth([SAMPLE], [{**SAMPLE, "boxes": [[0.0, 0.0, 5.0, 5.0]]}])


def test_metric_row_rejects_exports_that_differ_from_reaggregation():
    predictions = [{"boxes": [[10.0, 10.0, 50.0, 50.0]], "scores": [.9], "labels": [1]}]
    recorded = module.evaluate_detection(predictions, [SAMPLE], **module.PROTOCOL)
    row = module.metric_row("m", predictions, [SAMPLE], recorded)
    assert row["TP"] == 1 and row["AP50"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        module.metric_row("m", predictions, [SAMPLE], {**recorded, "TP": 0})


def test_seed_dispersion_uses_sample_standard_deviation_in_percent():
    rows = [(42, {"precision": .5, "recall": .2, "F1": .3, "AP50": .18}),
            (7, {"precision": .4, "recall": .2, "F1": .3, "AP50": .16})]
    out = module.seed_dispersion(rows)
    assert out["seeds"] == "7 42" and out["runs"] == 2
    assert out["AP50_mean_pct"] == pytest.approx(17.0)
    assert out["AP50_std_pct"] == pytest.approx(2 ** .5)
    assert out["precision_min_pct"] == pytest.approx(40.0) and out["recall_std_pct"] == pytest.approx(0.0)


def test_ssdlite_family_uses_its_reference_threshold_and_dated_variants(tmp_path):
    import copy
    saved = (module.REFERENCE, module.VARIANTS, module.HISTORICAL_CURVES, module.SAME_PROTOCOL_GAP, dict(module.PROTOCOL))
    try:
        audit = tmp_path / "results/metrics/ssdlite_seed7_training_20261123/audit.json"
        audit.parent.mkdir(parents=True)
        audit.write_text("{}")
        module.configure("ssdlite", tmp_path)
        assert module.REFERENCE["trial"] == "ssdlite_reference" and module.PROTOCOL["score_threshold"] == .2
        assert module.VARIANTS["ssdlite_seed7"]["validation"].endswith("ssdlite_seed7_validation_20261123")
        assert "DATE" in module.VARIANTS["ssdlite_seed123"]["audit"]  # not received yet: skipped by compare()
        assert module.SAME_PROTOCOL_GAP is None
        with pytest.raises(ValueError):
            module.configure("yolo", tmp_path)
    finally:
        module.REFERENCE, module.VARIANTS, module.HISTORICAL_CURVES, module.SAME_PROTOCOL_GAP = saved[:4]
        module.PROTOCOL.clear(); module.PROTOCOL.update(saved[4])
