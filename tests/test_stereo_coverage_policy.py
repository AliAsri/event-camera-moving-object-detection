"""SYNTHETIC_TEST_ONLY: distinguish missing-prediction policy from observed error."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def coverage():
    path = Path(__file__).resolve().parents[1] / "scripts/summarize_stereo_coverage.py"
    spec = importlib.util.spec_from_file_location("stereo_coverage_policy_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(index=1, **updates):
    return {"source_status": "SYNTHETIC_TEST_ONLY", "sequence": "a", "method": "sgbm",
            "window_us": 25000, "gt_index": index, "end_us": index * 100000,
            "pixel_count": 100, "gt_valid_count": 80, "pred_valid_count": 75,
            "intersection_count": 60, "gt_without_valid_pred_count": 20,
            "bad3_count": 6, **updates}


def test_pixel_weighting_and_separate_missing_failure(coverage):
    rows = [record(gt_valid_count=100, pred_valid_count=100, intersection_count=100,
                   gt_without_valid_pred_count=0, bad3_count=50),
            record(2, pixel_count=1000, gt_valid_count=900, pred_valid_count=90,
                   intersection_count=90, gt_without_valid_pred_count=810, bad3_count=0)]
    result = coverage.summarize_rows(rows)[0]
    assert result["conditional_3pe_pct"] == pytest.approx(100 * 50 / 190)
    assert result["custom_failure_gt_pct"] == 86
    assert result["pred_valid_on_gt_pct"] == 19
    assert result["official_dsec_metric"] is False
    assert result["policy"] == "CUSTOM_GT_MISSING_AS_FAILURE_3PX"


def test_no_prediction_means_undefined_observed_error_and_full_policy_failure(coverage):
    result = coverage.summarize_rows([record(pred_valid_count=0, intersection_count=0,
                                             gt_without_valid_pred_count=80, bad3_count=0)])[0]
    assert result["conditional_3pe_pct"] is None
    assert result["custom_failure_gt_pct"] == 100


def test_no_gt_remains_undefined_even_with_predictions(coverage):
    result = coverage.summarize_rows([record(gt_valid_count=0, intersection_count=0,
                                             gt_without_valid_pred_count=0, bad3_count=0)])[0]
    assert result["conditional_3pe_pct"] is None
    assert result["custom_failure_gt_pct"] is None
    assert result["pred_valid_on_gt_pct"] is None


@pytest.mark.parametrize("updates", [
    {"gt_valid_count": 101}, {"pred_valid_count": 101}, {"intersection_count": 76},
    {"gt_without_valid_pred_count": 19}, {"bad3_count": 61}, {"bad3_count": -1},
    {"bad3_count": "1.5"}, {"bad3_count": "nan"}, {"bad3_count": True},
    {"window_us": 0}, {"window_us": 25000.0}, {"gt_index": -1}, {"sequence": ""},
    {"gt_valid_count": 90, "pred_valid_count": 90, "intersection_count": 10,
     "gt_without_valid_pred_count": 80},
])
def test_inconsistent_or_noninteger_source_counts_are_rejected(coverage, updates):
    with pytest.raises(ValueError):
        coverage.summarize_rows([record(**updates)])


def test_empty_input_and_missing_columns_are_rejected(coverage):
    with pytest.raises(ValueError, match="No stereo records"):
        coverage.summarize_rows([])
    row = record()
    del row["bad3_count"]
    with pytest.raises(ValueError, match="Missing required column"):
        coverage.summarize_rows([row])


def test_duplicate_gt_cannot_double_count_one_window(coverage):
    with pytest.raises(ValueError, match="Duplicate"):
        coverage.summarize_rows([record(), record()])


def test_distinct_windows_remain_separate_with_matching_gt(coverage):
    result = coverage.summarize_rows([record(), record(window_us=50000, bad3_count=12)])
    assert [r["window_us"] for r in result] == [25000, 50000]
    assert [r["custom_failure_count"] for r in result] == [26, 32]


def test_gt_timestamp_mismatch_across_windows_is_rejected(coverage):
    with pytest.raises(ValueError, match="GT identity"):
        coverage.summarize_rows([record(), record(window_us=50000, end_us=99999)])


def test_report_keeps_null_and_refuses_existing_outputs(coverage, tmp_path):
    source, output, report_path = (tmp_path / name for name in ("input.csv", "out.csv", "out.json"))
    row = record(gt_valid_count=0, intersection_count=0, gt_without_valid_pred_count=0, bad3_count=0)
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    report = coverage.generate(source, output, report_path)
    assert json.loads(report_path.read_text())["rows"][0]["custom_failure_gt_pct"] is None
    assert report["no_new_sgbm_inference_or_training"]
    assert list(csv.DictReader(output.read_text().splitlines()))[0]["custom_failure_gt_pct"] == ""
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        coverage.generate(source, output, report_path)
    assert output.read_bytes() == original


def test_input_cannot_be_used_as_output(coverage, tmp_path):
    source = tmp_path / "input.csv"
    with pytest.raises(ValueError, match="distinct"):
        coverage.generate(source, source, tmp_path / "out.json")
