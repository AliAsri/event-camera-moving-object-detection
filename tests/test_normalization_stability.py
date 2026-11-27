"""Guard against fitting held-out data or changing normalization silently."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "normalization_stability", Path(__file__).resolve().parents[1] / "scripts/check_normalization_stability.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def inputs(tmp_path):
    manifest, reference = tmp_path / "manifest.json", tmp_path / "reference.json"
    manifest.write_text('{"source_status":"SYNTHETIC_TEST_ONLY"}', encoding="utf-8")
    baseline = {"manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "fit_split": "train",
                "samples_per_sequence_requested": 3, "c_max": 12, "percentile_method": "higher",
                "percentile": 99.5, "window_us": 10000, "fit_sequences": ["train_a"],
                "selected_samples": [{"split": "train"}] * 3}
    reference.write_text(json.dumps(baseline), encoding="utf-8")
    return manifest, reference, baseline


def test_sensitivity_keeps_reference_bytes_and_reports_changed_scale(tmp_path, monkeypatch):
    manifest, reference, baseline = inputs(tmp_path)
    original = (manifest.read_bytes(), reference.read_bytes())

    def fit(path, **kwargs):
        assert path == manifest
        assert kwargs == {"percentile": 99.5, "samples_per_sequence": 30, "window_us": 10000}
        return {**deepcopy(baseline), "source_status": "SYNTHETIC_TEST_ONLY", "c_max": 15,
                "selected_samples": [{"split": "train"}] * 30}

    monkeypatch.setattr(MODULE, "fit_c_max", fit)
    report = MODULE.check_stability(manifest, reference)
    assert report["relative_difference_pct"] == 25
    assert report["frozen_c_max"] == 12 and not report["same_empirical_percentile"]
    assert report["configuration_modified"] is False and report["held_out_events_used"] is False
    assert (manifest.read_bytes(), reference.read_bytes()) == original


@pytest.mark.parametrize("change", [{"fit_split": "validation"}, {"manifest_sha256": "other"},
                                   {"c_max": 0}, {"percentile_method": "linear"}])
def test_invalid_reference_is_refused_before_event_read(tmp_path, monkeypatch, change):
    manifest, reference, baseline = inputs(tmp_path)
    reference.write_text(json.dumps({**baseline, **change}), encoding="utf-8")
    monkeypatch.setattr(MODULE, "fit_c_max", lambda *a, **k: pytest.fail("Must not read events"))
    with pytest.raises(ValueError):
        MODULE.check_stability(manifest, reference)


@pytest.mark.parametrize("samples", [True, 0, 3, 3.5])
def test_requires_a_larger_integer_sample(tmp_path, samples):
    manifest, reference, _ = inputs(tmp_path)
    with pytest.raises(ValueError, match="more samples"):
        MODULE.check_stability(manifest, reference, samples_per_sequence=samples)


def test_population_drift_is_not_reported_as_stability(tmp_path, monkeypatch):
    manifest, reference, baseline = inputs(tmp_path)
    monkeypatch.setattr(MODULE, "fit_c_max", lambda *a, **k: {
        **baseline, "source_status": "SYNTHETIC_TEST_ONLY", "fit_sequences": ["test_b"]})
    with pytest.raises(ValueError, match="population"):
        MODULE.check_stability(manifest, reference)
