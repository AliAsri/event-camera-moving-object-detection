"""SYNTHETIC_TEST_ONLY: export tiny code fixtures without packing real data."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock
import zipfile

import pytest


@pytest.fixture
def exporter(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/build_colab_bundle.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("pfe_training_bundle_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "project"
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "OUTPUT", root / "deliverables/ssdlite_colab")
    monkeypatch.setattr(module, "FASTER_RCNN_OUTPUT", root / "deliverables/fasterrcnn_colab")
    return module


def prepare_tiny_sources(exporter):
    files = [f"src/pfe_events/{name}.py" for name in
             ("__init__", "detection_data", "detection_metrics", "detection_models", "detection_training",
              "mod_data", "io", "rectification", "representations")]
    files += ["configs/phase4_detection.json", "scripts/colab_setup.py", "scripts/train_detection.py",
              "results/reports/dsec_mod_train_normalization.json", "results/reports/dsec_mod_train_area_bins.json",
              "requirements-colab-ssdlite.txt", "docs/COLAB_SSDLITE.md", "docs/COLAB_SSDLITE_TRIAL02.md",
              "docs/COLAB_FASTER_RCNN.md"]
    files += [f"notebooks/{name}" for name in
              (exporter.NOTEBOOK, "06_ssdlite_colab_lr0p001.ipynb", *exporter.FASTER_RCNN_NOTEBOOKS)]
    for name in files:
        path = exporter.ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SYNTHETIC_TEST_ONLY\n", encoding="utf-8")
    (exporter.ROOT / "docs/CHECKPOINT_3.json").write_text(
        json.dumps({"status": "APPROVED", "training_enabled": False}), encoding="utf-8")
    weights = exporter.ROOT / "cache/tiny.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"SYNTHETIC_TEST_ONLY_NOT_MODEL_WEIGHTS")
    (exporter.ROOT / "results/reports/phase4_pretrained_model_checks.json").write_text(json.dumps({
        "backbone": {"cache_file": "cache/tiny.pth", "sha256": sha256(weights.read_bytes()).hexdigest()}}), encoding="utf-8")


@pytest.mark.parametrize("mode,archive_name", [
    ({}, "pfe_ssdlite_colab.zip"),
    ({"trial2": True}, "pfe_ssdlite_colab_trial02.zip"),
    ({"fasterrcnn": True}, "pfe_fasterrcnn_colab.zip"),
])
def test_code_output_override_preserves_historical_exports(exporter, tmp_path, mode, archive_name):
    prepare_tiny_sources(exporter)
    originals = []
    for folder in (exporter.OUTPUT, exporter.FASTER_RCNN_OUTPUT):
        folder.mkdir(parents=True)
        path = folder / archive_name
        path.write_bytes(b"historical export, must not change")
        originals.append(path)
    portable = {"source_status": "SYNTHETIC_TEST_ONLY", "rows": []}
    inventory = {"source_status": "SYNTHETIC_TEST_ONLY", "files": []}
    output = tmp_path / "audited/code"
    destination = exporter.build_code(portable, inventory, output=output, **mode)
    assert destination == output / archive_name
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("portable_manifest.json")) == portable
        assert json.loads(archive.read("data_files_manifest.json")) == inventory
        assert archive.read("scripts/train_detection.py") == (exporter.ROOT / "scripts/train_detection.py").read_bytes()
    assert all(path.read_bytes() == b"historical export, must not change" for path in originals)
    assert not list(output.glob("*.partial"))


def test_code_only_reuses_inputs_without_repacking_data(exporter, tmp_path, monkeypatch):
    records = ({"rows": []}, {"files": []})
    reuse, build = Mock(return_value=records), Mock()
    monkeypatch.setattr(exporter, "reuse_trainval_inputs", reuse)
    monkeypatch.setattr(exporter, "build_code", build)
    monkeypatch.setattr(exporter, "portable_inputs", Mock(side_effect=AssertionError("must not inspect real data")))
    monkeypatch.setattr(exporter, "build_data", Mock(side_effect=AssertionError("must not repack data")))
    output = tmp_path / "audited"
    exporter.main(["--code-only", "--output-dir", str(output)])
    reuse.assert_called_once_with()
    build.assert_called_once_with(*records, trial2=False, fasterrcnn=False, output=output)


@pytest.mark.parametrize("extra", [["--output-dir", "unused"], ["--code-only"]])
def test_data_only_rejects_code_export_options_before_any_work(exporter, monkeypatch, extra):
    build = Mock()
    monkeypatch.setattr(exporter, "portable_inputs", build)
    with pytest.raises(SystemExit) as error:
        exporter.main(["--data-only", *extra])
    assert error.value.code == 2
    build.assert_not_called()
