"""SYNTHETIC_TEST_ONLY: preparation and retry behavior without CUDA or Drive."""

import builtins
import ast
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest


@pytest.fixture
def setup():
    path = Path(__file__).resolve().parents[1] / "scripts/colab_setup.py"
    spec = importlib.util.spec_from_file_location("pfe_colab_setup_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_invalid_member_is_removed_and_can_be_retried(setup, tmp_path):
    name, payload = "sequence/boxes.txt", b"1 2 3 4"
    data = tmp_path / "data"
    bundle = tmp_path / "inputs.zip"
    inventory = {"files": [{"path": name, "bytes": len(payload), "sha256": sha256(payload).hexdigest()}]}

    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(name, b"4 3 2 1")
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup.stage_data(bundle, data, inventory, reserve_bytes=0)
    assert not any(path.is_file() for path in data.rglob("*"))

    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(name, payload)
    assert setup.stage_data(bundle, data, inventory, reserve_bytes=0)["files"] == 1
    assert (data / name).read_bytes() == payload

    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(name, payload + b"\n")
    with pytest.raises(ValueError, match="ZIP member size"):
        setup.stage_data(bundle, data, inventory, reserve_bytes=0)
    assert (data / name).read_bytes() == payload


def test_failed_import_disables_a_previous_preflight(setup, tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for name in ("config.json", "checkpoint3.json"):
        (runtime / name).write_text('{"training_enabled": true, "gpu_resources_verified": true}')
    for name in ("configs/phase4_detection.json", "docs/CHECKPOINT_3.json"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("{}")

    original_import = builtins.__import__

    def fail_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("synthetic import failure")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch)
    monkeypatch.setattr(setup.sys, "path", setup.sys.path.copy())
    with pytest.raises(ImportError, match="synthetic import failure"):
        setup.prepare_runtime(tmp_path, None, None, None)
    for name in ("config.json", "checkpoint3.json"):
        gate = json.loads((runtime / name).read_text())
        assert gate == {"training_enabled": False, "gpu_resources_verified": False}


def test_second_trial_preflight_requires_explicit_student_approval(setup, tmp_path, monkeypatch):
    config = tmp_path / "configs/phase4_detection.json"
    approval = tmp_path / "docs/CHECKPOINT_3.json"
    for path, record in ((config, {"planned_training": {"second_trial": {"learning_rate": .001}}}),
                         (approval, {"training_enabled": True, "status": "APPROVED"})):
        path.parent.mkdir()
        path.write_text(json.dumps(record), encoding="utf-8")

    def refuse_stage(*args, **kwargs):
        pytest.fail("An unapproved trial must stop before staging data")

    monkeypatch.setattr(setup, "stage_data", refuse_stage)
    with pytest.raises(RuntimeError, match="Explicit student authorization"):
        setup.prepare_runtime(tmp_path, None, None, None, learning_rate=.001)
    runtime_approval = json.loads((tmp_path / "runtime/checkpoint3.json").read_text())
    assert runtime_approval["training_enabled"] is runtime_approval["gpu_resources_verified"] is False


def test_faster_rcnn_preflight_checks_trial_before_staging(setup, tmp_path, monkeypatch):
    from pfe_events import detection_training

    for name in ("configs/phase4_detection.json", "docs/CHECKPOINT_3.json"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text('{"training_enabled": true}', encoding="utf-8")

    def reject_unapproved_trial(config, approval, learning_rate):
        assert learning_rate == .001
        assert config["training_enabled"] is approval["training_enabled"] is False
        raise RuntimeError("synthetic Faster R-CNN approval refusal")

    def refuse_stage(*args, **kwargs):
        pytest.fail("An unapproved trial must stop before staging data")

    monkeypatch.setattr(detection_training, "require_fasterrcnn_trial", reject_unapproved_trial)
    monkeypatch.setattr(setup, "stage_data", refuse_stage)
    monkeypatch.setattr(setup.sys, "path", setup.sys.path.copy())
    with pytest.raises(RuntimeError, match="synthetic Faster R-CNN approval refusal"):
        setup.prepare_runtime(tmp_path, None, None, None,
                              model=detection_training.FASTER_RCNN, learning_rate=.001)
    runtime_approval = json.loads((tmp_path / "runtime/checkpoint3.json").read_text())
    assert runtime_approval["training_enabled"] is runtime_approval["gpu_resources_verified"] is False


def test_test_manifest_requires_explicit_staging_scope(setup, tmp_path):
    row = {"split": "test", **{key: f"sequence/{key}" for key in setup.PATH_KEYS}}
    portable = {"rows": [row]}
    destination = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="staging scope"):
        setup.rebase_manifest(portable, tmp_path / "data", destination)
    assert not destination.exists()
    result = setup.rebase_manifest(portable, tmp_path / "data", destination, allowed_splits=("test",))
    assert result["rows"][0]["split"] == "test"
    assert Path(result["rows"][0]["event_path"]).is_relative_to(tmp_path / "data")


@pytest.mark.parametrize("notebook_name", [
    "05_ssdlite_colab_train.ipynb", "06_ssdlite_colab_lr0p001.ipynb",
    "07_fasterrcnn_colab_lr0p005.ipynb", "08_fasterrcnn_colab_lr0p001.ipynb",
])
def test_notebook_missing_archive_invalidates_the_previous_runtime_gate(tmp_path, monkeypatch, notebook_name):
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / notebook_name
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(cell["source"] for cell in cells if cell["cell_type"] == "code"))
    tree = ast.parse(source)
    # Execute the real bootstrap with /content redirected to a synthetic tree.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/content"):
            node.value = str(tmp_path / "content") + node.value[len("/content"):]
    project = next(node.value.args[0].value for node in tree.body
                   if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PROJECT"
                                                          for target in node.targets))
    runtime = Path(project) / "runtime"
    runtime.mkdir(parents=True)
    for name in ("config.json", "checkpoint3.json"):
        (runtime / name).write_text('{"training_enabled": true}', encoding="utf-8")
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=SimpleNamespace(mount=lambda path: None)))
    with pytest.raises(FileNotFoundError, match="Drive"):
        exec(compile(tree, str(notebook), "exec"), {})
    assert not (runtime / "config.json").exists()
    assert not (runtime / "checkpoint3.json").exists()
