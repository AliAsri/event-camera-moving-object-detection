"""SYNTHETIC_TEST_ONLY: recovery preserves output directories and never trains."""

import ast
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("extension_recovery",
          Path(__file__).resolve().parents[1] / "scripts/build_colab_extension_recovery.py")
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


def recover(folder, resume=False):
    namespace = {"RUN_DIR": folder, "RESUME": resume}
    exec(MODULE.RECOVERY_CELL, namespace)
    return namespace


def test_existing_checkpoint_stays_in_same_directory_even_when_corrupt(tmp_path):
    folder = tmp_path / "outputs/run"
    folder.mkdir(parents=True)
    (folder / "last.pt").write_bytes(b"not silently discarded")
    (folder / "progress.json").write_bytes(b"preserve")
    before = {p.name:p.read_bytes() for p in folder.iterdir()}
    result = recover(folder)
    assert result["RESUME"] is True and result["RUN_DIR"] == folder
    assert {p.name:p.read_bytes() for p in folder.iterdir()} == before


def test_partial_initialization_gets_unique_sibling_without_filesystem_changes(tmp_path):
    folder = tmp_path / "outputs/run"
    folder.mkdir(parents=True)
    (folder / "progress.json").write_bytes(b"initialization failed")
    result = recover(folder)
    assert result["RESUME"] is False and result["RUN_DIR"].parent == folder.parent
    assert result["RUN_DIR"].name.startswith("run_retry_")
    assert not result["RUN_DIR"].exists()
    assert (folder / "progress.json").read_bytes() == b"initialization failed"
    assert result["RUN_NAME"] == result["RUN_DIR"].name


@pytest.mark.parametrize("mode", ["absent", "empty", "gitignore"])
def test_clean_output_is_idempotent(tmp_path, mode):
    folder = tmp_path / "outputs/run"
    if mode != "absent": folder.mkdir(parents=True)
    if mode == "gitignore": (folder / ".gitignore").write_text("*\n")
    result = recover(folder)
    assert result["RUN_DIR"] == folder and result["RESUME"] is False


def test_explicit_resume_missing_checkpoint_does_not_restart(tmp_path):
    with pytest.raises(FileNotFoundError, match="Reprise demandée"):
        recover(tmp_path / "outputs/missing", resume=True)
    assert not (tmp_path / "outputs").exists()


def test_recovery_cell_does_not_call_training_or_file_mutations():
    tree = ast.parse(MODULE.RECOVERY_CELL)
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not any(any(token in call for token in ("subprocess", "unlink", "rename", "replace", "write", "mkdir", "torch")) for call in calls)
    nb = MODULE.recovered_notebook()
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any("RUN_NAME = 'fasterrcnn_seed42_lr0p001_extension15'" in s for s in sources)
    assert next(i for i,s in enumerate(sources) if "last_checkpoint = RUN_DIR" in s) < next(i for i,s in enumerate(sources) if "command = [sys.executable" in s)
