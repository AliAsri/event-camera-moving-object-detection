"""SYNTHETIC_TEST_ONLY: isolated evaluation code extraction and notebook scope."""

import ast
from hashlib import sha256
import importlib.util
from pathlib import Path
import stat
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("validation_bundle", ROOT / "scripts/build_colab_validation_tools.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def extract(tmp_path, members, existing=None):
    archive = tmp_path / "code.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for key, raw in members:
            stream.writestr(key, raw)
    # Windows' ZIP writer normalizes backslashes; retain one in the fixture's
    # raw local and central filenames to exercise the cross-platform guard.
    for key, _ in members:
        if isinstance(key, str) and "\\" in key:
            archive.write_bytes(archive.read_bytes().replace(key.replace("\\", "/").encode(), key.encode()))
    project = tmp_path / "evaluation"
    if existing:
        for name, raw in existing.items():
            target = project / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    notebook = MODULE.make_notebook(sha256(archive.read_bytes()).hexdigest())
    source = "".join([c for c in notebook["cells"] if c["cell_type"] == "code"][1]["source"])
    runner = Mock()
    namespace = {"CODE_ZIP": archive, "PROJECT": project, "hashlib": __import__("hashlib"),
                 "zipfile": zipfile, "stat": stat, "subprocess": SimpleNamespace(run=runner),
                 "sys": SimpleNamespace(executable="SYNTHETIC_TEST_ONLY")}
    return source, namespace, runner, project


@pytest.mark.parametrize("existing", [None, {"scripts/evaluate.py": b"approved"}])
def test_isolated_code_reuse_preserves_identical_files(tmp_path, existing):
    source, ns, runner, project = extract(tmp_path, [("scripts/evaluate.py", b"approved")], existing)
    exec(source, ns)
    assert (project / "scripts/evaluate.py").read_bytes() == b"approved"
    assert runner.call_count == 1
    assert runner.call_args.args[0][1:4] == ["-m", "pip", "install"]


def test_existing_different_source_blocks_all_writes(tmp_path):
    source, ns, runner, project = extract(tmp_path, [("first.py", b"new"), ("old.py", b"approved")],
                                            {"old.py": b"modified"})
    with pytest.raises(FileExistsError):
        exec(source, ns)
    assert not (project / "first.py").exists()
    assert (project / "old.py").read_bytes() == b"modified"
    runner.assert_not_called()


@pytest.mark.parametrize("name", ["../outside.py", "/outside.py", "C:/outside.py", "bad\\source.py"])
def test_invalid_code_paths_rejected_before_extraction(tmp_path, name):
    source, ns, runner, project = extract(tmp_path, [("first.py", b"approved"), (name, b"bad")])
    with pytest.raises(ValueError):
        exec(source, ns)
    assert not (project / "first.py").exists()
    runner.assert_not_called()


def test_code_symlink_rejected(tmp_path):
    info = zipfile.ZipInfo("link.py")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    source, ns, runner, _ = extract(tmp_path, [(info, b"outside.py")])
    with pytest.raises(ValueError):
        exec(source, ns)
    runner.assert_not_called()


def test_wrong_code_archive_hash_rejected(tmp_path):
    source, ns, runner, project = extract(tmp_path, [("first.py", b"approved")])
    ns["CODE_ZIP"].write_bytes(b"modified")
    with pytest.raises(ValueError, match="diffère"):
        exec(source, ns)
    assert not project.exists()
    runner.assert_not_called()


def test_notebook_only_invokes_validation_and_has_clean_execution_state():
    notebook = MODULE.make_notebook("a" * 64)
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    text = "\n".join("".join(c["source"]) for c in code)
    assert "scripts/evaluate_controlled_validation.py" in text
    assert "--run-dir" in text and "--data-root" in text
    assert "train_detection.py" not in text and "--epochs" not in text
    assert "/content/pfe_detection_evaluation" in text
    for cell in code:
        ast.parse("".join(cell["source"]))
        assert cell["outputs"] == [] and cell["execution_count"] is None
