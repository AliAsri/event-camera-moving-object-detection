"""SYNTHETIC_TEST_ONLY: archive import cannot overwrite or escape its destination."""

import importlib.util
from pathlib import Path
import stat
import sys
from zipfile import ZipFile, ZipInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("audit_controlled_archive_test", ROOT / "scripts/audit_controlled_results.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def archive(tmp_path, prefix="run", *, symlink=False):
    path = tmp_path / "run.zip"
    with ZipFile(path, "w") as output:
        for name in MODULE.REQUIRED:
            key = f"{prefix}/{name}"
            if symlink and name == "best.pt":
                info = ZipInfo(key)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                output.writestr(info, b"outside")
            else:
                output.writestr(key, b"SYNTHETIC_TEST_ONLY")
    return path


def test_imports_regular_members_without_deserializing(tmp_path):
    source = archive(tmp_path)
    run = MODULE.import_archive(source, tmp_path / "imported")
    assert {p.name for p in run.iterdir()} == MODULE.REQUIRED
    assert (run / "best.pt").read_bytes() == b"SYNTHETIC_TEST_ONLY"


def test_existing_destination_preserved(tmp_path):
    source = archive(tmp_path)
    destination = tmp_path / "imported"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        MODULE.import_archive(source, destination)
    assert list(destination.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"preserve"


def test_parent_traversal_rejected_before_creating_destination(tmp_path):
    source = archive(tmp_path, "..")
    destination = tmp_path / "imported"
    with pytest.raises(ValueError):
        MODULE.import_archive(source, destination)
    assert not destination.exists()
    assert not (tmp_path / "best.pt").exists()


def test_symlink_rejected_before_writing_any_member(tmp_path):
    source = archive(tmp_path, symlink=True)
    destination = tmp_path / "imported"
    with pytest.raises(ValueError):
        MODULE.import_archive(source, destination)
    assert not destination.exists()
