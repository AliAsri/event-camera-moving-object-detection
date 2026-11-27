"""SYNTHETIC_TEST_ONLY checks for the second stereo sequence tooling."""

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_safe_extract_refuses_traversal_and_overwrite(tmp_path):
    download = load("download_dsec_sequence")
    good = tmp_path / "good.zip"
    with ZipFile(good, "w") as archive:
        archive.writestr("events.h5", b"SYNTHETIC_TEST_ONLY")
    monkey_root = tmp_path
    download.ROOT = monkey_root
    out = download.safe_extract(good, tmp_path / "dest")
    assert out == [{"path": "dest/events.h5", "bytes": 19}]
    with pytest.raises(FileExistsError):
        download.safe_extract(good, tmp_path / "dest")
    bad = tmp_path / "bad.zip"
    with ZipFile(bad, "w") as archive:
        archive.writestr("../escape.txt", b"x")
    with pytest.raises(ValueError, match="Unsafe"):
        download.safe_extract(bad, tmp_path / "dest2")
    assert not (tmp_path / "escape.txt").exists()


def test_per_sequence_summary_rejects_mixed_sequences(tmp_path):
    compare = load("compare_stereo_sequences")
    path = tmp_path / "metrics.csv"
    header = "sequence,window_us," + ",".join(compare.COLUMNS) + "\n"
    values = ",".join("1" for _ in compare.COLUMNS)
    path.write_text(header + f"a,25000,{values}\n", encoding="utf-8")
    rows = compare.summary(path, "a")
    assert rows[0]["window_ms"] == 25 and rows[0]["sequence"] == "a"
    path.write_text(header + f"a,25000,{values}\nb,50000,{values}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        compare.summary(path, "a")
