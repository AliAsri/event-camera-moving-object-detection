"""SYNTHETIC_TEST_ONLY: manifest splits must match the dataset inventory."""

import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture
def builder():
    path = Path(__file__).resolve().parents[1] / "scripts/build_mod_manifest.py"
    spec = importlib.util.spec_from_file_location("pfe_build_mod_manifest_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inventory():
    return [
        {"sequence": "a", "directory_split": "official_train_directory"},
        {"sequence": "b", "directory_split": "official_train_directory"},
        {"sequence": "c", "directory_split": "official_test_directory"},
    ]


def test_training_inventory_can_supply_validation(builder, inventory):
    config = {"train_sequences": ["a"], "validation_sequences": ["b"], "test_sequences": ["c"]}
    assert builder._sequence_partitions(config, inventory) == {"a": "train", "b": "validation", "c": "test"}


@pytest.mark.parametrize("train,validation,test,error", [
    (["a", "b"], ["b"], ["c"], "only once"),
    (["a", "a"], ["b"], ["c"], "only once"),
    (["a"], [], ["c"], "same sequences"),
    (["a", "extra"], ["b"], ["c"], "same sequences"),
    (["c"], ["b"], ["a"], "official dataset directories"),
    (["a"], ["c"], ["b"], "official dataset directories"),
])
def test_reject_inconsistent_partitions(builder, inventory, train, validation, test, error):
    config = {"train_sequences": train, "validation_sequences": validation, "test_sequences": test}
    with pytest.raises(ValueError, match=error):
        builder._sequence_partitions(config, inventory)


def test_reject_duplicate_inventory_sequence(builder, inventory):
    config = {"train_sequences": ["a"], "validation_sequences": ["b"], "test_sequences": ["c"]}
    with pytest.raises(ValueError, match="inventory contains duplicate"):
        builder._sequence_partitions(config, inventory + inventory[:1])


@pytest.fixture
def reference(tmp_path):
    folder = tmp_path / "data/DSEC/alignment_reference/seq"
    folder.mkdir(parents=True)
    timestamps, exposures, calibration = b"1000\n2000\n", b"950,1050\n1950,2050\n", b"intrinsics: {}\n"
    (folder / "timestamps.txt").write_bytes(timestamps)
    (folder / "exposure_timestamps_left.txt").write_bytes(exposures)
    (folder / "cam_to_cam.yaml").write_bytes(calibration)
    with ZipFile(folder / "calibration.zip", "w") as archive:
        archive.writestr("calibration/cam_to_cam.yaml", calibration)

    report = tmp_path / "results/reports/dsec_rgb_reference_seq.json"
    report.parent.mkdir(parents=True)
    metadata = []
    for name in ("timestamps.txt", "exposure_timestamps_left.txt", "calibration.zip"):
        path = folder / name
        metadata.append({"local_file": path.relative_to(tmp_path).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()})
    report.write_text(json.dumps({"sequence": "seq", "metadata": metadata}), encoding="utf-8")
    return folder, report, (timestamps, exposures, calibration)


def test_load_verified_reference_returns_checked_bytes(builder, tmp_path, reference):
    assert builder.load_verified_reference(tmp_path, "seq") == reference[2]


@pytest.mark.parametrize("name", ["timestamps.txt", "exposure_timestamps_left.txt", "calibration.zip", "cam_to_cam.yaml"])
def test_reject_changed_reference_data(builder, tmp_path, reference, name):
    folder, _, _ = reference
    path = folder / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        builder.load_verified_reference(tmp_path, "seq")


def test_reject_missing_reference_fingerprint(builder, tmp_path, reference):
    _, report, _ = reference
    report.write_text(json.dumps({"sequence": "seq", "metadata": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*timestamps"):
        builder.load_verified_reference(tmp_path, "seq")
