"""SYNTHETIC_TEST_ONLY: reject changed identities, counts and inherited history."""

from copy import deepcopy
import csv
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("extension_results_verifier", ROOT / "scripts/verify_extension_results.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def canonical():
    return [{"split": split, "sequence": "synthetic", "annotation_index": i + 1, "t_end_us": 1000 + i}
            for split, count in (("train", 2), ("validation", 1)) for i in range(count)]


def counts():
    return [{**row, "sample_index": row["annotation_index"] - 1, "window_us": 10000,
             "raw_event_count": 10, "rectified_event_count": 8} for row in canonical()]


@pytest.mark.parametrize("change", ["missing", "duplicate", "timestamp", "window", "negative", "excess_rectified"])
def test_event_counts_reject_silent_changes(change):
    rows = counts()
    if change == "missing": rows.pop()
    elif change == "duplicate": rows[-1] = dict(rows[0])
    elif change == "timestamp": rows[0]["t_end_us"] += 1
    elif change == "window": rows[0]["window_us"] = 20000
    elif change == "negative": rows[0]["raw_event_count"] = -1
    else: rows[0]["rectified_event_count"] = 11
    with pytest.raises(ValueError):
        MODULE.check_event_counts(rows, canonical())


def test_gt_check_rejects_reordered_or_changed_box_population():
    samples = [{**r, "boxes": [[0, 0, 2, 2]], "labels": [1]} for r in canonical()]
    MODULE.same_gt(samples, deepcopy(samples))
    wrong = deepcopy(samples); wrong[0]["boxes"][0][2] = 3
    with pytest.raises(ValueError): MODULE.same_gt(samples, wrong)
    with pytest.raises(ValueError): MODULE.same_gt(samples, [samples[1], samples[0], samples[2]])


def test_undefined_metric_is_not_silently_replaced_with_zero():
    MODULE.compare_numbers("", None, "undefined")
    with pytest.raises(ValueError): MODULE.compare_numbers(0, None, "undefined")
    with pytest.raises(ValueError): MODULE.compare_numbers(float("nan"), .2, "finite")


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode()


@pytest.fixture
def lineage_case(tmp_path, monkeypatch):
    run = tmp_path / "run"; run.mkdir()
    epochs = [{"epoch": i, "validation_AP50": i / 100} for i in range(1, 16)]
    parent_data = {name: b"SYNTHETIC_TEST_ONLY" for name in ("last.pt", "best.pt", "run_metadata.json", "run_config.json")}
    parent_data["epochs.csv"] = table(epochs[:5])
    parent = tmp_path / "parent.zip"
    with ZipFile(parent, "w") as archive:
        for name, raw in parent_data.items(): archive.writestr("parent/" + name, raw)
    monkeypatch.setattr(MODULE, "PARENT_ARCHIVE_SHA", MODULE.digest(parent))
    portable = json.dumps({"rows": canonical()}).encode()
    monkeypatch.setattr(MODULE, "PORTABLE_SHA", sha256(portable).hexdigest())
    code = tmp_path / "deliverables/priority_corrections_20261115/controlled_detection"
    code.mkdir(parents=True)
    with ZipFile(code / "pfe_controlled_detection_colab.zip", "w") as archive:
        archive.writestr("portable_manifest.json", portable)
    (run / "run_config.json").write_bytes(b"{}")
    metadata = {"settings": {"fixture": "SYNTHETIC_TEST_ONLY"}, "versions": {}, "test_evaluation": "NOT_RUN",
                "config_sha256": MODULE.digest(run / "run_config.json"), "manifest_sha256": "SYNTHETIC_TEST_ONLY",
                "extension_lineage": {"source_run": "parent", "source_file_sha256": {name: sha256(raw).hexdigest() for name, raw in parent_data.items()}}}
    payload = {k: metadata[k] for k in ("settings", "config_sha256", "manifest_sha256", "versions")}
    metadata["run_signature"] = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    (run / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run / "epochs.csv").write_bytes(table(epochs))
    for name in ("event_counts_session_01.csv", "event_counts_session_02.csv"):
        (run / name).write_bytes(table(counts()))
    audit = {"status": "PASS_COMPLETED_EXTENSION_CHECKPOINT_AUDIT", "archive_sha256": MODULE.NEW_ARCHIVE_SHA,
             "file_sha256": {p.name: MODULE.digest(p) for p in run.iterdir()}, "run_signature": metadata["run_signature"],
             "selected_epoch": 15, "best_validation_AP50": .15}
    return tmp_path, run, audit, parent


def test_synthetic_parent_history_and_counts_are_verified_without_loading_weights(lineage_case):
    root, run, audit, parent = lineage_case
    _, epochs, event_stats, _ = MODULE.verify_training(root, run, audit, parent)
    assert len(epochs) == 15
    assert event_stats["event_counts_session_01.csv"]["populations"] == {"train": 2, "validation": 1}


def test_consistently_rehashed_import_cannot_change_inherited_epoch(lineage_case):
    root, run, audit, parent = lineage_case
    rows = MODULE.csv_rows(run / "epochs.csv"); rows[0]["validation_AP50"] = .001
    (run / "epochs.csv").write_bytes(table(rows))
    audit["file_sha256"]["epochs.csv"] = MODULE.digest(run / "epochs.csv")
    with pytest.raises(ValueError, match="Inherited"):
        MODULE.verify_training(root, run, audit, parent)


def test_modified_parent_archive_is_rejected_even_when_import_unchanged(lineage_case):
    root, run, audit, parent = lineage_case
    with ZipFile(parent, "a") as archive: archive.writestr("unexpected", b"changed")
    with pytest.raises(ValueError, match="Parent archive SHA"):
        MODULE.verify_training(root, run, audit, parent)


def test_existing_comparison_is_preserved_before_reading_any_inputs(tmp_path):
    output = tmp_path / "comparison"; output.mkdir()
    original = output / "metrics.csv"; original.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        MODULE.run_verification(tmp_path, tmp_path / "absent", tmp_path / "absent", output, tmp_path / "absent")
    assert original.read_bytes() == b"preserve"
