"""SYNTHETIC_TEST_ONLY: verified manifests and train-only event normalization."""

import json
from hashlib import sha256

import h5py
import numpy as np
import pytest
import torch

from pfe_events.mod_data import ModFrameDataset, fit_c_max, load_mod_boxes


def synthetic_manifest(tmp_path):
    """Create native-size event/maps with a distinct global offset per sequence."""
    rows = []
    yy, xx = np.indices((480, 640))
    mapping = np.stack((xx, yy), axis=-1).astype(np.float32)
    for sequence, split, offset, multiplicities in (
        ("train_a", "train", 5_000_000_000, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
        ("val_b", "validation", 8_000_000_000, (500,)),
        ("test_c", "test", 9_000_000_000, (900,)),
    ):
        folder = tmp_path / sequence
        folder.mkdir()
        event_path, map_path = folder / "events.h5", folder / "rectify_map.h5"
        times = np.concatenate([np.full(count, (index+1)*20000-1, dtype=np.int64)
                                for index, count in enumerate(multiplicities)])
        with h5py.File(event_path, "w") as handle:
            handle["events/t"] = times
            handle["events/x"] = np.ones(len(times), dtype=np.uint16)
            handle["events/y"] = np.full(len(times), 2, dtype=np.uint16)
            handle["events/p"] = np.ones(len(times), dtype=np.uint8)
            handle["t_offset"] = np.int64(offset)
            handle["ms_to_idx"] = np.searchsorted(times, np.arange(0, int(times[-1])//1000+2)*1000)
        with h5py.File(map_path, "w") as handle:
            handle["rectify_map"] = mapping
        for index in range(len(multiplicities)):
            annotation_path = folder / f"{index+1:06d}.txt"
            annotation_path.write_text("0 1 3 4\n", encoding="utf-8")
            rgb_path = folder / f"{index+1:06d}.png"
            rgb_path.write_bytes(b"not_read_by_event_dataset")
            rows.append({
                "sequence": sequence, "split": split, "annotation_index": index+1,
                "annotation_path": str(annotation_path.resolve()),
                "event_path": str(event_path.resolve()), "rectify_map_path": str(map_path.resolve()),
                "rgb_path": str(rgb_path.resolve()), "original_image_index": index+7,
                "t_end_us": offset+(index+1)*20000,
                "temporal_verified": True, "coordinates_verified": True,
                "coordinate_frame": "event_left_rectified",
            })
    path = tmp_path / "manifest.json"
    write_manifest(path, rows)
    return path, rows


def write_manifest(path, rows):
    path.write_text(json.dumps({"source_status": "SYNTHETIC_TEST_ONLY", "rows": rows}), encoding="utf-8")


@pytest.mark.parametrize("text,expected", [
    ("", np.empty((0, 4))), (" \n\t\n", np.empty((0, 4))),
    ("1 2 3 4\n", [[1, 2, 3, 4]]),
    ("0.5 1.5 2.5 4.5\n\n10 20 640 480\n", [[.5, 1.5, 2.5, 4.5], [10, 20, 640, 480]]),
])
def test_box_loader_preserves_float_xyxy_and_explicit_empty_shape(tmp_path, text, expected):
    path = tmp_path / "boxes.txt"
    path.write_text(text, encoding="utf-8")
    boxes = load_mod_boxes(path)
    assert boxes.dtype == np.float32 and boxes.ndim == 2 and boxes.shape[1] == 4
    np.testing.assert_array_equal(boxes, expected)


@pytest.mark.parametrize("text", [
    "1 2 3", "1 2 3 4 5", "1 2 three 4", "1 2 nan 4", "1 2 inf 4",
    "3 2 1 4", "1 2 3 2", "True 0 1 2", "0 0 1e100 4",
])
def test_box_loader_rejects_malformed_nonfinite_or_degenerate_rows(tmp_path, text):
    path = tmp_path / "boxes.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_mod_boxes(path)


def test_dataset_is_lazy_and_obeys_global_clock_fixed_scale_and_target_shapes(tmp_path, monkeypatch):
    path, rows = synthetic_manifest(tmp_path)
    import pfe_events.mod_data as module
    original = module.read_dsec_window
    calls = []

    def tracked(file_path, start, end):
        calls.append((str(file_path), start, end))
        return original(file_path, start, end)

    monkeypatch.setattr(module, "read_dsec_window", tracked)
    dataset = ModFrameDataset(path, "train", c_max=5)
    assert len(dataset) == 10 and not calls
    image, target = dataset[4]
    assert calls == [(rows[4]["event_path"], rows[4]["t_end_us"]-10000, rows[4]["t_end_us"])]
    assert image.dtype == torch.float32 and image.shape == (3, 480, 640)
    assert image[0, 2, 1] == 1 and image[1].sum() == 0
    assert image[2, 2, 1] == pytest.approx(np.exp(-1/10000))
    torch.testing.assert_close(target["boxes"], torch.tensor([[0., 1., 3., 4.]]))
    assert target["labels"].dtype == torch.int64 and target["labels"].tolist() == [1]
    assert 0 <= image.min() and image.max() <= 1


def test_dataset_keeps_empty_annotations_and_valid_zero_event_windows(tmp_path):
    path, rows = synthetic_manifest(tmp_path)
    rows = [rows[0]]
    rows[0]["t_end_us"] -= 10000  # Inside the recording, before its first active window.
    annotation_path = tmp_path / "train_a/000001.txt"
    annotation_path.write_text("", encoding="utf-8")
    write_manifest(path, rows)
    image, target = ModFrameDataset(path, "train", c_max=5)[0]
    assert torch.count_nonzero(image) == 0
    assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)


@pytest.mark.parametrize("field,value", [
    ("temporal_verified", False), ("temporal_verified", 1),
    ("coordinates_verified", False), ("coordinate_frame", "event_left_raw"),
    ("t_end_us", 5_000_020_000.0), ("t_end_us", True),
    ("t_end_us", 2**63), ("original_image_index", -1),
])
def test_dataset_rejects_unverified_coordinates_and_invalid_timestamps(tmp_path, field, value):
    path, rows = synthetic_manifest(tmp_path)
    rows[0][field] = value
    write_manifest(path, rows)
    with pytest.raises(ValueError):
        ModFrameDataset(path, "train", c_max=5)


def test_missing_verification_flag_is_rejected(tmp_path):
    path, rows = synthetic_manifest(tmp_path)
    del rows[0]["temporal_verified"]
    write_manifest(path, rows)
    with pytest.raises(ValueError):
        ModFrameDataset(path, "train", c_max=5)


@pytest.mark.parametrize("field", ["annotation_path", "event_path", "rectify_map_path", "rgb_path"])
def test_dataset_rejects_missing_files(tmp_path, field):
    path, rows = synthetic_manifest(tmp_path)
    rows[0][field] = str((tmp_path / "missing").resolve())
    write_manifest(path, rows)
    with pytest.raises(FileNotFoundError):
        ModFrameDataset(path, "train", c_max=5)


def test_dataset_rejects_relative_paths(tmp_path):
    path, rows = synthetic_manifest(tmp_path)
    rows[0]["annotation_path"] = "relative.txt"
    write_manifest(path, rows)
    with pytest.raises(ValueError, match="absolute"):
        ModFrameDataset(path, "train", c_max=5)


@pytest.mark.parametrize("defect", ["duplicate", "sequence_leak", "bad_index"])
def test_manifest_rejects_duplicate_ids_and_sequence_split_leakage(tmp_path, defect):
    path, rows = synthetic_manifest(tmp_path)
    if defect == "duplicate":
        rows.append(dict(rows[0]))
    elif defect == "sequence_leak":
        rows[0]["split"] = "validation"
    else:
        rows[0]["annotation_index"] = True
    write_manifest(path, rows)
    with pytest.raises(ValueError):
        ModFrameDataset(path, "train", c_max=5)


def test_fit_cmax_uses_only_deterministic_train_samples_and_records_provenance(tmp_path, monkeypatch):
    path, rows = synthetic_manifest(tmp_path)
    # Held-out paths and flags must never be inspected by the train-only fit.
    for row in rows:
        if row["split"] != "train":
            row["event_path"] = str((tmp_path / "never_read.h5").resolve())
            row["temporal_verified"] = False
    write_manifest(path, list(reversed(rows)))
    import pfe_events.mod_data as module
    original = module.read_dsec_window
    calls = []

    def tracked(file_path, start, end):
        calls.append(str(file_path))
        return original(file_path, start, end)

    monkeypatch.setattr(module, "read_dsec_window", tracked)
    report = fit_c_max(path)
    assert report["c_max"] == 9  # Selected frame indices 0,4,8: counts 1,5,9.
    assert [row["annotation_index"] for row in report["selected_samples"]] == [1, 5, 9]
    assert report["fit_split"] == "train" and report["percentile_method"] == "higher"
    assert report["source_status"] == "SYNTHETIC_TEST_ONLY"
    assert report["manifest_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(calls) == 3 and all("train_a" in call for call in calls)
    assert report["nonzero_count_samples"] == 3


def test_fit_pools_polarities_after_rectification(tmp_path):
    path, rows = synthetic_manifest(tmp_path)
    rows = [rows[0]]
    with h5py.File(rows[0]["event_path"], "a") as handle:
        for key in ("x", "y", "p", "t"):
            del handle[f"events/{key}"]
        handle["events/t"] = np.array([19999]*9, dtype=np.int64)
        handle["events/x"] = np.array([1]*2+[2]*3+[3]*4, dtype=np.uint16)
        handle["events/y"] = np.zeros(9, dtype=np.uint16)
        handle["events/p"] = np.array([1]*2+[0]*3+[1]*4, dtype=np.uint8)
        del handle["ms_to_idx"]
        handle["ms_to_idx"] = np.searchsorted([19999]*9, np.arange(22)*1000)
    with h5py.File(rows[0]["rectify_map_path"], "a") as handle:
        handle["rectify_map"][0, 3] = [-1, 0]  # Drop four events before fitting.
    write_manifest(path, rows)
    report = fit_c_max(path, percentile=50)
    assert report["c_max"] == 3  # Both positive count2 and negative count3 are pooled.
    assert report["nonzero_count_samples"] == 2
    assert report["selected_samples"][0]["rectification"]["dropped_count"] == 4


def test_fit_empty_activity_refuses_to_invent_a_scale(tmp_path):
    path, rows = synthetic_manifest(tmp_path)
    rows = [rows[0]]
    rows[0]["t_end_us"] -= 10000
    write_manifest(path, rows)
    with pytest.raises(ValueError, match="nonzero"):
        fit_c_max(path)


@pytest.mark.parametrize("kwargs", [
    {"percentile": 0}, {"percentile": 101}, {"percentile": np.nan},
    {"samples_per_sequence": 0}, {"samples_per_sequence": True},
    {"window_us": 0}, {"window_us": 10000.0},
])
def test_fit_rejects_invalid_sampling_configuration(tmp_path, kwargs):
    path, _ = synthetic_manifest(tmp_path)
    with pytest.raises(ValueError):
        fit_c_max(path, **kwargs)


@pytest.mark.parametrize("c_max", [None, 0, np.inf, True])
def test_dataset_requires_an_explicit_valid_fixed_scale(tmp_path, c_max):
    path, _ = synthetic_manifest(tmp_path)
    with pytest.raises(ValueError):
        ModFrameDataset(path, "train", c_max=c_max)


def test_empty_split_and_train_absence_are_explicit(tmp_path):
    path = tmp_path / "empty.json"
    write_manifest(path, [])
    assert len(ModFrameDataset(path, "validation", c_max=5)) == 0
    with pytest.raises(ValueError, match="train"):
        fit_c_max(path)
