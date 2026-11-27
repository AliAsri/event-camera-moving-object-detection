"""SYNTHETIC_TEST_ONLY: Phase-2 timeline and preflight reject invalid requests."""

import json

import numpy as np
import pytest

from pfe_events import real_frames
from pfe_events.io import load_disparity_timeline


def fixture_timeline(tmp_path, gt="1000\n", images="1000\n", png_ids=(0,)):
    sequence = tmp_path / "data/DSEC/train/synthetic"
    (sequence / "disparity/event").mkdir(parents=True)
    (sequence / "images").mkdir()
    (sequence / "disparity/timestamps.txt").write_text(gt, encoding="utf-8")
    (sequence / "images/timestamps.txt").write_text(images, encoding="utf-8")
    for index in png_ids:
        (sequence / f"disparity/event/{index:06d}.png").touch()
    config = {"sequence": "synthetic", "disparity_timestamp_index": 0,
              "windows_us": [25], "preview_window_us": 25, "c_max": 5, "tau_us": 100,
              "image_height": 480, "image_width": 640}
    (tmp_path / "configs").mkdir()
    return sequence, config


def write_config(tmp_path, config):
    (tmp_path / "configs/phase2_real.json").write_text(json.dumps(config), encoding="utf-8")


def test_single_row_timeline_stays_one_dimensional(tmp_path):
    sequence, _ = fixture_timeline(tmp_path)
    paths, times, images, ids = load_disparity_timeline(sequence)
    assert paths == [sequence / "disparity/event/000000.png"]
    for values, expected in ((times, [1000]), (images, [1000]), (ids, [0])):
        np.testing.assert_array_equal(values, expected)
        assert values.ndim == 1 and values.dtype == np.int64


def test_real_frames_accepts_single_gt_and_uses_global_window(tmp_path, monkeypatch):
    _, config = fixture_timeline(tmp_path)
    write_config(tmp_path, config)
    calls = []

    class StopBeforeInference(Exception):
        pass

    def inspect_window(**kwargs):
        calls.append(kwargs)
        raise StopBeforeInference

    monkeypatch.setattr(real_frames, "stereo_event_frames", inspect_window)
    with pytest.raises(StopBeforeInference):
        real_frames.run_real_frames(tmp_path)
    assert len(calls) == 1
    assert calls[0]["start_us"] == 975 and calls[0]["end_us"] == 1000
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(("gt", "images", "ids"), [
    ("1000 1001\n", "1000\n1001\n", (0, 1)),
    ("1000\n1000\n", "1000\n1000\n", (0, 1)),
    ("1000\n", "1000\n", (-1,)),
    ("1000\n", "1000\n", (1,)),
    ("1001\n", "1000\n", (0,)),
    ("1000.5\n", "1000\n", (0,)),
])
def test_real_frames_rejects_invalid_timeline_before_event_reads(tmp_path, monkeypatch, gt, images, ids):
    _, config = fixture_timeline(tmp_path, gt, images, ids)
    write_config(tmp_path, config)
    monkeypatch.setattr(real_frames, "stereo_event_frames", lambda **kwargs: pytest.fail("Invalid timeline read events"))
    with pytest.raises(ValueError):
        real_frames.run_real_frames(tmp_path)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("disparity_timestamp_index", -1), ("disparity_timestamp_index", True),
    ("disparity_timestamp_index", 1), ("disparity_timestamp_index", 0.0),
    ("windows_us", []), ("windows_us", [25, 25]), ("windows_us", [True]),
    ("windows_us", [0]), ("preview_window_us", 50), ("preview_window_us", 25.0),
])
def test_real_frames_rejects_invalid_preview_before_event_reads(tmp_path, monkeypatch, field, value):
    _, config = fixture_timeline(tmp_path)
    config[field] = value
    write_config(tmp_path, config)
    monkeypatch.setattr(real_frames, "stereo_event_frames", lambda **kwargs: pytest.fail("Invalid configuration read events"))
    with pytest.raises(ValueError):
        real_frames.run_real_frames(tmp_path)
    assert not (tmp_path / "results").exists()


def test_timeline_rejects_duplicate_numeric_png_ids(tmp_path):
    sequence, _ = fixture_timeline(tmp_path, "1000\n1001\n", "1000\n1001\n", (0,))
    (sequence / "disparity/event/0.png").touch()
    with pytest.raises(ValueError, match="GT PNG IDs"):
        load_disparity_timeline(sequence)
