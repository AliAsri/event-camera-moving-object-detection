"""SYNTHETIC_TEST_ONLY: shared clock and distinct camera maps end to end."""

import h5py
import numpy as np

from pfe_events.pipeline import stereo_event_frames


def stereo_files(tmp_path):
    offset = 7_000_000_000
    yy, xx = np.mgrid[:3, :4]
    paths = {}
    for side in ("left", "right"):
        event_path = tmp_path / f"{side}_events.h5"
        map_path = tmp_path / f"{side}_map.h5"
        times = [0, 1000, 1500, 1999, 2000] if side == "left" else [0, 500, 1000, 1499, 1500]
        xs = [0, 1, 1, 2, 3] if side == "left" else [0, 0, 0, 1, 2]
        ys = np.full(5, 1 if side == "left" else 0, dtype=np.int16)
        polarity = [0, 1, 0, 1, 0] if side == "left" else [-1, 1, -1, 1, -1]
        index = np.searchsorted(times, np.arange(4) * 1000)
        with h5py.File(event_path, "w") as handle:
            for key, values in {"t": times, "x": xs, "y": ys, "p": polarity}.items():
                handle[f"events/{key}"] = values
            handle["ms_to_idx"] = index
            handle["t_offset"] = offset + (500 if side == "right" else 0)
        mapping = np.stack((xx, yy), axis=-1).astype(np.float32)
        if side == "right":
            mapping += 1
        with h5py.File(map_path, "w") as handle:
            handle["rectify_map"] = mapping
        paths[f"{side}_events_path"] = event_path
        paths[f"{side}_map_path"] = map_path
    return paths, offset


def test_stereo_offsets_and_distinct_maps_share_one_global_window(tmp_path):
    paths, offset = stereo_files(tmp_path)
    result = stereo_event_frames(
        **paths, start_us=offset + 1000, end_us=offset + 2000,
        c_max=2, tau_us=1000, image_size=(3, 4), require_blosc=False,
    )
    for side in ("left", "right"):
        events = result[side]["events"]
        np.testing.assert_array_equal(events["t"], offset + np.array([1000, 1500, 1999]))
        np.testing.assert_array_equal(events["x"], [1, 1, 2])
        np.testing.assert_array_equal(events["y"], [1, 1, 1])
        assert result[side]["frame"].shape == (3, 3, 4)
        assert result[side]["rectification"]["kept_count"] == 3
        np.testing.assert_allclose(result[side]["frame"][:2, 1, 1], [0.5, 0.5])
        np.testing.assert_allclose(result[side]["frame"][2, 1, 2], np.exp(-1 / 1000))
    np.testing.assert_array_equal(result["left"]["frame"], result["right"]["frame"])


def test_stereo_empty_window_returns_zero_frames(tmp_path):
    paths, offset = stereo_files(tmp_path)
    result = stereo_event_frames(
        **paths, start_us=offset - 2000, end_us=offset - 1000,
        image_size=(3, 4), require_blosc=False,
    )
    for side in ("left", "right"):
        assert result[side]["events"]["t"].size == 0
        assert np.count_nonzero(result[side]["frame"]) == 0
