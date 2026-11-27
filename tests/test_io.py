"""SYNTHETIC_TEST_ONLY: HDF5 schema, clock and window checks."""

import importlib

import h5py
import numpy as np
import pytest

from pfe_events.io import load_rectify_map, read_dsec_window


def write_events(tmp_path, times=(0, 999, 1000, 1000, 1999, 2000, 2999),
                 offset=1_000_000, polarity=None, index=None, **compression):
    """Create a small uncompressed DSEC-shaped synthetic file."""
    path = tmp_path / "synthetic_events.h5"
    times = np.asarray(times)
    if index is None:
        duration_ms = int(times[-1]) // 1000 + 2 if len(times) else 1
        index = np.searchsorted(times, np.arange(duration_ms) * 1000)
    if polarity is None:
        polarity = np.arange(len(times)) % 2
    with h5py.File(path, "w") as handle:
        for key, values in {"t": times, "x": np.arange(len(times)),
                            "y": np.zeros(len(times), dtype=np.int16),
                            "p": polarity}.items():
            handle.create_dataset(f"events/{key}", data=values, **compression)
        handle["t_offset"] = offset
        handle["ms_to_idx"] = index
    return path


def read_fixture(path, start, end):
    return read_dsec_window(path, start, end, require_blosc=False)


def test_offset_once_and_duplicate_half_open_boundaries(tmp_path):
    path = write_events(tmp_path)
    result = read_fixture(path, 1_001_000, 1_002_000)
    np.testing.assert_array_equal(result["t"], [1_001_000, 1_001_000, 1_001_999])
    np.testing.assert_array_equal(result["x"], [2, 3, 4])
    assert result["t"].dtype == np.int64
    assert all(value.ndim == 1 for value in result.values())


@pytest.mark.parametrize("start,end,expected", [
    (0, 1_000_000, []),
    (-2000, -1000, []),
    (999_000, 1_000_001, [1_000_000]),
    (1_002_999, 1_003_000, [1_002_999]),
    (1_003_000, 2_000_000, []),
    (1_001_000, 1_001_000, []),
    (0, 2_000_000, [1_000_000, 1_000_999, 1_001_000, 1_001_000,
                    1_001_999, 1_002_000, 1_002_999]),
])
def test_empty_clipped_and_outside_windows(tmp_path, start, end, expected):
    path = write_events(tmp_path)
    np.testing.assert_array_equal(read_fixture(path, start, end)["t"], expected)


def test_truncated_ms_index_retains_last_partial_millisecond(tmp_path):
    path = write_events(tmp_path, times=(0, 900, 1000, 2200, 2900), index=[0, 2])
    np.testing.assert_array_equal(read_fixture(path, 1_002_000, 1_003_000)["t"],
                                  [1_002_200, 1_002_900])


def test_truncated_ms_index_checks_its_last_available_boundary(tmp_path):
    path = write_events(tmp_path, times=(0, 999, 1000, 1500, 2000, 2050, 2999), index=[0, 6])
    with pytest.raises(ValueError, match="ms_to_idx does not match timestamp"):
        read_fixture(path, 1_002_000, 1_002_500)


def test_empty_file(tmp_path):
    path = write_events(tmp_path, times=np.array([], dtype=np.int64))
    result = read_fixture(path, 0, 2_000_000)
    assert set(result) == {"x", "y", "t", "p"}
    assert all(value.shape == (0,) for value in result.values())


def test_raw_query_beyond_int64_does_not_round_timestamps(tmp_path):
    maximum = np.iinfo(np.int64).max
    path = write_events(tmp_path, times=np.array([0, maximum], dtype=np.int64),
                        offset=-1, index=[0])
    result = read_fixture(path, maximum - 2, maximum)
    np.testing.assert_array_equal(result["t"], [maximum - 1])


def test_small_window_does_not_read_all_event_timestamps(tmp_path, monkeypatch):
    path = write_events(tmp_path, times=np.arange(0, 100_000, 100))
    original = h5py.Dataset.__getitem__
    timestamp_reads = []

    def track_read(dataset, key, *args, **kwargs):
        if dataset.name == "/events/t" and isinstance(key, slice):
            timestamp_reads.append(key)
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track_read)
    result = read_fixture(path, 1_005_000, 1_006_000)
    assert len(result["t"]) == 10
    assert timestamp_reads
    assert all(key.start is not None and key.stop is not None
               and key.stop - key.start <= 10 for key in timestamp_reads)


@pytest.mark.parametrize("polarity", [[0, 1, 0], [-1, 1, -1]])
def test_raw_polarity_encoding_is_preserved(tmp_path, polarity):
    path = write_events(tmp_path, times=(0, 100, 200), polarity=polarity)
    np.testing.assert_array_equal(read_fixture(path, 1_000_000, 1_001_000)["p"],
                                  polarity)


@pytest.mark.parametrize("start,end", [(0.1, 100), (0, 100.0), (True, 2)])
def test_reject_noninteger_window_timestamps(tmp_path, start, end):
    path = write_events(tmp_path)
    with pytest.raises((TypeError, ValueError), match="integer"):
        read_fixture(path, start, end)


def test_reject_reversed_window(tmp_path):
    path = write_events(tmp_path)
    with pytest.raises(ValueError, match="start_us"):
        read_fixture(path, 100, 0)


@pytest.mark.parametrize("defect", ["missing", "length", "timestamp_dtype",
                                    "offset_dtype", "index_order", "index_range",
                                    "index_boundary", "timestamp_order"])
def test_invalid_hdf5_schema_and_order(tmp_path, defect):
    path = write_events(tmp_path)
    with h5py.File(path, "a") as handle:
        if defect == "missing":
            del handle["events/p"]
        elif defect == "length":
            del handle["events/x"]
            handle["events/x"] = [0]
        elif defect == "timestamp_dtype":
            del handle["events/t"]
            handle["events/t"] = np.arange(7, dtype=float)
        elif defect == "offset_dtype":
            del handle["t_offset"]
            handle["t_offset"] = 1_000_000.0
        elif defect == "index_order":
            handle["ms_to_idx"][...] = [0, 6, 5, 7]
        elif defect == "index_range":
            handle["ms_to_idx"][-1] = 100
        elif defect == "index_boundary":
            handle["ms_to_idx"][1] = 3
        elif defect == "timestamp_order":
            handle["events/t"][...] = [0, 999, 1000, 1500, 1400, 2000, 2999]
    with pytest.raises(ValueError):
        read_fixture(path, 1_001_000, 1_002_000)


def test_blosc_filter_unavailable_has_explicit_error(tmp_path, monkeypatch):
    path = write_events(tmp_path)
    real_import = importlib.import_module

    def missing_plugin(name, *args, **kwargs):
        if name == "hdf5plugin":
            raise ImportError("synthetic missing plugin")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("pfe_events.io.import_module", missing_plugin)
    monkeypatch.setattr(h5py.h5z, "filter_avail", lambda number: False)
    with pytest.raises(RuntimeError, match="32001"):
        read_dsec_window(path, 1_000_000, 1_001_000)


def test_blosc_zstd_roundtrip_when_plugin_available(tmp_path):
    plugin = pytest.importorskip("hdf5plugin")
    path = write_events(tmp_path, **plugin.Blosc(cname="zstd", clevel=3))
    result = read_dsec_window(path, 1_001_000, 1_002_000)
    np.testing.assert_array_equal(result["t"], [1_001_000, 1_001_000, 1_001_999])


def test_load_rectification_preserves_invalid_entries_for_masking(tmp_path):
    path = tmp_path / "synthetic_rectify_map.h5"
    rectification = np.zeros((4, 5, 2), dtype=np.float32)
    rectification[1, 2] = [np.nan, -1]
    with h5py.File(path, "w") as handle:
        handle["rectify_map"] = rectification
    result = load_rectify_map(path)
    np.testing.assert_array_equal(result, rectification)


def test_load_rectification_rejects_wrong_shape(tmp_path):
    path = tmp_path / "synthetic_bad_map.h5"
    with h5py.File(path, "w") as handle:
        handle["rectify_map"] = np.zeros((4, 5))
    with pytest.raises(ValueError, match="rectify_map"):
        load_rectify_map(path)
