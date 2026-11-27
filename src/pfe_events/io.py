"""Read DSEC HDF5 events in global microseconds without full event scans."""

from collections import OrderedDict
from importlib import import_module
from numbers import Integral
import os
from pathlib import Path

import h5py
import numpy as np


def _load_plugins(require_blosc: bool) -> None:
    """Register hdf5plugin if installed and check the DSEC Blosc decoder."""
    plugin_error = None
    try:
        import_module("hdf5plugin")
    except (ImportError, OSError) as error:
        plugin_error = error
    available = h5py.h5z.filter_avail(32001)
    if available:
        available = bool(h5py.h5z.get_filter_info(32001)
                         & h5py.h5z.FILTER_CONFIG_DECODE_ENABLED)
    if require_blosc and not available:
        raise RuntimeError(
            "DSEC requires the HDF5 Blosc decoder (filter 32001, ZSTD codec). "
            "Install/import hdf5plugin or configure blosc-hdf5-plugin before "
            "opening the file. require_blosc=False is for uncompressed fixtures."
        ) from plugin_error


def _integer_time(value: int, name: str) -> int:
    """Require explicit integer microseconds fitting signed int64."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be integer microseconds, not {type(value).__name__}")
    value = int(value)
    if not np.iinfo(np.int64).min <= value <= np.iinfo(np.int64).max:
        raise ValueError(f"{name} must fit int64 integer microseconds")
    return value


def _schema(handle: h5py.File):
    """Validate small metadata; leave event datasets on disk."""
    required = [f"events/{key}" for key in ("x", "y", "t", "p")]
    required += ["ms_to_idx", "t_offset"]
    for key in required:
        if key not in handle or not isinstance(handle[key], h5py.Dataset):
            raise ValueError(f"DSEC schema requires dataset {key}")
    datasets = {key: handle[f"events/{key}"] for key in ("x", "y", "t", "p")}
    lengths = set()
    for key, dataset in datasets.items():
        if dataset.ndim != 1:
            raise ValueError(f"events/{key} must be one-dimensional")
        if dataset.dtype.kind not in ("biu" if key == "p" else "iu"):
            raise ValueError(f"events/{key} must contain integers")
        lengths.add(len(dataset))
    if len(lengths) != 1:
        raise ValueError("events/x, y, t and p must have the same length")
    offset_dataset = handle["t_offset"]
    if offset_dataset.shape != () or offset_dataset.dtype.kind not in "iu":
        raise ValueError("t_offset must be a scalar integer in microseconds")
    offset = _integer_time(offset_dataset[()], "t_offset")
    index_dataset = handle["ms_to_idx"]
    if index_dataset.ndim != 1 or index_dataset.dtype.kind not in "iu":
        raise ValueError("ms_to_idx must be a one-dimensional integer array")
    index = np.asarray(index_dataset)
    count = len(datasets["t"])
    if (index.size == 0 and count) or (index.size and (
            index[0] != 0 or np.any(index < 0) or np.any(index > count)
            or np.any(index[1:] < index[:-1]))):
        raise ValueError("ms_to_idx must start at zero and be sorted within event bounds")
    return datasets, index.astype(np.int64), offset


def _indexed_bound(milliseconds, index, times, *, upper):
    """Read one coarse bound, allowing a truncated final millisecond index."""
    if milliseconds >= len(index):
        if upper:
            return len(times)
        milliseconds = len(index) - 1
    if milliseconds <= 0:
        return 0
    bound = int(index[milliseconds])
    threshold = milliseconds * 1000
    if ((bound and int(times[bound - 1]) >= threshold)
            or (bound < len(times) and int(times[bound]) < threshold)):
        raise ValueError("ms_to_idx does not match timestamp millisecond boundaries")
    return bound


def read_dsec_window(
    path: str | Path, start_us: int, end_us: int, *, require_blosc: bool = True
) -> dict[str, np.ndarray]:
    """Read raw coordinates/polarity in the global half-open interval [start,end).

    Both bounds and returned ``t`` use global integer microseconds. Subtract
    ``t_offset`` from the query once; add it once to returned raw timestamps.
    ``ms_to_idx`` limits disk reads before exact ``searchsorted`` refinement.
    Out-of-range intervals are clipped; equal bounds return empty arrays.
    A truncated final index falls back to reading the remaining timestamp tail.
    Only the selected coarse timestamp slice is checked for ordering, rather
    than scanning an entire multi-GB event stream. Raw ``p`` is preserved.
    ``require_blosc=False`` is intended for uncompressed synthetic fixtures.
    """
    start_us = _integer_time(start_us, "start_us")
    end_us = _integer_time(end_us, "end_us")
    if start_us > end_us:
        raise ValueError("start_us must be less than or equal to end_us")
    _load_plugins(require_blosc)
    with h5py.File(path, "r") as handle:
        datasets, index, offset = _schema(handle)
        return _read_window(datasets, index, offset, start_us, end_us)


def _read_window(datasets, index, offset, start_us, end_us):
    """Apply the same exact window selection to reopened or retained handles."""
    empty = {key: np.empty(0, dtype=np.int64 if key == "t" else dataset.dtype)
             for key, dataset in datasets.items()}
    if start_us == end_us or len(datasets["t"]) == 0:
        return empty
    raw_start, raw_end = start_us - offset, end_us - offset
    if raw_end <= 0:
        return empty
    times = datasets["t"]
    first, last = int(times[0]), int(times[-1])
    if first < 0 or last < first or last > np.iinfo(np.int64).max:
        raise ValueError("events/t must be nonnegative ordered int64 microseconds")
    if raw_start > last or raw_end <= first:
        return empty
    lower_ms = max(raw_start, 0) // 1000
    upper_ms = (raw_end + 999) // 1000
    lower = _indexed_bound(lower_ms, index, times, upper=False)
    upper = _indexed_bound(upper_ms, index, times, upper=True)
    raw_times = np.asarray(times[lower:upper])
    if (np.any(raw_times < 0)
            or np.any(raw_times > np.iinfo(np.int64).max)
            or np.any(raw_times[1:] < raw_times[:-1])):
        raise ValueError("events/t coarse slice must contain ordered int64 microseconds")
    raw_times = raw_times.astype(np.int64, copy=False)
    begin = int(np.searchsorted(raw_times, max(raw_start, 0), side="left"))
    stop = (len(raw_times) if raw_end > last
            else int(np.searchsorted(raw_times, raw_end, side="left")))
    selected = raw_times[begin:stop]
    if selected.size and (
            int(selected[0]) + offset < np.iinfo(np.int64).min
            or int(selected[-1]) + offset > np.iinfo(np.int64).max):
        raise ValueError("global event timestamps overflow int64 microseconds")
    result = {key: np.asarray(dataset[lower + begin:lower + stop])
              for key, dataset in datasets.items() if key != "t"}
    result["t"] = selected + np.int64(offset)
    return result


def load_rectify_map(path: str | Path) -> np.ndarray:
    """Load an H×W×2 map; preserve invalid entries for later validity masking."""
    _load_plugins(require_blosc=False)
    with h5py.File(path, "r") as handle:
        if "rectify_map" not in handle or not isinstance(handle["rectify_map"], h5py.Dataset):
            raise ValueError("DSEC rectification file requires dataset rectify_map")
        dataset = handle["rectify_map"]
        if (dataset.ndim != 3 or dataset.shape[-1] != 2
                or min(dataset.shape[:2]) < 1 or dataset.dtype.kind not in "iuf"):
            raise ValueError("rectify_map must be a numeric array of shape (height, width, 2)")
        return np.asarray(dataset, dtype=np.float32)


class DsecReaderCache:
    """Opt-in bounded read-only file/map reuse for immutable dataset inputs.

    Each process opens its own HDF5 handles lazily. Pickling keeps only options,
    and a PID change discards inherited resources before any read. There is no
    global cache or event-window cache. Call close(), or use a context manager;
    least-recently-used eviction also closes event files immediately. A cache
    is for one thread in one worker, not concurrent access from multiple threads.
    Cached schemas/maps assume files remain unchanged for this cache's lifetime.
    """

    def __init__(self, max_event_files=2, max_rectify_maps=2, *, require_blosc=True):
        for name, value in (("max_event_files", max_event_files), ("max_rectify_maps", max_rectify_maps)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(require_blosc, bool):
            raise ValueError("require_blosc must be a boolean")
        self.max_event_files = int(max_event_files)
        self.max_rectify_maps = int(max_rectify_maps)
        self.require_blosc = require_blosc
        self._pid = os.getpid()
        self._events, self._maps = OrderedDict(), OrderedDict()
        self.closed = False

    def _release(self):
        for handle, *_ in self._events.values():
            handle.close()
        self._events.clear()
        self._maps.clear()

    def _check_process(self):
        if self.closed:
            raise RuntimeError("DsecReaderCache is closed")
        current = os.getpid()
        if self._pid != current:
            self._release()
            self._pid = current

    def read_window(self, path, start_us, end_us):
        """Read the same global half-open interval as read_dsec_window()."""
        start_us = _integer_time(start_us, "start_us")
        end_us = _integer_time(end_us, "end_us")
        if start_us > end_us:
            raise ValueError("start_us must be less than or equal to end_us")
        self._check_process()
        key = str(Path(path).resolve())
        if key not in self._events:
            _load_plugins(self.require_blosc)
            if len(self._events) >= self.max_event_files:
                _, previous = self._events.popitem(last=False)
                previous[0].close()
            handle = h5py.File(key, "r")
            try:
                schema = _schema(handle)
            except BaseException:
                handle.close()
                raise
            self._events[key] = (handle, *schema)
        self._events.move_to_end(key)
        _, datasets, index, offset = self._events[key]
        return _read_window(datasets, index, offset, start_us, end_us)

    def load_map(self, path):
        """Return a retained read-only map, bounded independently of handles."""
        self._check_process()
        key = str(Path(path).resolve())
        if key not in self._maps:
            mapping = load_rectify_map(key)
            mapping.setflags(write=False)
            if len(self._maps) >= self.max_rectify_maps:
                self._maps.popitem(last=False)
            self._maps[key] = mapping
        self._maps.move_to_end(key)
        return self._maps[key]

    def close(self):
        """Idempotently release resources; a closed cache cannot be reused."""
        self._release()
        self.closed = True

    def __enter__(self):
        self._check_process()
        return self

    def __exit__(self, *_):
        self.close()

    def __getstate__(self):
        return {"max_event_files": self.max_event_files, "max_rectify_maps": self.max_rectify_maps,
                "require_blosc": self.require_blosc, "closed": self.closed}

    def __setstate__(self, state):
        self.__init__(state["max_event_files"], state["max_rectify_maps"],
                      require_blosc=state["require_blosc"])
        self.closed = state["closed"]

    def __del__(self):
        try:
            self._release()
        except (AttributeError, OSError, RuntimeError):
            pass


def load_disparity_timeline(sequence: str | Path):
    """Check global GT/image timestamps and the exact PNG-to-image association.

    Keep one-row files one-dimensional after validation, require integer
    microseconds without float coercion, and reject repeated or invalid IDs.
    This small metadata check is shared by the real-frame and stereo runners.
    """
    sequence = Path(sequence)
    paths = sorted((sequence / "disparity/event").glob("*.png"))
    tables = [np.loadtxt(sequence / relative, dtype=np.int64, ndmin=2, converters=int)
              for relative in ("disparity/timestamps.txt", "images/timestamps.txt")]
    for table in tables:
        if not len(table) or table.shape[1] != 1 or np.any(table[1:, 0] <= table[:-1, 0]):
            raise ValueError("Disparity and image timestamp files must each contain one strictly increasing column.")
    timestamps, image_times = [table[:, 0] for table in tables]
    png_ids = np.asarray([int(path.stem) for path in paths], dtype=np.int64)
    if (len(paths) != len(timestamps) or len(set(png_ids)) != len(png_ids)
            or np.any(png_ids < 0) or np.any(png_ids >= len(image_times))
            or not np.array_equal(timestamps, image_times[png_ids])):
        raise ValueError("GT PNG IDs and global timestamps do not agree.")
    return paths, timestamps, image_times, png_ids
