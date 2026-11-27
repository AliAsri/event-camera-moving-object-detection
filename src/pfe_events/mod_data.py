"""Lazy event-frame samples from explicitly verified DSEC-MOD manifests."""

from hashlib import sha256
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .detection_data import make_target
from .io import DsecReaderCache, load_rectify_map, read_dsec_window
from .rectification import rectify_events
from .representations import event_counts, event_frame


def _positive_integer(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value <= 0):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_scalar(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive scalar")
    return float(value)


def load_mod_boxes(annotation_path):
    """Read exactly four numeric xyxy columns into an (N,4) float32 NumPy array.

    Blank files/lines contain no boxes. Nonfinite values, malformed columns,
    reversed or zero-size boxes are rejected. Coordinates are not resized or
    clipped here; make_target performs native-image clipping in the Dataset.
    No label, track ID, frame index or timestamp is inferred from these rows.
    """
    rows = []
    for line_number, line in enumerate(Path(annotation_path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"MOD boxes require four xyxy columns at line {line_number}")
        try:
            rows.append([float(field) for field in fields])
        except ValueError as error:
            raise ValueError(f"MOD box coordinates must be numeric at line {line_number}") from error
    values = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    if (not np.isfinite(values).all()
            or np.any(np.abs(values) > np.finfo(np.float32).max)):
        raise ValueError("MOD box coordinates must be finite and fit float32")
    values = values.astype(np.float32)
    if np.any(values[:, 2:] <= values[:, :2]):
        raise ValueError("MOD xyxy boxes must have positive width and height")
    return values


def _manifest_split(manifest_path, split, *, require_rgb=True):
    """Validate manifest identities globally, then files/verification for one split.

    Held-out file paths and verification flags are not inspected during a train
    fit. Checking identities/split metadata still prevents sequence leakage.
    Event and image contents remain on disk; this function reads only JSON and
    checks file existence for the selected split.
    """
    allowed_splits = ("train", "validation", "test")
    if not isinstance(require_rgb, bool):
        raise ValueError("require_rgb must be a boolean")
    if split not in allowed_splits:
        raise ValueError(f"split must be one of {allowed_splits}")
    path = Path(manifest_path).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("rows"), list):
        raise ValueError("manifest must be an object containing a rows list")
    identities, sequence_splits, selected = set(), {}, []
    for row in manifest["rows"]:
        if not isinstance(row, dict):
            raise ValueError("each manifest row must be an object")
        sequence, row_split = row.get("sequence"), row.get("split")
        if not isinstance(sequence, str) or not sequence or sequence != sequence.strip():
            raise ValueError("manifest sequence must be a nonempty explicit name")
        if row_split not in allowed_splits:
            raise ValueError("each manifest row needs a train, validation or test split")
        annotation_index = _positive_integer(row.get("annotation_index"), "annotation_index")
        identity = (sequence, annotation_index)
        if identity in identities:
            raise ValueError(f"duplicate manifest annotation identity: {identity}")
        identities.add(identity)
        if sequence in sequence_splits and sequence_splits[sequence] != row_split:
            raise ValueError(f"sequence must belong to a single split: {sequence}")
        sequence_splits[sequence] = row_split
        if row_split != split:
            continue
        if row.get("temporal_verified") is not True or row.get("coordinates_verified") is not True:
            raise ValueError(f"temporal_verified and coordinates_verified must be true: {identity}")
        if row.get("coordinate_frame") != "event_left_rectified":
            raise ValueError(f"MOD boxes require coordinate_frame=event_left_rectified: {identity}")
        end = row.get("t_end_us")
        if (isinstance(end, (bool, np.bool_)) or not isinstance(end, Integral)
                or not np.iinfo(np.int64).min <= end <= np.iinfo(np.int64).max):
            raise ValueError(f"t_end_us must be global int64 integer microseconds: {identity}")
        image_index = row.get("original_image_index")
        if (isinstance(image_index, (bool, np.bool_)) or not isinstance(image_index, Integral)
                or image_index < 0):
            raise ValueError(f"original_image_index must be an explicit nonnegative integer: {identity}")
        for name in ("annotation_path", "event_path", "rectify_map_path", "rgb_path"):
            value = row.get(name)
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError(f"{name} must be an absolute file path: {identity}")
            if (name != "rgb_path" or require_rgb) and not Path(value).is_file():
                raise FileNotFoundError(f"Missing {name}: {value}")
        selected.append(dict(row))
    selected.sort(key=lambda row: (row["sequence"], row["annotation_index"]))
    return selected, {
        "manifest_path": str(path), "manifest_sha256": sha256(raw).hexdigest(),
        "source_status": manifest.get("source_status", "MANIFEST_INPUTS_UNSPECIFIED"),
    }


def _rectified_window(row, window_us, *, reader=None):
    end = int(row["t_end_us"])
    raw = (read_dsec_window(row["event_path"], end-window_us, end) if reader is None
           else reader.read_window(row["event_path"], end-window_us, end))
    mapping = (load_rectify_map(row["rectify_map_path"]) if reader is None
               else reader.load_map(row["rectify_map_path"]))
    return rectify_events(raw, mapping, image_size=(480, 640))


class ModFrameDataset(Dataset):
    """Read verified MOD windows lazily; never infer time from annotation index.

    Each selected manifest row must provide absolute paths, verified temporal
    and coordinate flags, a global integer t_end_us and rectified-left xyxy GT.
    __getitem__ returns a float32 torch image (3,480,640) plus standard boxes
    and labels. Raw event coordinates are rectified once; boxes remain in their
    verified rectified frame. c_max is supplied explicitly and never refitted.
    RGB files are not model inputs. require_rgb=True checks them for inspection;
    training can explicitly disable that existence check while keeping the
    verified RGB path in the manifest provenance. Event/GT/map checks remain.
    cache_io=True opts into bounded process-local HDF5/map reuse. It defaults
    to False to preserve the historical I/O path. Use close() or a context
    manager to release handles early. Spawned workers receive empty caches;
    a forked worker discards inherited handles before its first access.
    include_event_metadata=True adds int64 target counters and row index for
    future run logging; these values do not alter the image or boxes.
    """

    def __init__(self, manifest_path, split, c_max, window_us=10000, tau_us=10000, *,
                 require_rgb=True, cache_io=False, cache_size=2, include_event_metadata=False):
        self.c_max = _positive_scalar(c_max, "c_max")
        self.window_us = _positive_integer(window_us, "window_us")
        self.tau_us = _positive_scalar(tau_us, "tau_us")
        self.rows, self.provenance = _manifest_split(manifest_path, split, require_rgb=require_rgb)
        self.split = split
        if not isinstance(cache_io, bool):
            raise ValueError("cache_io must be a boolean")
        if not isinstance(include_event_metadata, bool):
            raise ValueError("include_event_metadata must be a boolean")
        cache_size = _positive_integer(cache_size, "cache_size")
        self.io_cache = DsecReaderCache(cache_size, cache_size) if cache_io else None
        self.include_event_metadata = include_event_metadata

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        events, stats = _rectified_window(row, self.window_us, reader=self.io_cache)
        frame = event_frame(events, row["t_end_us"], c_max=self.c_max,
                            tau_us=self.tau_us, image_size=(480, 640))
        target = make_target(load_mod_boxes(row["annotation_path"]), image_size=(480, 640))
        if self.include_event_metadata:
            target.update({
                "raw_event_count": torch.tensor(stats["input_count"], dtype=torch.int64),
                "rectified_event_count": torch.tensor(stats["kept_count"], dtype=torch.int64),
                "sample_index": torch.tensor(int(index) % len(self.rows), dtype=torch.int64),
            })
        return torch.from_numpy(frame), target

    def close(self):
        if self.io_cache is not None:
            self.io_cache.close()

    def __enter__(self):
        if self.io_cache is not None:
            self.io_cache._check_process()
        return self

    def __exit__(self, *_):
        self.close()


def fit_c_max(manifest_path, percentile=99.5, samples_per_sequence=3, window_us=10000):
    """Fit one positive scale from nonzero rectified polarity counts on train only.

    Rows are sorted by annotation index in each train sequence. With three
    samples, positions are floor((N-1)*[0.1,0.5,0.9]); other sample counts use
    equally spaced fractions from 0.1 to 0.9 (one sample uses 0.5). If N is no
    larger than the requested count, use every row. Duplicate positions are
    removed. NumPy percentile method='higher' yields an observed count value.
    Return JSON-ready c_max, exact selected paths/indices/times and manifest
    SHA256; never write a config, read held-out events or initiate training.
    """
    percentile = _positive_scalar(percentile, "percentile")
    if percentile > 100:
        raise ValueError("percentile must be in (0,100]")
    sample_count = _positive_integer(samples_per_sequence, "samples_per_sequence")
    window_us = _positive_integer(window_us, "window_us")
    rows, provenance = _manifest_split(manifest_path, "train")
    if not rows:
        raise ValueError("train rows are required to fit c_max")
    sequences = {}
    for row in rows:
        sequences.setdefault(row["sequence"], []).append(row)
    pooled, selected = [], []
    for sequence, sequence_rows in sequences.items():
        count = len(sequence_rows)
        if count <= sample_count:
            positions = np.arange(count)
        else:
            fractions = np.array([.5]) if sample_count == 1 else np.linspace(.1, .9, sample_count)
            positions = np.unique(np.floor((count-1)*fractions).astype(np.int64))
        for position in positions:
            row = sequence_rows[int(position)]
            events, stats = _rectified_window(row, window_us)
            counts = event_counts(events, image_size=(480, 640))
            nonzero = counts[counts > 0]
            pooled.append(nonzero)
            selected.append({
                "sequence": sequence, "split": "train", "annotation_index": row["annotation_index"],
                "original_image_index": row["original_image_index"],
                "position_in_sorted_sequence": int(position),
                "annotation_path": row["annotation_path"], "event_path": row["event_path"],
                "rectify_map_path": row["rectify_map_path"], "rgb_path": row["rgb_path"],
                "start_us": int(row["t_end_us"])-window_us, "end_us": int(row["t_end_us"]),
                "nonzero_count_samples": int(nonzero.size), "rectification": stats,
            })
    nonzero_counts = np.concatenate(pooled)
    if not nonzero_counts.size:
        raise ValueError("No nonzero train counts; c_max cannot be inferred")
    return {
        **provenance, "c_max": float(np.percentile(nonzero_counts, percentile, method="higher")),
        "fit_split": "train", "percentile": percentile, "percentile_method": "higher",
        "samples_per_sequence_requested": sample_count, "window_us": window_us,
        "sampling_method": "floor((N-1)*linspace(0.1,0.9,K)); K=1 uses 0.5; N<=K uses all rows",
        "count_population": "Nonzero per-pixel positive and negative counts pooled AFTER rectification",
        "nonzero_count_samples": int(nonzero_counts.size),
        "selected_samples": selected, "fit_sequences": list(sequences),
        "random_operations": False,
    }
