"""SYNTHETIC_TEST_ONLY: controlled windows, pooled timing and interruption state."""

from collections import Counter
from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("window_latency_test_module", scripts / "benchmark_window_sensitivity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frozen():
    return {
        "status": "FROZEN_ON_VALIDATION", "seed": 42, "source_manifest_sha256": "synthetic",
        "manifest": "manifest.json", "data_root": "unused", "image_size": [480, 640],
        "event_representation": {"window_us": 10000, "tau_us": 10000.0, "c_max": 12.0},
        "baseline": {"min_count": 3, "min_area": 40, "morph_kernel": 0, "score_threshold": .9},
        "detectors": [
            {"model": "ssdlite320", "score_threshold": .2, "archive_file": "ssd.zip"},
            {"model": "fasterrcnn_mobilenet_v3_large_fpn", "score_threshold": .5, "archive_file": "frcnn.zip"},
        ],
    }


@pytest.mark.parametrize("window_us", [5000, 10000, 20000])
def test_only_window_changes_without_mutating_reference(benchmark, frozen, window_us):
    original = deepcopy(frozen)
    actual = benchmark.runtime_config(frozen, window_us)
    assert actual["event_representation"]["window_us"] == window_us
    actual["event_representation"]["window_us"] = 10000
    assert actual == original == frozen


@pytest.mark.parametrize("change", ["tau", "threshold", "window"])
def test_reference_drift_is_rejected(benchmark, frozen, change):
    if change == "tau":
        frozen["event_representation"]["tau_us"] = 5000
    elif change == "threshold":
        frozen["detectors"][0]["score_threshold"] = .5
    else:
        frozen["event_representation"]["window_us"] = 5000
    with pytest.raises(ValueError):
        benchmark.runtime_config(frozen, 20000)


def test_summary_keeps_all_windows_separate(benchmark):
    records = []
    for window in benchmark.WINDOWS_US:
        for index, value in enumerate((window / 1000, window / 1000 + 2)):
            row = {stage: value for stage in benchmark.summarize.__globals__["STAGES"]}
            records.append({**row, "method": "baseline_active_regions", "device": "cpu", "window_us": window,
                            "sequence": "synthetic", "annotation_index": index, "cycle": 1})
    summary = benchmark.summarize_windows(records, "metadata.json", 2, 1, 10)
    totals = {row["window_us"]: row for row in summary if row["stage"] == "total_calc_ms"}
    assert set(totals) == {5000, 10000, 20000}
    assert [totals[window]["median_ms"] for window in benchmark.WINDOWS_US] == [6, 11, 21]
    assert all(row["measurement_count"] == 2 for row in summary)


@pytest.mark.parametrize('failure', ('missing_window', 'unknown_window', 'missing_method'))
def test_summary_rejects_missing_or_unknown_window_method_groups(benchmark, failure):
    records = [{**{stage: 1.0 for stage in benchmark.summarize.__globals__['STAGES']},
                'method': 'baseline_active_regions', 'device': 'cpu', 'window_us': window,
                'sequence': 'synthetic', 'annotation_index': 0, 'cycle': 1}
               for window in benchmark.WINDOWS_US]
    if failure == 'missing_window':
        records.pop()
    elif failure == 'unknown_window':
        records[-1]['window_us'] = 30000
    else:
        records.append({**records[0], 'method': 'ssdlite320'})
    with pytest.raises(ValueError):
        benchmark.summarize_windows(records, 'metadata.json', 1, 1, 10)


def mock_run(benchmark, frozen, tmp_path, monkeypatch, *, interrupt=False):
    config_path = tmp_path / "frozen.json"
    config_path.write_text(json.dumps(frozen), encoding="utf-8")
    rows = [{"split": "validation", "sequence": "zurich_city_00_a", "annotation_index": index,
             "original_image_index": index, "t_end_us": 100000 + index, "annotation_path": "unused"}
            for index in range(4)]
    monkeypatch.setattr(benchmark, "load_validation", lambda *args: (rows, {"manifest_sha256": "synthetic"}, {}))
    monkeypatch.setattr(benchmark, "verify_manifest_inputs", lambda *args: {"files": 1})
    monkeypatch.setattr(benchmark, "load_mod_boxes", lambda *args: np.empty((0, 4), np.float32))
    monkeypatch.setattr(benchmark, "make_target", lambda *args: {"boxes": np.empty((0, 4), np.float32)})
    monkeypatch.setattr(benchmark, "hardware_info", lambda: {"cpu_name": "SYNTHETIC_TEST_ONLY"})
    monkeypatch.setattr(benchmark, "_versions", lambda: {"synthetic": True})
    monkeypatch.setattr(benchmark.torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(benchmark.torch, "get_num_interop_threads", lambda: 1)
    monkeypatch.setattr(benchmark.cv2, "setNumThreads", lambda count: None)
    monkeypatch.setattr(benchmark.gc, "collect", lambda: 0)
    loaded, calls = [], []

    def loader(root, archive, descriptor, device):
        loaded.append(descriptor["model"])
        assert device == "cpu"
        return object(), {"event_representation": deepcopy(frozen["event_representation"])}

    def measure(row, target, actual, method, model, device):
        calls.append((method, actual["event_representation"]["window_us"], row["annotation_index"]))
        assert device == "cpu"
        if interrupt and len(calls) == 3:
            raise KeyboardInterrupt("synthetic interruption")
        assert actual["event_representation"]["tau_us"] == 10000
        assert actual["event_representation"]["c_max"] == 12
        return {stage: actual["event_representation"]["window_us"] / 1000
                for stage in benchmark.summarize.__globals__["STAGES"]}

    monkeypatch.setattr(benchmark, "load_selected_model", loader)
    monkeypatch.setattr(benchmark, "measure_one", measure)
    args = SimpleNamespace(root=tmp_path, config=config_path, manifest=tmp_path / "manifest.json",
                           data_inventory=tmp_path / "inventory.json", data_root=tmp_path,
                           checkpoint_dir=tmp_path, output_dir=tmp_path / "output", sample_count=2,
                           repeats=3, warmup=1, threads=2)
    return args, loaded, calls, config_path.read_bytes()


def test_mocked_run_reuses_models_and_sample_order_with_explicit_training_window(benchmark, frozen, tmp_path, monkeypatch):
    args, loaded, calls, original = mock_run(benchmark, frozen, tmp_path, monkeypatch)
    metadata = benchmark.run_benchmark(args)
    assert args.config.read_bytes() == original
    assert loaded == ["ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"]
    assert len(calls) == 9 * (1 + 2 * 3)
    assert metadata["status"] == "COMPLETE" and metadata["completed_measurements"] == 54
    assert metadata["reference_window_us"] == 10000
    assert metadata["actual_windows_us"] == [5000, 10000, 20000]
    assert all(model["training_event_representation"]["window_us"] == 10000 for model in metadata["models"])
    with (args.output_dir / "latency_samples.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    counts = Counter((row["method"], int(row["window_us"])) for row in records)
    assert set(counts.values()) == {6} and len(counts) == 9
    identities = {}
    for row in records:
        identities.setdefault((row["method"], row["window_us"], row["cycle"]), []).append(row["annotation_index"])
    for cycle in ("1", "2", "3"):
        assert len({tuple(order) for key, order in identities.items() if key[2] == cycle}) == 1
    with (args.output_dir / "latency_summary.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 90
    assert json.loads((args.output_dir / "progress.json").read_bytes())["status"] == "COMPLETE"


def test_interruption_preserves_partial_samples_and_incomplete_status(benchmark, frozen, tmp_path, monkeypatch):
    args, _, _, _ = mock_run(benchmark, frozen, tmp_path, monkeypatch, interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_benchmark(args)
    metadata = json.loads((args.output_dir / "latency_metadata.json").read_bytes())
    progress = json.loads((args.output_dir / "progress.json").read_bytes())
    assert metadata["status"] == progress["status"] == "INTERRUPTED"
    assert metadata["completed_measurements"] == progress["completed_measurements"] == 1
    with (args.output_dir / "latency_samples.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 1
    assert not (args.output_dir / "latency_summary.csv").exists()
