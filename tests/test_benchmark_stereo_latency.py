"""SYNTHETIC_TEST_ONLY: sampling, timing scopes and latency aggregation."""

import importlib.util
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


@pytest.fixture
def benchmark():
    path = Path(__file__).resolve().parents[1] / 'scripts/benchmark_stereo_latency.py'
    spec = importlib.util.spec_from_file_location('stereo_latency_test_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sampling_reuses_exact_historical_common_timeline(benchmark):
    times = np.arange(100, 1001, 100)
    ranges = {'left': {'first_us': 0, 'last_us': 1000}, 'right': {'first_us': 0, 'last_us': 1000}}
    assert benchmark.select_sample_indices(times, ranges, 200, list(range(1, 10)), 3) == [1, 5, 9]
    with pytest.raises(ValueError, match='historical Phase 3 subset'):
        benchmark.select_sample_indices(times, ranges, 200, list(range(10)), 3)
    with pytest.raises(ValueError, match='exceeds'):
        benchmark.select_sample_indices(times, ranges, 200, list(range(1, 10)), 10)


@pytest.mark.parametrize('count', [0, -1, True, 2.5])
def test_sampling_rejects_invalid_count(benchmark, count):
    with pytest.raises(ValueError, match='positive integer'):
        benchmark.select_sample_indices([], {}, 200, [], count)


@pytest.mark.parametrize('cached', [False, True])
def test_profile_uses_production_stages_and_counts_full_elapsed_time(benchmark, monkeypatch, cached):
    calls = []
    clock = iter(range(0, 8_000_000, 1_000_000))
    monkeypatch.setattr(benchmark, 'perf_counter_ns', lambda: next(clock))
    events = {'x': np.array([0, 1]), 'y': np.array([0, 1]), 't': np.array([90, 95]), 'p': np.array([1, 0])}
    def read(path, start, end):
        calls.append(('read', path, start, end))
        return events
    monkeypatch.setattr(benchmark, 'read_dsec_window', read)
    monkeypatch.setattr(benchmark, 'load_rectify_map', lambda path: calls.append(('map', path)) or 'map')
    monkeypatch.setattr(benchmark, 'rectify_events', lambda raw, mapping: (
        raw, {'input_count': 2, 'kept_count': 2, 'dropped_count': 0}))
    def representation(raw, end, tau_us):
        calls.append(('repr', end, tau_us))
        return np.zeros((2, 2), dtype=np.uint8)
    monkeypatch.setattr(benchmark, 'stereo_image', representation)
    pred = np.ones((2, 2), dtype=np.float32)
    valid = np.ones((2, 2), dtype=bool)
    def sgbm(left, right, params):
        calls.append(('sgbm', params))
        return pred, valid
    monkeypatch.setattr(benchmark, 'compute_sgbm', sgbm)
    def depth(values, Q, mask):
        assert values is pred and mask is valid
        calls.append(('depth', Q))
        return pred, valid
    monkeypatch.setattr(benchmark, 'disparity_to_depth', depth)
    maps = {'left': 'cached', 'right': 'cached'} if cached else None
    measured = benchmark.profile_window(100, 20, {'tau_us': 50, 'sgbm': {'fixed': 1}},
                 {'left': 'left', 'right': 'right'}, {'left': 'map_left', 'right': 'map_right'},
                 'Q', cached_maps=maps)
    assert measured['total_calc_ms'] == 6
    assert measured['estimated_effective_ms'] == pytest.approx(6.02)
    assert measured['sgbm_ms'] == 1 and measured['depth_ms'] == 1
    assert measured['left_events_raw'] == measured['right_events_rectified'] == 2
    assert measured['map_io_ms'] == (None if cached else 1)
    assert len([call for call in calls if call[0] == 'map']) == (0 if cached else 2)
    assert ('read', 'left', 80, 100) in calls
    assert ('repr', 100, 50) in calls
    assert ('sgbm', {'fixed': 1}) in calls


def summary_records(benchmark):
    common = {'source_status': 'SYNTHETIC_TEST_ONLY', 'method': 'SGBM', 'device': 'cpu',
              'sequence': 'synthetic', 'window_us': 10000, 'seed': 42, 'metadata_ref': 'metadata.json'}
    rows = []
    for index in range(2):
        row = {**common, 'gt_index': index, 'repeat': 0,
               **{stage + '_ms': 0.0 for stage in benchmark.STAGES}}
        row.update(read_slice_ms=10.0 if index == 0 else 0.0,
                   rectification_ms=0.0 if index == 0 else 10.0,
                   total_calc_ms=10.0, estimated_effective_ms=20.0, map_io_ms=None)
        rows.append(row)
    return rows


def test_summary_uses_observed_total_and_effective_latency_not_sum_of_stage_quantiles(benchmark):
    rows = summary_records(benchmark)
    record, = benchmark.summarize(rows, 2, 1, 10)
    assert record['read_slice_p95_ms'] == record['rectification_p95_ms'] == 9.5
    assert record['total_calc_p95_ms'] == 10
    assert record['estimated_effective_p95_ms'] == 20
    assert record['map_io_median_ms'] is None


def test_summary_rejects_incomplete_or_duplicated_measurement_matrix(benchmark):
    rows = summary_records(benchmark)
    with pytest.raises(ValueError, match='incomplete'):
        benchmark.summarize(rows[:1], 2, 1, 10)
    rows[1]['gt_index'] = rows[0]['gt_index']
    with pytest.raises(ValueError, match='duplicated'):
        benchmark.summarize(rows, 2, 1, 10)


def test_summary_rejects_misallocated_repeats_even_with_expected_total_and_unique_pairs(benchmark):
    first, second = summary_records(benchmark)
    rows = [{**first, 'repeat': repeat} for repeat in (0, 1, 2)] + [{**second, 'repeat': 2}]
    with pytest.raises(ValueError):
        benchmark.summarize(rows, 2, 2, 10)


def test_summary_rejects_mixed_provenance_in_one_window_group(benchmark):
    rows = summary_records(benchmark)
    rows[1]['device'] = 'cuda'
    with pytest.raises(ValueError):
        benchmark.summarize(rows, 2, 1, 10)


def test_csv_publication_does_not_overwrite_previous_measurements(benchmark, tmp_path):
    path = tmp_path / 'raw.csv'
    benchmark.write_csv(path, [{'sample': 1, 'time_ms': 2.0}])
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        benchmark.write_csv(path, [{'sample': 2, 'time_ms': 99.0}])
    assert path.read_bytes() == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ['raw.csv']


def test_interrupted_csv_publication_leaves_no_truncated_destination_or_temporary(benchmark, monkeypatch, tmp_path):
    path = tmp_path / 'raw.csv'

    def interrupt(*args):
        raise KeyboardInterrupt('synthetic publication interruption')

    monkeypatch.setattr(benchmark.os, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt):
        benchmark.write_csv(path, [{'sample': 1, 'time_ms': 2.0}])
    assert not path.exists()
    assert not list(tmp_path.iterdir())


def test_interrupted_json_replacement_preserves_previous_status(benchmark, monkeypatch, tmp_path):
    path = tmp_path / 'metadata.json'
    benchmark.write_json(path, {'status': 'RUNNING'})
    original = path.read_bytes()

    def interrupt(*args):
        raise KeyboardInterrupt('synthetic replacement interruption')

    monkeypatch.setattr(benchmark.os, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt):
        benchmark.write_json(path, {'status': 'COMPLETE'})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('failure_during_map_setup', (False, True))
def test_interruption_or_map_failure_updates_metadata_and_preserves_partial_requests(
        benchmark, monkeypatch, tmp_path, failure_during_map_setup):
    config = {'sequence': 'zurich_city_04_e', 'windows_us': [10000], 'opencv_threads': 1, 'seed': 42}
    ranges = {side: {'t_offset_us': 0, 'first_us': 0, 'last_us': 100000} for side in ('left', 'right')}
    config_path = tmp_path / 'configs/phase3_stereo.json'
    config_path.parent.mkdir()
    config_path.write_text(json.dumps(config), encoding='utf-8')
    metadata_path = tmp_path / 'results/reports/phase3_metadata.json'
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(json.dumps({'config': config, 'calibration_sha256': 'synthetic',
        'event_time_ranges': ranges, 'evaluated_gt_indices': [0, 1]}), encoding='utf-8')
    sequence = tmp_path / 'data/DSEC/train/zurich_city_04_e'
    for relative in ('calibration/cam_to_cam.yaml', 'disparity/timestamps.txt', 'images/timestamps.txt',
                     'events/left/rectify_map.h5', 'events/right/rectify_map.h5'):
        path = sequence / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic')
    for side in ('left', 'right'):
        with h5py.File(sequence / f'events/{side}/events.h5', 'w') as handle:
            handle['t_offset'] = 0
            handle['events/t'] = [0, 100000]
    monkeypatch.setattr(benchmark, 'sha256_file', lambda path: 'synthetic')
    monkeypatch.setattr(benchmark, 'load_event_calibration', lambda path: {'Q': np.eye(4)})
    monkeypatch.setattr(benchmark, '_load_gt_timeline', lambda path: ([Path('0.png'), Path('1.png')], np.array([10000, 20000])))
    monkeypatch.setattr(benchmark, 'hardware_info', lambda: {'cpu_name': 'synthetic'})

    def mapping(path):
        if failure_during_map_setup:
            raise ValueError('synthetic bad map')
        return np.zeros((2, 2, 2))

    monkeypatch.setattr(benchmark, 'load_rectify_map', mapping)
    calls = []

    def profile(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise KeyboardInterrupt('synthetic interruption')
        return {stage + '_ms': 1.0 for stage in benchmark.STAGES}

    monkeypatch.setattr(benchmark, 'profile_window', profile)
    args = SimpleNamespace(root=tmp_path, samples=2, repeats=1, warmup=1,
                           output_dir=tmp_path / 'out', map_policy='cached')
    with pytest.raises(ValueError if failure_during_map_setup else KeyboardInterrupt):
        benchmark.run_benchmark(args)
    metadata = json.loads((args.output_dir / 'metadata.json').read_bytes())
    progress = json.loads((args.output_dir / 'progress.json').read_bytes())
    expected_status = 'FAILED' if failure_during_map_setup else 'INTERRUPTED'
    assert metadata['status'] == progress['status'] == expected_status
    assert metadata['measurement_count'] == progress['completed_measurements'] == (0 if failure_during_map_setup else 1)
    assert not (args.output_dir / 'summary.csv').exists()
    if not failure_during_map_setup:
        with (args.output_dir / 'raw.csv').open(encoding='utf-8', newline='') as stream:
            assert len(list(csv.DictReader(stream))) == 1
