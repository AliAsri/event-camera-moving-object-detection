"""SYNTHETIC_TEST_ONLY: latency scopes and aggregation, without GPU/data."""

import importlib.util
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def benchmark(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('latency_test_module', scripts / 'benchmark_detection_latency.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sample_order_is_reproducible_unique_and_validation_only(benchmark):
    rows = [{'split': 'validation', 'annotation_index': i} for i in range(937)]
    selected, orders = benchmark.select_samples(rows, 30, 3, 42)
    assert selected[0] == rows[0] and selected[-1] == rows[-1]
    assert len({row['annotation_index'] for row in selected}) == 30
    assert all(sorted(order) == list(range(30)) for order in orders)
    assert (selected, orders) == benchmark.select_samples(rows, 30, 3, 42)
    rows[4]['split'] = 'test'
    with pytest.raises(ValueError, match='validation'):
        benchmark.select_samples(rows, 30, 3, 42)


def test_host_filter_keeps_inclusive_threshold_and_removes_zero_area(benchmark):
    original = {'boxes': torch.tensor([[0., 0., 5., 5.], [1., 1., 1., 4.], [0., 0., 3., 3.]]),
                'scores': torch.tensor([.5, .9, .49]), 'labels': torch.ones(3, dtype=torch.int64)}
    filtered = benchmark.host_prediction(original, .5)
    assert filtered['boxes'].tolist() == [[0., 0., 5., 5.]]
    assert len(original['boxes']) == 3


def test_quantiles_use_per_request_total_not_sum_of_stage_quantiles(benchmark):
    records = []
    for index, (read, model) in enumerate(((1., 90.), (90., 1.), (10., 10.))):
        record = {stage: 0. for stage in benchmark.STAGES}
        record.update(method='detector', device='cpu', window_us=10000, read_slice_ms=read,
                      model_ms=model, total_calc_ms=read + model + 2,
                      estimated_effective_ms=read + model + 12, sequence='synthetic',
                      annotation_index=index, cycle=1)
        records.append(record)
    summary = {row['stage']: row for row in benchmark.summarize(records, 'metadata.json', 3, 1, 10)}
    assert summary['total_calc_ms']['median_ms'] == 93
    assert summary['total_calc_ms']['median_ms'] != (
        summary['read_slice_ms']['median_ms'] + summary['model_ms']['median_ms'])
    assert summary['estimated_effective_ms']['median_ms'] == 103
    assert summary['estimated_effective_ms']['p95_ms'] == pytest.approx(103)


def latency_matrix(benchmark):
    return [{**{stage: 1.0 for stage in benchmark.STAGES}, 'method': 'detector', 'device': 'cpu',
             'window_us': 10000, 'sequence': 'synthetic', 'annotation_index': sample, 'cycle': cycle}
            for cycle in (1, 2) for sample in (0, 1)]


@pytest.mark.parametrize('failure', ('missing', 'duplicate', 'wrong_cycle', 'mixed_window', 'nan', 'negative'))
def test_summary_rejects_invalid_request_matrix_instead_of_reporting_complete(benchmark, failure):
    records = latency_matrix(benchmark)
    if failure == 'missing':
        records.pop()
    elif failure == 'duplicate':
        records[-1] = records[0].copy()
    elif failure == 'wrong_cycle':
        records[0]['cycle'] = 3
    elif failure == 'mixed_window':
        records[0]['window_us'] = 5000
    else:
        records[0]['model_ms'] = np.nan if failure == 'nan' else -1
    with pytest.raises(ValueError):
        benchmark.summarize(records, 'metadata.json', 2, 2, 10)


def test_summary_accepts_shuffled_complete_matrix_without_changing_quantiles(benchmark):
    records = latency_matrix(benchmark)
    values = (1.0, 3.0, 2.0, 10.0)
    for row, value in zip(records, values):
        row['model_ms'] = value
    summary = benchmark.summarize(records[::-1], 'metadata.json', 2, 2, 10)
    model = next(row for row in summary if row['stage'] == 'model_ms')
    assert model['median_ms'] == 2.5
    assert model['p95_ms'] == pytest.approx(8.95)


@pytest.mark.parametrize('sample_count,repeats', ((1.5, 2), (1, 1.5), (True, 1), (1, False)))
def test_sampling_rejects_noninteger_parameters(benchmark, sample_count, repeats):
    with pytest.raises(ValueError):
        benchmark.select_samples([{'split': 'validation'}] * 3, sample_count, repeats, 42)


def test_pipeline_total_excludes_evaluation_and_preserves_time_bounds(benchmark, monkeypatch):
    events = {'x': np.array([1]), 'y': np.array([1]), 't': np.array([19999]), 'p': np.array([1])}
    observed = {}

    def reader(path, start, end):
        observed['bounds'] = (start, end)
        return events

    def evaluate(*args, **kwargs):
        observed['compute_ap'] = kwargs['compute_ap']
        return {}

    monkeypatch.setattr(benchmark, 'read_dsec_window', reader)
    y, x = np.indices((4, 4))
    monkeypatch.setattr(benchmark, 'load_rectify_map', lambda path: np.stack([x, y], axis=-1))
    monkeypatch.setattr(benchmark, 'evaluate_detection', evaluate)
    monkeypatch.setattr(benchmark, 'timed', lambda function, device='cpu': (function(), 2.0))
    clock = iter([0, 50_000_000])
    monkeypatch.setattr(benchmark, 'perf_counter_ns', lambda: next(clock))
    config = {'image_size': [4, 4], 'event_representation': {'window_us': 10000, 'tau_us': 10000, 'c_max': 12},
              'baseline': {'min_count': 1, 'min_area': 1, 'morph_kernel': 0, 'score_threshold': .2},
              'evaluation': {'iou_threshold': .5, 'ap_score_threshold': .001, 'area_thresholds': [2, 5]}}
    result = benchmark.measure_one({'event_path': 'unused', 'rectify_map_path': 'unused', 't_end_us': 20000},
                                   {'boxes': np.empty((0, 4))}, config, 'baseline_active_regions', None, 'cpu')
    assert observed == {'bounds': (10000, 20000), 'compute_ap': False}
    assert result['total_calc_ms'] == 50 and result['evaluation_ms'] == 2
    assert result['estimated_effective_ms'] == 60
    assert result['raw_event_count'] == result['event_count'] == 1


def test_cuda_timer_synchronizes_on_both_sides(benchmark, monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark.torch.cuda, 'synchronize', lambda device: calls.append('sync'))
    result, elapsed = benchmark.timed(lambda: calls.append('operation') or 4, 'cuda')
    assert calls == ['sync', 'operation', 'sync'] and result == 4 and elapsed >= 0


def test_interruption_preserves_completed_requests_without_publishing_summary(benchmark, monkeypatch, tmp_path):
    rows = [{'split': 'validation', 'sequence': 'zurich_city_00_a', 'annotation_index': i,
             'original_image_index': i, 't_end_us': 10000 + i, 'annotation_path': 'unused'} for i in range(937)]
    config = {'status': 'FROZEN_ON_VALIDATION', 'source_manifest_sha256': 'synthetic', 'seed': 42,
              'manifest': 'manifest.json', 'data_root': str(tmp_path), 'image_size': [480, 640], 'detectors': [],
              'event_representation': {'window_us': 10000}}
    (tmp_path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    (tmp_path / 'manifest.json').write_text(json.dumps({'upstream_manifest_sha256': 'synthetic'}), encoding='utf-8')
    (tmp_path / 'inventory.json').write_text(json.dumps({'source_manifest_sha256': 'synthetic'}), encoding='utf-8')
    monkeypatch.setattr(benchmark, '_manifest_split', lambda *args, **kwargs: (rows, {'manifest_sha256': 'synthetic'}))
    monkeypatch.setattr(benchmark, 'verify_manifest_inputs', lambda *args: {'files': 1})
    monkeypatch.setattr(benchmark, 'load_mod_boxes', lambda *args: [])
    monkeypatch.setattr(benchmark.torch, 'set_num_threads', lambda *args: None)
    monkeypatch.setattr(benchmark.torch, 'set_num_interop_threads', lambda *args: None)
    calls = []

    def measure(*args):
        calls.append(True)
        if len(calls) == 3:
            raise KeyboardInterrupt('synthetic interruption')
        return {stage: 1.0 for stage in benchmark.STAGES}

    monkeypatch.setattr(benchmark, 'measure_one', measure)
    args = SimpleNamespace(root=tmp_path, config=tmp_path / 'config.json', manifest=None,
                           data_inventory=tmp_path / 'inventory.json', data_root=tmp_path, device='cpu',
                           methods=['baseline_active_regions'], checkpoint_dir=tmp_path, output_dir=tmp_path / 'out',
                           sample_count=2, repeats=1, warmup=1, threads=1)
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_benchmark(args)
    metadata = json.loads((args.output_dir / 'latency_metadata.json').read_bytes())
    progress = json.loads((args.output_dir / 'progress.json').read_bytes())
    assert metadata['status'] == progress['status'] == 'INTERRUPTED'
    assert metadata['completed_measurements'] == progress['completed_measurements'] == 1
    assert metadata['partial_measurements_only'] is True
    with (args.output_dir / 'latency_samples.csv').open(encoding='utf-8', newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 1
    assert not (args.output_dir / 'latency_summary.csv').exists()
