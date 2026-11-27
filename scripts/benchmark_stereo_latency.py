"""Measure batch-one event SGBM/depth latency on the original DSEC case study."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
from numbers import Integral
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
import tempfile

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from benchmark_detection_latency import hardware_info

from pfe_events.depth import disparity_to_depth, load_event_calibration
from pfe_events.io import load_rectify_map, read_dsec_window
from pfe_events.rectification import rectify_events
from pfe_events.stereo import compute_sgbm, stereo_image
from pfe_events.stereo_run import _load_gt_timeline


STAGES = ('read_slice', 'map_io', 'rectification', 'representation', 'sgbm', 'depth',
          'total_calc', 'estimated_effective')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def select_sample_indices(timestamps, ranges, window_us, historical_indices, count):
    """Require the historical common subset, then sample it uniformly in time order."""
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError('sample_count must be a positive integer')
    start = max(item['first_us'] for item in ranges.values())
    stop = min(item['last_us'] for item in ranges.values()) + 1
    common = [i for i, end in enumerate(timestamps) if int(end) - window_us >= start and int(end) <= stop]
    if common != historical_indices:
        raise ValueError('The available common timestamps differ from the historical Phase 3 subset')
    if count > len(common):
        raise ValueError('sample_count exceeds the historical common subset')
    return [common[position] for position in np.linspace(0, len(common) - 1, count, dtype=int)]


def profile_window(end_us, window_us, config, event_paths, map_paths, Q, *, cached_maps=None):
    """Time the production mathematical pipeline without GT loading/evaluation."""
    start = perf_counter_ns()
    raw = {side: read_dsec_window(event_paths[side], end_us - window_us, end_us)
           for side in ('left', 'right')}
    after_read = perf_counter_ns()
    maps = cached_maps if cached_maps is not None else {
        side: load_rectify_map(map_paths[side]) for side in ('left', 'right')}
    after_map = perf_counter_ns()
    rectified, rejection = {}, {}
    for side in ('left', 'right'):
        rectified[side], rejection[side] = rectify_events(raw[side], maps[side])
    after_rectify = perf_counter_ns()
    images = {side: stereo_image(rectified[side], end_us, tau_us=config['tau_us'])
              for side in ('left', 'right')}
    after_repr = perf_counter_ns()
    disparity, valid = compute_sgbm(images['left'], images['right'], config['sgbm'])
    after_sgbm = perf_counter_ns()
    _, depth_valid = disparity_to_depth(disparity, Q, valid)
    after_depth = perf_counter_ns()
    boundaries = [start, after_read, after_map, after_rectify, after_repr, after_sgbm, after_depth]
    result = {f'{stage}_ms': (right - left) / 1e6
              for stage, left, right in zip(STAGES[:6], boundaries[:-1], boundaries[1:], strict=True)}
    result['total_calc_ms'] = (after_depth - start) / 1e6
    result['estimated_effective_ms'] = window_us / 1000 + result['total_calc_ms']
    result['map_io_ms'] = result['map_io_ms'] if cached_maps is None else None
    result.update(disparity_valid_count=int(valid.sum()), depth_valid_count=int(depth_valid.sum()))
    for side in ('left', 'right'):
        result.update({f'{side}_events_raw': rejection[side]['input_count'],
                       f'{side}_events_rectified': rejection[side]['kept_count'],
                       f'{side}_events_rejected': rejection[side]['dropped_count']})
    return result


def summarize(records, sample_count, repeat_count, warmup_count):
    """Compute each distribution directly; never add quantiles of separate stages."""
    if (not records or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1
                           for value in (sample_count, repeat_count, warmup_count))):
        raise ValueError('Expected measurements and positive integer sampling parameters')
    summaries = []
    for window in sorted({row['window_us'] for row in records}):
        selected = [row for row in records if row['window_us'] == window]
        if len(selected) != sample_count * repeat_count:
            raise ValueError('The latency sample matrix is incomplete')
        keys = {(row['gt_index'], row['repeat']) for row in selected}
        if len(keys) != len(selected) or len({row['gt_index'] for row in selected}) != sample_count:
            raise ValueError('Latency sample identities or repetitions are duplicated')
        expected = {(index, repeat) for index in {row['gt_index'] for row in selected}
                    for repeat in range(repeat_count)}
        if (keys != expected or any(isinstance(row['repeat'], (bool, np.bool_))
                                   or not isinstance(row['repeat'], Integral) for row in selected)):
            raise ValueError('Latency requests must form a complete sample-by-repeat matrix')
        summary = {key: selected[0][key] for key in ('source_status', 'method', 'device', 'sequence',
                                                   'window_us', 'seed', 'metadata_ref')}
        if any(any(row[key] != value for key, value in summary.items()) for row in selected):
            raise ValueError('A window group must use one method, device and provenance')
        summary.update(status='COMPLETE', sample_count=sample_count, repeat_count=repeat_count,
                       measurement_count=len(selected), warmup_count=warmup_count)
        for stage in STAGES:
            values = [row[stage + '_ms'] for row in selected]
            if all(value is None for value in values):
                summary[stage + '_median_ms'] = summary[stage + '_p95_ms'] = None
            elif any(value is None or not np.isfinite(value) or value < 0 for value in values):
                raise ValueError(f'Invalid measured stage durations: {stage}')
            else:
                summary[stage + '_median_ms'] = float(np.quantile(values, .5, method='linear'))
                summary[stage + '_p95_ms'] = float(np.quantile(values, .95, method='linear'))
        summaries.append(summary)
    return summaries


def _atomic_text(path, content, *, exclusive=False):
    """Publish a complete same-filesystem file; clean interrupted temporaries."""
    path = Path(path)
    guard = path.with_name(f'.{path.name}.publish') if exclusive else None
    if guard is not None:
        with guard.open('x'):
            pass
    temporary = None
    try:
        if exclusive and path.exists():
            raise FileExistsError(f'Preserving existing measurement file: {path}')
        descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
        temporary = Path(name)
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if guard is not None:
            guard.unlink(missing_ok=True)


def write_csv(path, records):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    _atomic_text(path, stream.getvalue(), exclusive=True)


def write_json(path, value):
    _atomic_text(path, json.dumps(value, indent=2) + '\n')


def run_benchmark(args):
    root = Path(args.root).resolve()
    for value in (args.samples, args.repeats, args.warmup):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError('samples, repeats and warmup must be positive integers')
    config_path = root / 'configs/phase3_stereo.json'
    config = json.loads(config_path.read_bytes())
    old_meta_path = root / 'results/reports/phase3_metadata.json'
    historical = json.loads(old_meta_path.read_bytes())
    if config != historical['config'] or config['sequence'] != 'zurich_city_04_e':
        raise ValueError('Use the original Phase 3 case-study configuration')
    cv2.setNumThreads(config['opencv_threads'])
    cv2.setRNGSeed(config['seed'])
    sequence = root / 'data/DSEC/train' / config['sequence']
    calibration_path = sequence / 'calibration/cam_to_cam.yaml'
    if sha256_file(calibration_path) != historical['calibration_sha256']:
        raise ValueError('Calibration differs from the original Phase 3 run')
    calibration = load_event_calibration(calibration_path)
    paths, times = _load_gt_timeline(sequence)
    event_paths = {side: sequence / f'events/{side}/events.h5' for side in ('left', 'right')}
    map_paths = {side: sequence / f'events/{side}/rectify_map.h5' for side in ('left', 'right')}
    ranges = {}
    for side, path in event_paths.items():
        with h5py.File(path, 'r') as handle:
            offset = int(handle['t_offset'][()])
            ranges[side] = {'t_offset_us': offset, 'first_us': int(handle['events/t'][0]) + offset,
                            'last_us': int(handle['events/t'][-1]) + offset}
    if ranges != historical['event_time_ranges']:
        raise ValueError('Event time ranges differ from the original Phase 3 run')
    indices = select_sample_indices(times, ranges, max(config['windows_us']),
                                    historical['evaluated_gt_indices'], args.samples)
    source_paths = [config_path, old_meta_path, calibration_path, sequence / 'disparity/timestamps.txt',
                    sequence / 'images/timestamps.txt', *event_paths.values(), *map_paths.values()]
    sources = [{'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                'sha256': sha256_file(path)} for path in source_paths]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Choose an empty directory for a latency benchmark')
    write_json(output / 'progress.json', {'status': 'RUNNING', 'stage': 'warmup'})
    rng = np.random.default_rng(config['seed'])
    orders = [rng.permutation(indices).tolist() for _ in range(args.repeats)]
    metadata_ref = 'metadata.json'
    metadata = {'status': 'RUNNING', 'source_status': 'DSEC_REAL_CPU_LATENCY_BENCHMARK',
                'created_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
                'config_sha256': sha256_file(config_path), 'script_sha256': sha256_file(__file__),
                'source_files': sources, 'hardware': {**hardware_info(), 'gpu': 'not_used',
                    'opencv_threads': cv2.getNumThreads()}, 'seed': config['seed'],
                'git_hash': 'not_available', 'batch_size': 1, 'device': 'cpu', 'sequence_count': 1,
                'sample_count': args.samples, 'repeat_count': args.repeats, 'warmup_count': args.warmup,
                'sample_gt_indices': indices, 'measurement_orders': orders,
                'versions': {**{name: importlib.metadata.version(name) for name in
                             ('numpy', 'h5py', 'hdf5plugin', 'PyYAML')},
                             'opencv': cv2.__version__, 'python': platform.python_version()},
                'clock': 'time.perf_counter_ns', 'quantile_method': 'numpy.quantile(method=linear)',
                'cache_policy': 'OS cache is not flushed; warmup pipeline calls are excluded',
                'map_policy': args.map_policy,
                'timing_scope': {
                    'read_slice_ms': 'Both production HDF5 reads, schema/index validation, exact slicing and decoding; I/O and slicing coupled',
                    'slicing_ms': 'NOT_SEPARATED_INCLUDED_IN_read_slice_ms',
                    'map_io_ms': 'NOT_PER_REQUEST when cached: maps loaded once before warmup; separate map_setup_ms. Both map loads when map_policy=reload',
                    'rectification_ms': 'Both views including rejection accounting',
                    'representation_ms': 'Both production time surfaces and uint8 quantization',
                    'sgbm_ms': 'Production matcher construction, SGBM, /16 conversion and validity mask',
                    'depth_ms': 'Production full-Q reprojection and validity mask',
                    'total_calc_ms': 'Direct elapsed time from raw event read to depth result; excludes GT, metrics, file hashing, calibration/model setup and serialization',
                    'estimated_effective_ms': 'window_us/1000 + independently measured total_calc_ms'},
                'historical_map_policy': 'Phase 3 cached maps outside its timestamp loop',
                'metrics_or_training_run': False}
    cached_maps = None
    records = []
    try:
        if args.map_policy == 'cached':
            begin = perf_counter_ns()
            cached_maps = {side: load_rectify_map(map_paths[side]) for side in ('left', 'right')}
            metadata['map_setup_ms'] = (perf_counter_ns() - begin) / 1e6
        else:
            metadata['map_setup_ms'] = None
        write_json(output / 'metadata.json', metadata)
        for window in config['windows_us']:
            print(f'Warmup SGBM {window / 1000:g} ms...', flush=True)
            for number in range(args.warmup):
                index = indices[number % len(indices)]
                profile_window(int(times[index]), window, config, event_paths, map_paths,
                               calibration['Q'], cached_maps=cached_maps)
            for repeat, order in enumerate(orders):
                for index in order:
                    end = int(times[index])
                    measured = profile_window(end, window, config, event_paths, map_paths,
                                              calibration['Q'], cached_maps=cached_maps)
                    records.append({'source_status': 'DSEC_REAL_CPU_LATENCY_BENCHMARK',
                                    'method': 'event_time_surface_SGBM', 'device': 'cpu',
                                    'sequence': config['sequence'], 'window_us': window,
                                    'window_ms': window / 1000, 'gt_index': index,
                                    'gt_png_id': int(paths[index].stem), 'start_us': end - window,
                                    'end_us': end, 'repeat': repeat, 'seed': config['seed'],
                                    'metadata_ref': metadata_ref, **measured})
                    if len(records) % 10 == 0:
                        print(f'SGBM latency: {len(records)}/{args.samples * args.repeats * len(config["windows_us"])}',
                              flush=True)
                        write_json(output / 'progress.json', {'status': 'RUNNING', 'measurements': len(records)})
        summaries = summarize(records, args.samples, args.repeats, args.warmup)
        write_csv(output / 'raw.csv', records)
        write_csv(output / 'summary.csv', summaries)
        metadata.update(status='COMPLETE', completed_utc=datetime.now(timezone.utc).isoformat(),
                        measurement_count=len(records), summary_rows=len(summaries),
                        output_sha256={name: sha256_file(output / name) for name in ('raw.csv', 'summary.csv')})
        write_json(output / 'metadata.json', metadata)
        write_json(output / 'progress.json', {'status': 'COMPLETE', 'measurements': len(records),
                                             'windows': len(config['windows_us'])})
        print(json.dumps({'status': 'COMPLETE', 'measurements': len(records), 'output': str(output)}), flush=True)
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        status = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else 'FAILED'
        if records and not (output / 'raw.csv').exists():
            write_csv(output / 'raw.csv', records)
        metadata.update(status=status, measurement_count=len(records), partial_measurements_only=True,
                        error_type=type(error).__name__, error=str(error))
        write_json(output / 'metadata.json', metadata)
        write_json(output / 'progress.json', {'status': status, 'completed_measurements': len(records),
                                             'error_type': type(error).__name__, 'error': str(error)})
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/metrics/phase5_stereo_latency_cpu')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--map-policy', choices=('reload', 'cached'), default='cached')
    return parser


if __name__ == '__main__':
    run_benchmark(build_parser().parse_args())
