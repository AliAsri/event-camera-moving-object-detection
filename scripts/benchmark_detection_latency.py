"""Benchmark the frozen detectors on validation windows, without training."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import gc
from hashlib import sha256
import io
import json
from numbers import Integral
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pfe_events.detection_baseline import detect_active_regions
from pfe_events.detection_data import make_target
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.io import read_dsec_window, load_rectify_map
from pfe_events.mod_data import _manifest_split, load_mod_boxes
from pfe_events.rectification import rectify_events
from pfe_events.representations import event_counts, event_frame
from predict_mod_detector import load_selected_model, verify_manifest_inputs
from train_detection import atomic_json, _atomic_bytes, _versions
from colab_setup import sha256_file


STAGES = ('read_slice_ms', 'map_io_ms', 'rectification_ms', 'representation_ms', 'transfer_ms',
          'model_ms', 'postprocess_ms', 'evaluation_ms', 'total_calc_ms', 'estimated_effective_ms')


def hardware_info():
    """Read CPU model and physical RAM without adding a system dependency."""
    cpu_name, memory = platform.processor(), None
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu_name = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total', ctypes.c_ulonglong), ('available', ctypes.c_ulonglong),
                        ('page_total', ctypes.c_ulonglong), ('page_available', ctypes.c_ulonglong),
                        ('virtual_total', ctypes.c_ulonglong), ('virtual_available', ctypes.c_ulonglong),
                        ('extended', ctypes.c_ulonglong)]
        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            memory = state.total
    else:
        cpuinfo = Path('/proc/cpuinfo')
        if cpuinfo.is_file():
            cpu_name = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                             if line.startswith('model name')), cpu_name)
        try:
            memory = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (ValueError, OSError, AttributeError):
            pass
    return {'cpu_name': cpu_name, 'logical_cpus': os.cpu_count(), 'physical_ram_bytes': memory,
            'platform': platform.platform(), 'hostname': platform.node()}


def select_samples(rows, sample_count, repeats, seed):
    """Evenly sample the validation sequence and repeat seeded permutations."""
    if (not rows or any(row['split'] != 'validation' for row in rows)
            or isinstance(sample_count, (bool, np.bool_)) or not isinstance(sample_count, Integral)
            or not 1 <= sample_count <= len(rows)
            or isinstance(repeats, (bool, np.bool_)) or not isinstance(repeats, Integral) or repeats < 1):
        raise ValueError('Expected nonempty validation rows, valid sample_count and positive repeats.')
    indices = np.linspace(0, len(rows) - 1, sample_count, dtype=int).tolist()
    selected = [rows[index] for index in indices]
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(sample_count).tolist() for _ in range(repeats)]
    return selected, orders


def timed(function, device='cpu'):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    start = perf_counter_ns()
    result = function()
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    return result, (perf_counter_ns() - start) / 1e6


def host_prediction(prediction, threshold):
    values = {key: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
              for key, value in prediction.items()}
    boxes = values['boxes']
    keep = np.all(boxes[:, 2:] > boxes[:, :2], axis=1) & (values['scores'] >= threshold)
    return {key: values[key][keep] for key in ('boxes', 'scores', 'labels')}


def measure_one(row, target, config, method, model, device):
    """Measure the actual reopened-file pipeline and separately time GT matching."""
    representation = config['event_representation']
    shape = tuple(config['image_size'])
    baseline = method == 'baseline_active_regions'
    threshold = config['baseline']['score_threshold'] if baseline else next(
        item['score_threshold'] for item in config['detectors'] if item['model'] == method)
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    begin = perf_counter_ns()
    raw, read_ms = timed(lambda: read_dsec_window(
        row['event_path'], row['t_end_us'] - representation['window_us'], row['t_end_us']))
    mapping, map_ms = timed(lambda: load_rectify_map(row['rectify_map_path']))
    (events, counts), rectify_ms = timed(lambda: rectify_events(raw, mapping, image_size=shape))
    if baseline:
        frame, representation_ms = timed(lambda: event_counts(events, image_size=shape))
        params = {key: config['baseline'][key] for key in ('min_count', 'min_area', 'morph_kernel')}
        prediction, model_ms = timed(lambda: detect_active_regions(frame, **params))
        transfer_ms = 0.0  # No transfer operation exists for the CPU baseline.
    else:
        frame, representation_ms = timed(lambda: event_frame(
            events, row['t_end_us'], image_size=shape, c_max=representation['c_max'],
            tau_us=representation['tau_us']))
        image, transfer_ms = timed(lambda: torch.from_numpy(frame).to(device), device)
        outputs, model_ms = timed(lambda: model([image]), device)
        if len(outputs) != 1:
            raise ValueError('Batch-one inference must return one prediction.')
        prediction = outputs[0]
    prediction, post_ms = timed(lambda: host_prediction(prediction, threshold), device)
    total_ms = (perf_counter_ns() - begin) / 1e6
    evaluation = config['evaluation']
    _, evaluation_ms = timed(lambda: evaluate_detection(
        [prediction], [target], score_threshold=threshold, compute_ap=False,
        iou_threshold=evaluation['iou_threshold'], image_size=shape,
        ap_score_threshold=evaluation['ap_score_threshold'], area_thresholds=evaluation['area_thresholds']))
    return {'raw_event_count': len(raw['t']), 'event_count': len(events['t']),
            'dropped_event_count': counts['dropped_count'], 'prediction_count': len(prediction['boxes']),
            'read_slice_ms': read_ms, 'map_io_ms': map_ms, 'rectification_ms': rectify_ms,
            'representation_ms': representation_ms, 'transfer_ms': transfer_ms,
            'model_ms': model_ms, 'postprocess_ms': post_ms, 'evaluation_ms': evaluation_ms,
            'total_calc_ms': total_ms, 'estimated_effective_ms': representation['window_us'] / 1000 + total_ms}


def summarize(records, metadata_ref, sample_count, repeats, warmup):
    """Reject incomplete/mixed requests before computing per-request quantiles."""
    if (not records or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1
                           for value in (sample_count, repeats, warmup))):
        raise ValueError('Expected measurements and positive integer sampling parameters.')
    summary = []
    for method, device in sorted({(row['method'], row['device']) for row in records}):
        selected = [row for row in records if row['method'] == method and row['device'] == device]
        if len({row['window_us'] for row in selected}) != 1:
            raise ValueError('Summarize each observation window separately.')
        identities = {(row['sequence'], row['annotation_index']) for row in selected}
        actual = [(row['sequence'], row['annotation_index'], row['cycle']) for row in selected]
        expected = {(sequence, index, cycle) for sequence, index in identities for cycle in range(1, repeats + 1)}
        if (len(selected) != sample_count * repeats or len(identities) != sample_count
                or any(isinstance(row['cycle'], (bool, np.bool_)) or not isinstance(row['cycle'], Integral)
                       for row in selected) or len(set(actual)) != len(actual) or set(actual) != expected):
            raise ValueError('Latency requests must form a complete unique sample-by-cycle matrix.')
        for stage in STAGES:
            values = np.asarray([row[stage] for row in selected], dtype=np.float64)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f'Invalid measured stage durations: {stage}')
            summary.append({'method': method, 'device': device, 'window_us': selected[0]['window_us'],
                            'stage': stage, 'median_ms': float(np.median(values)),
                            'p95_ms': float(np.percentile(values, 95, method='linear')),
                            'measurement_count': len(values), 'sample_count': sample_count,
                            'repeats': repeats, 'warmup': warmup, 'batch_size': 1,
                            'status': 'MEASURED', 'metadata_ref': metadata_ref})
    return summary


def write_csv(path, records):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    _atomic_bytes(path, buffer.getvalue().encode('utf-8'))


def run_benchmark(args):
    if any(value < 1 for value in (args.sample_count, args.repeats, args.warmup, args.threads)):
        raise ValueError('sample_count, repeats, warmup and threads must be positive.')
    root = Path(args.root).resolve()
    config_path = args.config or root / 'configs/phase4_final_evaluation.json'
    config_raw = Path(config_path).read_bytes()
    config = json.loads(config_raw)
    if config['status'] != 'FROZEN_ON_VALIDATION':
        raise ValueError('Use the immutable selected detector configuration.')
    if len(set(args.methods)) != len(args.methods):
        raise ValueError('Each requested method must occur only once.')
    manifest_path = args.manifest or root / config['manifest']
    rows, manifest_info = _manifest_split(manifest_path, 'validation', require_rgb=False)
    manifest = json.loads(Path(manifest_path).read_bytes())
    upstream_sha = manifest.get('upstream_manifest_sha256', manifest_info['manifest_sha256'])
    if upstream_sha != config['source_manifest_sha256']:
        raise ValueError('Latency inputs must derive from the frozen source manifest.')
    if len(rows) != 937 or {row['sequence'] for row in rows} != {'zurich_city_00_a'}:
        raise ValueError('Use the original 937 validation identities of zurich_city_00_a.')
    selected, orders = select_samples(rows, args.sample_count, args.repeats, config['seed'])
    inventory_path = args.data_inventory or root / 'deliverables/ssdlite_colab/data_files_manifest.json'
    inventory = json.loads(Path(inventory_path).read_bytes())
    if inventory['source_manifest_sha256'] != upstream_sha:
        raise ValueError('The data-file inventory has a different source manifest.')
    data_root = Path(args.data_root or config['data_root']).resolve()
    # Compare portable bindings as well as a source hash assertion from the manifest.
    portable_path = root / 'portable_validation_manifest.json'
    if portable_path.is_file():
        portable = json.loads(portable_path.read_bytes())
        expected_rows = {(row['sequence'], row['annotation_index']): row for row in portable['rows']
                         if row['split'] == 'validation'}
        if set(expected_rows) != {(row['sequence'], row['annotation_index']) for row in rows}:
            raise ValueError('Validation sample identities differ from the portable manifest.')
        for row in rows:
            expected = expected_rows[(row['sequence'], row['annotation_index'])]
            if any(row[key] != expected[key] for key in ('t_end_us', 'original_image_index')):
                raise ValueError('Validation identity or timestamp differs from the portable manifest.')
            for key in ('annotation_path', 'event_path', 'rectify_map_path'):
                if Path(row[key]).resolve().relative_to(data_root).as_posix() != expected[key]:
                    raise ValueError('Validation input binding differs from the portable manifest.')
    elif manifest_info['manifest_sha256'] != config['source_manifest_sha256']:
        raise ValueError('Rebased manifests require the original portable validation manifest.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. No GPU measurements were made.')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Use a new empty directory to preserve previous latency measurements.')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark = False
    atomic_json(output / 'progress.json', {'status': 'VERIFYING_INPUTS'})
    records, models, verified = [], [], None
    try:
        verified = verify_manifest_inputs(selected, data_root, inventory)
        targets = [make_target(load_mod_boxes(row['annotation_path']), config['image_size']) for row in selected]
        methods = [('baseline_active_regions', None, 'cpu')] if 'baseline_active_regions' in args.methods else []
        methods.extend((item['model'], item, str(device)) for item in config['detectors'] if item['model'] in args.methods)
        metadata_ref = str(output / 'latency_metadata.json')
        for method, descriptor, method_device in methods:
            model = None
            if descriptor:
                model, checks = load_selected_model(root, Path(args.checkpoint_dir) / descriptor['archive_file'],
                                                    descriptor, device=method_device)
                if checks['event_representation'] != config['event_representation']:
                    raise ValueError('Checkpoint preprocessing differs from the frozen configuration.')
                models.append(checks)
            print(f'{method}: warm-up {args.warmup} pipeline requests', flush=True)
            with torch.inference_mode():
                for warmup_index in range(args.warmup):
                    index = warmup_index % len(selected)
                    measure_one(selected[index], targets[index], config, method, model, method_device)
                if method_device.startswith('cuda'):
                    torch.cuda.reset_peak_memory_stats(method_device)
                for cycle, order in enumerate(orders, start=1):
                    for index in order:
                        row = selected[index]
                        measured = measure_one(row, targets[index], config, method, model, method_device)
                        records.append({'method': method, 'device': method_device, 'split': 'validation',
                                        'sequence': row['sequence'], 'annotation_index': row['annotation_index'],
                                        'original_image_index': row['original_image_index'], 't_end_us': row['t_end_us'],
                                        'window_us': config['event_representation']['window_us'], 'cycle': cycle,
                                        'seed': config['seed'], 'batch_size': 1, **measured, 'metadata_ref': metadata_ref})
                    done = cycle * len(selected)
                    atomic_json(output / 'progress.json', {'status': 'RUNNING', 'method': method,
                                                         'completed_measurements': done,
                                                         'total_measurements': args.repeats * len(selected)})
                    print(f'{method}: {done}/{args.repeats * len(selected)} measured requests', flush=True)
            if descriptor and method_device.startswith('cuda'):
                models[-1]['inference_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(method_device)
                models[-1]['inference_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(method_device)
                models[-1]['inference_peak_scope'] = 'Resident current model plus batch-one inference; after warm-up reset; not training'
            del model
            gc.collect()
            if method_device.startswith('cuda'):
                torch.cuda.empty_cache()
        summary = summarize(records, metadata_ref, len(selected), args.repeats, args.warmup)
        hardware = hardware_info()
        if device.type == 'cuda':
            hardware.update(gpu_name=torch.cuda.get_device_name(device),
                            gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory)
        metadata = {'status': 'COMPLETE', 'source_status': 'REAL_DSEC_MOD_VALIDATION_LATENCY',
                    'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': config['seed'], 'seed_count': 1,
                    'sequence_count': 1, 'sample_count': len(selected), 'repeats': args.repeats, 'warmup': args.warmup,
                    'selected_methods': args.methods,
                    'measurement_count_per_method': len(selected) * args.repeats, 'batch_size': 1,
                    'hardware': hardware, 'device': str(device), 'versions': {**_versions(), 'python': platform.python_version(), 'opencv': cv2.__version__},
                    'torch_num_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
                    'opencv_num_threads': cv2.getNumThreads(), 'dtype': 'float32', 'autocast': False,
                    'config_ref': str(config_path), 'config_sha256': sha256(config_raw).hexdigest(),
                    'frozen_config': config, 'manifest': manifest_info, 'verified_inputs': verified,
                    'script_sha256': sha256_file(Path(__file__)), 'git_hash': 'not_available', 'models': models,
                    'selected_samples': [{key: row[key] for key in ('sequence', 'annotation_index', 'original_image_index', 't_end_us')}
                                         for row in selected], 'cycle_orders': orders,
                    'quantile_method': 'numpy percentile linear; pooled repeated requests, not independent images',
                    'cache_policy': 'Files reopened per request, including map; OS cache not flushed or controlled. Input hash checks and warm-up precede measurements.',
                    'scopes': {'read_slice_ms': 'HDF5 open/schema/index/coarse read/exact slicing/read fields/close; inseparable in current reader',
                               'map_io_ms': 'Open/read/decode/close rectify_map per request',
                               'slicing_ms': 'NOT_SEPARATED_INCLUDED_IN_read_slice_ms',
                               'model_ms': 'CPU connected components baseline; DL native transform/backbone/heads/NMS and native box rescaling',
                               'native_NMS_ms': 'NOT_SEPARATED_INCLUDED_IN_model_ms',
                               'postprocess_ms': 'Host output copy, remove zero-area boxes, frozen operating score filter',
                               'evaluation_ms': 'CPU operating matching only, AP disabled; excluded from total_calc_ms',
                               'total_calc_ms': 'Wall time read through host filtered predictions; includes timers/synchronizations; excludes model/input verification, GT loading and evaluation',
                               'estimated_effective_ms': 'window_us/1000 + per-request total_calc_ms; estimated observation plus computation, not sensor/transport wall latency'},
                    'optimizer_updates': 0, 'backward_calls': 0, 'test_evaluation': 'NOT_RUN',
                    'artifacts': {'samples': 'latency_samples.csv', 'summary': 'latency_summary.csv'}}
        atomic_json(output / 'latency_metadata.json', metadata)
        write_csv(output / 'latency_samples.csv', records)
        write_csv(output / 'latency_summary.csv', summary)
        atomic_json(output / 'progress.json', {'status': 'COMPLETE', 'methods': len(methods),
                                             'measurements_per_method': len(selected) * args.repeats})
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        status = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else 'FAILED'
        if records:
            write_csv(output / 'latency_samples.csv', records)
        atomic_json(output / 'latency_metadata.json', {
            'status': status, 'source_status': 'REAL_DSEC_MOD_VALIDATION_LATENCY',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'completed_measurements': len(records), 'partial_measurements_only': True,
            'error_type': type(error).__name__, 'error': str(error),
            'frozen_config': config, 'config_sha256': sha256(config_raw).hexdigest(),
            'manifest': manifest_info, 'verified_inputs': verified, 'models': models,
            'selected_methods': args.methods, 'sample_count': len(selected), 'repeats': args.repeats,
            'warmup': args.warmup, 'batch_size': 1, 'device': str(device),
            'selected_samples': [{key: row[key] for key in ('sequence', 'annotation_index', 'original_image_index', 't_end_us')}
                                 for row in selected], 'cycle_orders': orders,
            'script_sha256': sha256_file(Path(__file__)), 'optimizer_updates': 0, 'test_evaluation': 'NOT_RUN'})
        atomic_json(output / 'progress.json', {'status': status, 'completed_measurements': len(records),
                                             'error_type': type(error).__name__, 'error': str(error)})
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--data-inventory', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--methods', nargs='+', choices=('baseline_active_regions', 'ssdlite320',
                        'fasterrcnn_mobilenet_v3_large_fpn'),
                        default=['baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn'])
    parser.add_argument('--sample-count', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--threads', type=int, default=2)
    return parser


if __name__ == '__main__':
    run_benchmark(build_parser().parse_args())
