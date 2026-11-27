"""Verify and archive real Colab latency exports without rerunning inference."""

import argparse
from datetime import datetime, timezone
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import zipfile

import numpy as np

from colab_setup import PATH_KEYS, sha256_file


ROOT = Path(__file__).resolve().parents[1]
STAGES = ('read_slice_ms', 'map_io_ms', 'rectification_ms', 'representation_ms', 'transfer_ms',
          'model_ms', 'postprocess_ms', 'evaluation_ms', 'total_calc_ms', 'estimated_effective_ms')
RUNS = {'detection_latency_t4_gpu': ('baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn'),
        'detection_latency_colab_cpu': ('ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')}
LOGS = ('installation.log', 'latency_gpu.log', 'latency_colab_cpu.log', 'validation_staging.json')


def parse_csv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def save_original(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f'Refusing to replace a different original export: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def key(row):
    return row['sequence'], int(row['annotation_index']), int(row['t_end_us'])


def verify(args):
    root = Path(args.root).resolve()
    config_path = root / 'configs/phase4_final_evaluation.json'
    config = json.loads(config_path.read_bytes())
    config_sha = sha256_file(config_path)
    local_path = root / 'results/metrics/phase5_latency_cpu_models_final'
    local_metadata = json.loads((local_path / 'latency_metadata.json').read_bytes())
    local_raw = parse_csv((local_path / 'latency_samples.csv').read_bytes())
    baseline_raw = parse_csv((root / 'results/metrics/phase5_latency_cpu_serial/latency_samples.csv').read_bytes())
    reference = {(row['method'], *key(row), int(row['cycle'])): row for row in local_raw + baseline_raw}
    kit_path = root / 'deliverables/latency_colab/pfe_latency_colab.zip'
    with zipfile.ZipFile(kit_path) as kit:
        release = json.loads(kit.read('release_info.json'))
        portable = json.loads(kit.read('portable_validation_manifest.json'))
        inventory = json.loads(kit.read('data_files_manifest.json'))
        embedded_script = kit.read('scripts/benchmark_detection_latency.py')
    runtime_rows = [{**row, **{name: str(PurePosixPath('/content/dsec_mod') / row[name]) for name in PATH_KEYS}}
                    for row in portable['rows']]
    runtime = {**portable, 'path_style': 'absolute_runtime_paths', 'rows': runtime_rows}
    runtime_sha = sha256((json.dumps(runtime, indent=1) + '\n').encode()).hexdigest()
    inventory_sha = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    checks, verified_summaries, metas = [], [], {}
    maximum_delta = 0.0

    def check(condition, name):
        if not condition:
            raise ValueError(f'Colab latency verification failed: {name}')
        checks.append({'name': name, 'status': 'PASS'})

    check(config['status'] == 'FROZEN_ON_VALIDATION' and config_sha == release['frozen_config_sha256']
          == local_metadata['config_sha256'], 'frozen_config_unchanged')
    script_sha = sha256_file(root / 'scripts/benchmark_detection_latency.py')
    check(sha256(embedded_script).hexdigest() == script_sha == release['benchmark_script_sha256'],
          'benchmark_matches_delivered_kit')
    expected_members = {f'{run}/{name}' for run in RUNS
                        for name in ('progress.json', 'latency_samples.csv', 'latency_summary.csv', 'latency_metadata.json')}
    expected_members.update(f'detection_latency_logs/{name}' for name in LOGS)
    payloads = {}
    with zipfile.ZipFile(args.archive) as archive:
        check(len(archive.namelist()) == len(set(archive.namelist())), 'zip_unique_members')
        check(set(archive.namelist()) == expected_members, 'exact_expected_export_members')
        check(archive.testzip() is None, 'all_zip_member_crc')
        payloads = {name: archive.read(name) for name in sorted(expected_members)}
    staging = json.loads(payloads['detection_latency_logs/validation_staging.json'])
    check(staging['split'] == 'validation' and staging['files'] == 939
          and staging['verified_bytes'] == inventory['total_input_bytes']
          and staging['file_manifest_sha256'] == inventory_sha, 'staged_validation_inventory')
    selected_ids = {(item['sequence'], item['annotation_index']) for item in local_metadata['selected_samples']}
    selected_rows = [row for row in portable['rows'] if (row['sequence'], row['annotation_index']) in selected_ids]
    input_paths = {row[name] for row in selected_rows for name in ('annotation_path', 'event_path', 'rectify_map_path')}
    input_bytes = sum(item['bytes'] for item in inventory['files'] if item['path'] in input_paths)
    for run, methods in RUNS.items():
        metadata = json.loads(payloads[f'{run}/latency_metadata.json'])
        metas[run] = metadata
        progress = json.loads(payloads[f'{run}/progress.json'])
        raw = parse_csv(payloads[f'{run}/latency_samples.csv'])
        summary = parse_csv(payloads[f'{run}/latency_summary.csv'])
        check(metadata['status'] == 'COMPLETE' and progress == {
            'status': 'COMPLETE', 'methods': len(methods), 'measurements_per_method': 90}, f'{run}:complete')
        check(metadata['selected_methods'] == list(methods) and len(raw) == 90 * len(methods)
              and len(summary) == len(STAGES) * len(methods), f'{run}:exact_sample_summary_counts')
        check(all(metadata[name] == value for name, value in {
            'sample_count': 30, 'repeats': 3, 'warmup': 10, 'batch_size': 1, 'seed': 42,
            'seed_count': 1, 'sequence_count': 1, 'measurement_count_per_method': 90,
            'torch_num_threads': 2, 'torch_interop_threads': 1, 'opencv_num_threads': 1,
            'dtype': 'float32', 'autocast': False, 'optimizer_updates': 0, 'backward_calls': 0,
            'test_evaluation': 'NOT_RUN'}.items()), f'{run}:frozen_latency_protocol')
        check(metadata['config_sha256'] == config_sha and metadata['frozen_config'] == config
              and metadata['script_sha256'] == script_sha, f'{run}:config_and_script_provenance')
        check(metadata['manifest']['manifest_sha256'] == runtime_sha
              and metadata['verified_inputs'] == {'files': len(input_paths), 'verified_bytes': input_bytes,
                  'file_manifest_sha256': inventory_sha, 'source_manifest_sha256': config['source_manifest_sha256']},
              f'{run}:runtime_manifest_and_verified_inputs')
        check(metadata['selected_samples'] == local_metadata['selected_samples']
              and metadata['cycle_orders'] == local_metadata['cycle_orders'], f'{run}:same_30_identities_and_orders')
        check(metadata['scopes'] == local_metadata['scopes']
              and metadata['cache_policy'] == local_metadata['cache_policy']
              and metadata['quantile_method'] == local_metadata['quantile_method'], f'{run}:same_timing_scopes')
        check(len(metadata['models']) == 2, f'{run}:two_selected_models')
        for descriptor, model in zip(config['detectors'], metadata['models'], strict=True):
            training = json.loads((root / 'results/metrics' / descriptor['run'] / 'run_metadata.json').read_bytes())
            checkpoint = model['checkpoint']
            check(model['strict_state_dict_loaded'] is True and model['model'] == training['model']
                  and model['settings'] == training['settings'] and model['colab_versions'] == training['versions']
                  and model['event_representation'] == config['event_representation']
                  and checkpoint['run_signature'] == training['run_signature']
                  and all(checkpoint[a] == descriptor[b] for a, b in (
                      ('archive', 'archive_file'), ('archive_sha256', 'archive_sha256'),
                      ('member', 'member'), ('sha256', 'checkpoint_sha256'), ('epoch', 'epoch'))),
                  f"{run}:{descriptor['model']}:checkpoint_training_metadata")
            if run == 'detection_latency_t4_gpu':
                check(0 < model['inference_peak_allocated_bytes'] <= model['inference_peak_reserved_bytes']
                      < metadata['hardware']['gpu_total_bytes']
                      and model['inference_peak_scope'].endswith('not training'),
                      f"{run}:{descriptor['model']}:inference_memory_scope")
        summary_keys = {(row['method'], row['device'], row['stage']) for row in summary}
        expected_summary = {(method, 'cuda' if run.endswith('gpu') and method != 'baseline_active_regions' else 'cpu', stage)
                            for method in methods for stage in STAGES}
        check(summary_keys == expected_summary and len(summary_keys) == len(summary), f'{run}:all_stages_once')
        for method in methods:
            device = 'cuda' if run.endswith('gpu') and method != 'baseline_active_regions' else 'cpu'
            measured = [row for row in raw if row['method'] == method]
            expected_order = [(key(metadata['selected_samples'][index]), cycle)
                              for cycle, order in enumerate(metadata['cycle_orders'], start=1) for index in order]
            check([(key(row), int(row['cycle'])) for row in measured] == expected_order,
                  f'{run}:{method}:90_requests_in_seeded_order')
            check(all(row['device'] == device and row['split'] == 'validation'
                      and int(row['batch_size']) == 1 and int(row['window_us']) == 10000 and int(row['seed']) == 42
                      for row in measured), f'{run}:{method}:device_window_split')
            numeric = np.array([[float(row[stage]) for stage in STAGES] for row in measured])
            check(np.isfinite(numeric).all() and (numeric >= 0).all()
                  and np.allclose(numeric[:, -1], 10 + numeric[:, -2], rtol=0, atol=1e-9)
                  and np.all(numeric[:, -2] + 1e-8 >= numeric[:, :7].sum(axis=1)),
                  f'{run}:{method}:finite_timings_and_effective_latency')
            for row in measured:
                reference_row = reference[(method, *key(row), int(row['cycle']))]
                for name in ('raw_event_count', 'event_count', 'dropped_event_count', 'prediction_count'):
                    if int(row[name]) != int(reference_row[name]):
                        raise ValueError(f'Different selected events/prediction counts: {run}/{method}/{key(row)}/{name}')
            check(True, f'{run}:{method}:events_and_prediction_counts_match_local')
            for row in [item for item in summary if item['method'] == method]:
                values = np.array([float(item[row['stage']]) for item in measured])
                median, p95 = float(np.median(values)), float(np.percentile(values, 95, method='linear'))
                maximum_delta = max(maximum_delta, abs(median - float(row['median_ms'])), abs(p95 - float(row['p95_ms'])))
                check(math.isclose(median, float(row['median_ms']), rel_tol=1e-12, abs_tol=1e-12)
                      and math.isclose(p95, float(row['p95_ms']), rel_tol=1e-12, abs_tol=1e-12)
                      and all(row[name] == str(value) for name, value in (
                          ('measurement_count', 90), ('sample_count', 30), ('repeats', 3), ('warmup', 10), ('batch_size', 1)))
                      and row['status'] == 'MEASURED', f"{run}:{method}:{row['stage']}:recomputed_quantiles")
                verified_summaries.append({'run': run, **row})
            log_name = 'latency_gpu.log' if run.endswith('gpu') else 'latency_colab_cpu.log'
            log = payloads[f'detection_latency_logs/{log_name}'].decode('utf-8')
            check(f'{method}: warm-up 10 pipeline requests' in log and f'{method}: 90/90 measured requests' in log,
                  f'{run}:{method}:completed_log')
    gpu, cpu = metas['detection_latency_t4_gpu'], metas['detection_latency_colab_cpu']
    check(all(gpu['hardware'][name] == cpu['hardware'][name] for name in (
        'hostname', 'cpu_name', 'logical_cpus', 'physical_ram_bytes', 'platform'))
          and gpu['versions'] == cpu['versions'], 'same_colab_host_and_software_for_cpu_gpu')
    check(gpu['hardware']['gpu_name'] == 'Tesla T4' and gpu['device'] == 'cuda' and cpu['device'] == 'cpu',
          'actual_t4_and_cpu_devices')
    check(all('Traceback (most recent call last)' not in raw.decode('utf-8')
              for name, raw in payloads.items() if name.endswith('.log')), 'no_log_traceback')
    check('Successfully installed hdf5plugin-7.1.0' in payloads['detection_latency_logs/installation.log'].decode('utf-8'),
          'hdf5plugin_installation_completed')
    output = root / 'results/metrics/colab_detection_latency'
    for name, raw in payloads.items():
        save_original(output / name, raw)
    cached = root / 'data/derived/phase5_colab_latency/source_export.zip'
    save_original(cached, Path(args.archive).read_bytes())
    report = {'status': 'PASS', 'verified_utc': datetime.now(timezone.utc).isoformat(),
        'archive': {'source_path': str(Path(args.archive).resolve()), 'bytes': Path(args.archive).stat().st_size,
                    'sha256': sha256_file(args.archive), 'cached_path': cached.relative_to(root).as_posix()},
        'checks': checks, 'summary_rows_recomputed': 50, 'quantile_values_recomputed': 100,
        'maximum_absolute_quantile_delta': maximum_delta, 'colab_requests_verified': 450,
        'sample_count': 30, 'sequence_count': 1, 'seed_count': 1, 'gpu_measurements_per_detector': 90,
        'same_cpu_gpu_host': True, 'config_sha256': config_sha, 'benchmark_script_sha256': script_sha,
        'verification_script_sha256': sha256_file(__file__), 'kit_sha256': sha256_file(kit_path),
        'verification_versions': {'python': platform.python_version(), 'numpy': np.__version__},
        'files': [{'path': (output / name).relative_to(root).as_posix(), 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()}
                  for name, raw in payloads.items()],
        'verified_summary': verified_summaries,
        'scope': 'Verify archived measurements, input identities and provenance. No inference/training or test tuning. OS cache uncontrolled; stage couplings unchanged.',
        'limitations': ['30 distinct validation images repeated three times; not 90 independent images',
                        'One seed and one sequence', 'Training peak memory not measured; new peaks are inference-only',
                        'I/O and slicing coupled; model includes native resize and NMS',
                        'Long CPU-Colab tails are retained; their cause is not established'],
        'git_hash': 'not_available'}
    destination = root / 'results/reports/phase5_colab_latency_verification.json'
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'verified_requests': 450,
                      'quantile_values_recomputed': 100, 'maximum_absolute_quantile_delta': maximum_delta}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--archive', type=Path, required=True)
    verify(parser.parse_args())
