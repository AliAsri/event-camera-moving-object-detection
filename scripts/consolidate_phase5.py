"""Consolidate existing detection/stereo CSVs without rerunning inference."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')
ALIASES = {'active_regions': METHODS[0], 'ssdlite320_lr0p005': METHODS[1],
           'fasterrcnn_lr0p001': METHODS[2]}
NAMES = {METHODS[0]: 'Régions actives', METHODS[1]: 'SSDLite', METHODS[2]: 'Faster R-CNN'}
NAMES['event_time_surface_SGBM'] = 'SGBM stéréo'
METRICS = ('TP', 'FP', 'FN', 'precision', 'recall', 'F1', 'mean_iou', 'AP50')
AREAS = ('small', 'medium', 'large')
SUMMARY_COLUMNS = ('method', 'device', 'window_us', 'stage', 'median_ms', 'p95_ms',
                   'measurement_count', 'sample_count', 'repeats', 'warmup', 'batch_size',
                   'status', 'metadata_ref')
WINDOWS_US = (5000, 10000, 20000)
LATENCY_STAGES = ('read_slice_ms', 'map_io_ms', 'rectification_ms', 'representation_ms',
                  'transfer_ms', 'model_ms', 'postprocess_ms', 'evaluation_ms',
                  'total_calc_ms', 'estimated_effective_ms')
WINDOW_METRIC_COLUMNS = ('source_status', 'method', 'split', 'sequence', 'examples', 'gt_count',
    'window_us', 'c_max', 'tau_us', 'score_threshold', 'ap_score_threshold', 'seed', 'seed_count',
    'device', 'status', 'metric_origin', 'metadata_ref', *METRICS, 'config_ref', 'git_hash', 'scope',
    'reference_window_us', 'sequence_count', 'timestamps_ref', 'timestamp_min_us', 'timestamp_max_us')


def read_csv(path, required=()):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = sorted(set(required) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f'Missing columns in {path}: {missing}')
        return list(reader)


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def source_record(root, path):
    path = Path(path).resolve()
    return {'path': path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path),
            'sha256': file_sha(path), 'bytes': path.stat().st_size}


def detection_row(row, *, split, scope, config, metadata_ref, manifest_rows):
    """Copy already pooled metric fields; never average sequence AP or ratios."""
    method = ALIASES.get(row['method'], row['method'])
    if method not in METHODS:
        raise ValueError(f'Unexpected method: {method}')
    sequence = 'ALL' if scope == 'global' else row['sequence']
    selected = [sample for sample in manifest_rows if sample['split'] == split
                and (sequence == 'ALL' or sample['sequence'] == sequence)]
    images = int(row.get('image_count', row.get('examples', 0)))
    if images != len(selected):
        raise ValueError(f'Image count mismatch for {method}/{split}/{sequence}')
    return {'status': 'COMPLETE', 'dataset': 'DSEC-MOD', 'split': split, 'scope': scope,
            'method': method, 'sequence': sequence, 'image_count': images,
            'sequence_count': len({sample['sequence'] for sample in selected}), 'seed': config['seed'],
            'seed_count': 1, 'window_us': config['event_representation']['window_us'],
            'tau_us': config['event_representation']['tau_us'],
            'c_max': config['event_representation']['c_max'], 'image_height': 480, 'image_width': 640,
            'coordinate_frame': 'event_left_rectified', 'score_threshold': row['score_threshold'],
            'ap_score_threshold': config['evaluation']['ap_score_threshold'],
            **{key: row[key] for key in METRICS},
            'timestamp_min_us': min(sample['t_end_us'] for sample in selected),
            'timestamp_max_us': max(sample['t_end_us'] for sample in selected),
            'timestamps_ref': 'results/reports/dsec_mod_timestamp_mapping.csv',
            'event_count': '', 'event_count_status': 'NOT_RECORDED',
            'git_hash': 'not_available', 'config_ref': 'configs/phase4_final_evaluation.json',
            'metadata_ref': metadata_ref}


def area_rows(summary, source):
    result = []
    for area in AREAS:
        record = {key: value for key, value in summary.items() if key not in METRICS}
        record.update(area=area, area_thresholds_px2='253;918',
                      gt_count=source[f'{area}_gt_count'], TP=source[f'{area}_TP'],
                      recall=source[f'{area}_recall'], AP50=source[f'{area}_AP50'])
        result.append(record)
    return result


def consolidate_detection(root, config, manifest):
    val_path = root / 'results/metrics/phase4_validation_comparison.csv'
    area_path = root / 'results/metrics/phase4_validation_area_bins.csv'
    test_path = root / 'results/metrics/final_detection_evaluation/metrics.csv'
    validation = read_csv(val_path, ('method', 'sequence', 'examples', *METRICS))
    val_areas = read_csv(area_path, ('method', 'area', 'gt_count', 'TP', 'recall', 'AP50'))
    test = read_csv(test_path, ('method', 'sequence', 'image_count', *METRICS))
    if len(validation) != 3 or len(val_areas) != 9 or len(test) != 18:
        raise ValueError('Expected 3 validation summaries, 9 validation area rows, 18 test rows.')
    global_rows, sequence_rows, bins = [], [], []
    for row in validation:
        areas = [item for item in val_areas if item['method'] == row['method']]
        if {item['area'] for item in areas} != set(AREAS):
            raise ValueError('Validation area rows must cover all three sizes once.')
        wide = {f'{item["area"]}_{key}': item[key] for item in areas
                for key in ('gt_count', 'TP', 'recall', 'AP50')}
        for scope, destination in (('global', global_rows), ('sequence', sequence_rows)):
            record = detection_row(row, split='validation', scope=scope, config=config,
                metadata_ref='results/reports/phase4_validation_comparison.json', manifest_rows=manifest)
            destination.append(record)
            bins.extend(area_rows(record, wide))
    for row in test:
        scope = 'global' if row['sequence'] == 'ALL' else 'sequence'
        record = detection_row(row, split='test', scope=scope, config=config,
            metadata_ref='results/metrics/final_detection_evaluation/final_evaluation.json', manifest_rows=manifest)
        (global_rows if scope == 'global' else sequence_rows).append(record)
        bins.extend(area_rows(record, row))
    return global_rows, sequence_rows, bins, [val_path, area_path, test_path]


def consolidate_stereo(root):
    sequence_path = root / 'results/metrics/phase3_sequence_metrics.csv'
    frame_path = root / 'results/metrics/phase3_per_timestamp.csv'
    rows = read_csv(sequence_path, ('sequence', 'window_us', 'gt_valid_pct', 'pred_valid_pct',
                                  'intersection_count', 'mae_px', 'depth_mae_m'))
    frames = read_csv(frame_path, ('sequence', 'window_us', 'end_us', 'left_events_raw', 'right_events_raw'))
    for row in rows:
        selected = [item for item in frames if item['sequence'] == row['sequence']
                    and item['window_us'] == row['window_us']]
        if len(selected) != int(row['evaluated_frames']):
            raise ValueError('Stereo frame count differs from sequence summary.')
        row.update(status='COMPLETE', dataset='DSEC', split='train_case_study', seed_count=1,
                   sequence_count=1, git_hash='not_available',
                   metadata_ref='results/reports/phase3_metadata.json',
                   config_ref='results/reports/phase3_config.json',
                   per_timestamp_ref='results/metrics/phase3_per_timestamp.csv',
                   timestamp_min_us=min(int(item['end_us']) for item in selected),
                   timestamp_max_us=max(int(item['end_us']) for item in selected),
                   left_events_raw_sum=sum(int(item['left_events_raw']) for item in selected),
                   right_events_raw_sum=sum(int(item['right_events_raw']) for item in selected),
                   event_count_aggregation='sum of observed windows; overlapping windows may repeat events')
    return rows, [sequence_path, frame_path]


def complete_latency_metadata(root, summary_path, reference):
    """Resolve a CSV's metadata and reject partial or explicitly excluded runs."""
    metadata = Path(reference)
    metadata = metadata if metadata.is_absolute() else root / metadata
    if not metadata.is_file():
        metadata = Path(summary_path).parent / Path(reference).name
    if not metadata.is_file():
        raise FileNotFoundError(f'Latency metadata not found: {reference}')
    record = json.loads(metadata.read_bytes())
    if record.get('exclude_from_consolidation') is True:
        raise ValueError(f'Latency run is explicitly excluded from consolidation: {metadata}')
    if record.get('status') != 'COMPLETE':
        raise ValueError(f'Latency metadata must be COMPLETE before consolidation: {metadata}')
    return metadata


def require_latency_counts(samples, repeats, measurements, warmup):
    values = tuple(int(value) for value in (samples, repeats, measurements, warmup))
    if min(values) < 1 or values[0] * values[1] != values[2]:
        raise ValueError('Latency summaries require complete sample/repeat counts and positive warm-up.')


def load_latency(paths, root):
    rows, sources = [], []
    for path in paths:
        path = Path(path)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        source_rows = read_csv(path, SUMMARY_COLUMNS)
        for row in source_rows:
            record = {key: row[key] for key in SUMMARY_COLUMNS}
            if record['status'] not in ('COMPLETE', 'MEASURED'):
                continue
            if (int(record['batch_size']) != 1 or int(record['measurement_count']) <= 0
                    or int(record['warmup']) <= 0):
                raise ValueError('Latency summaries require measured batch-one samples and warm-up.')
            require_latency_counts(record['sample_count'], record['repeats'],
                                   record['measurement_count'], record['warmup'])
            if any(not np.isfinite(float(record[key])) or float(record[key]) < 0
                   for key in ('median_ms', 'p95_ms')):
                raise ValueError('Latency values must be finite, nonnegative milliseconds.')
            metadata = complete_latency_metadata(root, path, record['metadata_ref'])
            record['metadata_ref'] = source_record(root, metadata)['path']
            record['summary_ref'] = source_record(root, path)['path']
            record['machine_ref'] = record['metadata_ref']
            rows.append(record)
            sources.append(metadata)
        sources.append(Path(path))
    return rows, sources


def duel_summary_selectors(root, paths, cpu_path=None, gpu_path=None):
    """Bind explicit duel sources to the supplied summary CSVs, never to their scores."""
    def resolve(path):
        path = Path(path)
        return (path if path.is_absolute() else root / path).resolve()
    inputs = {resolve(path) for path in paths}
    selectors = {}
    for role, path in (('cpu', cpu_path), ('gpu', gpu_path)):
        if path is not None:
            resolved = resolve(path)
            if resolved not in inputs:
                raise ValueError(f'--duel-{role}-summary must also be an input --latency-summary.')
            selectors[role] = source_record(root, resolved)['path']
    return selectors


def role_latency_rows(latency, method, role, stage, source=None):
    return [row for row in latency if row['method'] == method and row['stage'] == stage
            and int(row['window_us']) == 10000
            and ((row['device'].startswith('cuda')) if role == 'gpu' else row['device'] == 'cpu')
            and (source is None or row['summary_ref'] == source)]


def load_window_validation(root):
    """Read the separate validation diagnostic only after its complete receipt."""
    csv_path = root / 'results/metrics/phase5_window_sensitivity.csv'
    report_path = root / 'results/reports/phase5_window_sensitivity.json'
    config_path = root / 'configs/phase5_window_sensitivity.json'
    if not report_path.is_file():
        return [], [], 'NOT_RUN'
    report = json.loads(report_path.read_bytes())
    if report.get('status') != 'COMPLETE':
        return [], [], report.get('status', 'NOT_RUN')
    config = json.loads(config_path.read_bytes())
    frozen_path = root / 'configs/phase4_final_evaluation.json'
    if (report.get('posthoc_validation_diagnostic_after_frozen_official_test') is not True
            or report.get('checkpoint_or_threshold_selection_performed') is not False
            or report.get('test_evaluation') != 'NOT_RUN' or config.get('split') != 'validation'
            or config.get('training_enabled') is not False):
        raise ValueError('Window sensitivity must remain a validation-only diagnostic without selection or training.')
    if (file_sha(config_path) != report['config_sha256']
            or file_sha(frozen_path) != report['frozen_config_sha256']
            or file_sha(csv_path) != report['output_csv_sha256']):
        raise ValueError('Window sensitivity source or frozen-configuration checksum differs.')
    rows = read_csv(csv_path, ('method', 'split', 'sequence', 'examples', 'gt_count', 'window_us',
                               'status', 'metric_origin', 'metadata_ref', *METRICS))
    expected = {(method, window) for method in METHODS for window in WINDOWS_US}
    observed = [(row['method'], int(row['window_us'])) for row in rows]
    if len(rows) != 9 or set(observed) != expected:
        raise ValueError('Window sensitivity requires nine unique method/window groups at 5, 10 and 20 ms.')
    original = read_csv(root / 'results/metrics/phase4_validation_comparison.csv')
    reference = {ALIASES.get(row['method'], row['method']): row for row in original}
    for row in rows:
        window = int(row['window_us'])
        origin = 'COPIED_ORIGINAL_VALIDATION_NO_REPLAY' if window == 10000 else 'NEW_VALIDATION_INFERENCE'
        if (row['status'] != 'COMPLETE' or row['split'] != 'validation'
                or row['sequence'] != config['sequence'] or int(row['examples']) != config['expected_examples']
                or row['metric_origin'] != origin or int(row['TP']) + int(row['FN']) != int(row['gt_count'])):
            raise ValueError('Window diagnostic rows must retain complete validation samples and their metric origin.')
        if window == 10000 and any(float(row[key]) != float(reference[row['method']][key]) for key in METRICS):
            raise ValueError('The copied 10 ms reference differs from the original validation scores.')
        row.update(config_ref=config_path.relative_to(root).as_posix(),
                   metadata_ref=report_path.relative_to(root).as_posix(), git_hash=report['git_hash'],
                   scope='POSTHOC_VALIDATION_ONLY_AFTER_FROZEN_OFFICIAL_TEST',
                   reference_window_us=10000, sequence_count=1,
                   timestamps_ref='results/reports/dsec_mod_timestamp_mapping.csv',
                   timestamp_min_us=min(sample['t_end_us'] for sample in report['samples']),
                   timestamp_max_us=max(sample['t_end_us'] for sample in report['samples']))
    return rows, [csv_path, report_path, config_path], 'COMPLETE'


def load_window_latency(root):
    path = root / 'results/metrics/phase5_window_latency_cpu/latency_summary.csv'
    metadata_path = path.parent / 'latency_metadata.json'
    if not metadata_path.is_file():
        return [], [], 'NOT_RUN'
    metadata = json.loads(metadata_path.read_bytes())
    if metadata.get('status') != 'COMPLETE':
        return [], [], metadata.get('status', 'NOT_RUN')
    if (metadata.get('source_status') != 'REAL_DSEC_MOD_VALIDATION_WINDOW_SENSITIVITY_LATENCY'
            or tuple(metadata.get('actual_windows_us', [])) != WINDOWS_US
            or metadata.get('test_evaluation') != 'NOT_RUN'
            or metadata.get('config_sha256') != file_sha(root / 'configs/phase4_final_evaluation.json')):
        raise ValueError('Window latency must retain its validation-only scope and frozen 10 ms training configuration.')
    rows, sources = load_latency([path], root)
    expected = {(method, window, stage) for method in METHODS for window in WINDOWS_US for stage in LATENCY_STAGES}
    observed = [(row['method'], int(row['window_us']), row['stage']) for row in rows]
    if len(rows) != 90 or set(observed) != expected or any(row['device'] != 'cpu' for row in rows):
        raise ValueError('Window latency requires 90 unique CPU method/window/stage groups at 5, 10 and 20 ms.')
    selected_sequences = {sample['sequence'] for sample in metadata['selected_samples']}
    for row in rows:
        row.update(split='validation', scope='POSTHOC_VALIDATION_WINDOW_LATENCY',
                   config_ref='configs/phase4_final_evaluation.json', seed=metadata['seed'],
                   seed_count=metadata['seed_count'], sequence_count=metadata['sequence_count'],
                   sequence=next(iter(selected_sequences)) if len(selected_sequences) == 1 else 'ALL')
    return rows, sources, 'COMPLETE'


def load_stereo_latency(path, root):
    """Convert the independent stereo benchmark's wide summary to long rows."""
    if path is None:
        return [], []
    required = ('method', 'device', 'sequence', 'window_us', 'sample_count',
                'repeat_count', 'measurement_count', 'warmup_count', 'status', 'metadata_ref')
    rows = read_csv(path, required)
    result, sources = [], [Path(path)]
    for row in rows:
        if row['status'] not in ('COMPLETE', 'MEASURED'):
            continue
        require_latency_counts(row['sample_count'], row['repeat_count'],
                               row['measurement_count'], row['warmup_count'])
        metadata = complete_latency_metadata(root, path, row['metadata_ref'])
        metadata_ref = source_record(root, metadata)['path']
        sources.append(metadata)
        stages = [key[:-len('_median_ms')] for key in row if key.endswith('_median_ms')]
        for stage in stages:
            median, p95 = row[f'{stage}_median_ms'], row[f'{stage}_p95_ms']
            missing_quantiles = median == '' and p95 == ''
            if missing_quantiles and stage not in ('map_io', 'map_io_ms'):
                raise ValueError('Only setup-only map I/O can omit stereo latency quantiles.')
            if (not missing_quantiles and any(not np.isfinite(float(value)) or float(value) < 0
                                             for value in (median, p95))):
                raise ValueError('Stereo latency must contain finite nonnegative milliseconds.')
            result.append({'method': row['method'], 'device': row['device'], 'sequence': row['sequence'],
                'window_us': row['window_us'], 'stage': stage, 'median_ms': median, 'p95_ms': p95,
                'sample_count': row['sample_count'], 'repeats': row['repeat_count'],
                'measurement_count': row['measurement_count'], 'warmup': row['warmup_count'],
                'status': 'NOT_PER_REQUEST' if missing_quantiles else row['status'],
                'metadata_ref': metadata_ref,
                'summary_ref': source_record(root, path)['path']})
    return result, sources


def audit_output_columns(root, paths):
    """List missing traceability columns/references rather than silently filling them."""
    audit = []
    for path in paths:
        rows = read_csv(path)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            columns = next(csv.reader(stream))
        if 'duel' in path.name:
            required = {'method', 'seed', 'seed_count', 'window_us', 'git_hash', 'config_ref',
                        'training_metadata_ref', 'latency_results_ref', 'checkpoint_size_status', 'training_peak_status'}
            reference_keys = ('config_ref', 'training_metadata_ref', 'latency_results_ref')
            metadata_key, metadata_required = 'training_metadata_ref', {'hardware', 'versions', 'settings', 'model', 'git_hash'}
        elif 'latency' in path.name:
            required = {'method', 'device', 'window_us', 'stage', 'median_ms', 'p95_ms',
                        'measurement_count', 'sample_count', 'repeats', 'warmup', 'status', 'metadata_ref'}
            reference_keys = ('metadata_ref', 'summary_ref')
            metadata_key, metadata_required = 'metadata_ref', {'hardware', 'versions', 'seed', 'git_hash'}
        else:
            required = {'seed', 'seed_count', 'sequence', 'window_us', 'git_hash', 'config_ref', 'metadata_ref',
                        'timestamp_min_us', 'timestamp_max_us'}
            reference_keys = ('config_ref', 'metadata_ref', 'timestamps_ref', 'per_timestamp_ref')
            metadata_key, metadata_required = 'metadata_ref', set()
        missing = sorted(required - set(columns))
        missing_refs = sorted({row[key] for row in rows for key in reference_keys
                               if key in row and row[key] and not (root / row[key]).is_file()})
        missing_values = sorted({key for row in rows for key in required if key in row and row[key] == ''})
        if 'latency' in path.name:
            # Cached setup-only steps are intentionally not zero-valued requests.
            missing_values = sorted({key for row in rows for key in required if key in row and row[key] == ''
                                     and not (row['status'] == 'NOT_PER_REQUEST' and key in ('median_ms', 'p95_ms'))})
        metadata_gaps = []
        for reference in sorted({row[metadata_key] for row in rows if metadata_key in row}):
            metadata_path = root / reference
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_bytes())
                missing_keys = sorted(metadata_required - set(metadata))
                if missing_keys:
                    metadata_gaps.append({'metadata_ref': reference, 'missing_keys': missing_keys})
        audit.append({'csv': path.relative_to(root).as_posix(), 'missing_columns': missing,
                      'missing_reference_files': missing_refs, 'empty_required_fields': missing_values,
                      'metadata_missing_keys': metadata_gaps,
                      'status': ('NOT_RUN' if not rows else 'PASS')
                                if not (missing or missing_refs or missing_values or metadata_gaps) else 'MISSING_FIELDS'})
    return audit


def training_memory(epochs):
    """Read actual epoch counters, keeping allocated training and epoch reserve separate."""
    fields = ('training_peak_gpu_allocated_bytes', 'epoch_peak_gpu_allocated_bytes',
              'epoch_peak_gpu_reserved_bytes')
    result = {'training_peak_allocated_bytes': '', 'epoch_peak_allocated_bytes': '',
              'epoch_peak_reserved_bytes': '', 'training_peak_status': 'NOT_MEASURED',
              'training_peak_scope': 'No epoch GPU memory counters in the source log'}
    if not any(key in row for row in epochs for key in fields):
        return result
    peaks = []
    for row in epochs:
        try:
            values = tuple(int(row[key]) for key in fields)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Epoch GPU memory counters must be complete integer byte counts') from error
        if not 0 < values[0] <= values[1] <= values[2]:
            raise ValueError('GPU memory counters must satisfy 0 < training <= epoch allocated <= epoch reserved')
        peaks.append(values)
    result.update(training_peak_allocated_bytes=max(row[0] for row in peaks),
                  epoch_peak_allocated_bytes=max(row[1] for row in peaks),
                  epoch_peak_reserved_bytes=max(row[2] for row in peaks),
                  training_peak_status='MEASURED_PYTORCH_ALLOCATED',
                  training_peak_scope='Maximum over recorded complete training epochs after CUDA counter reset; '
                  'training counter read before validation; includes resident tensors, not total device/driver memory')
    return result


def detector_duel(root, config, global_rows, latency, checkpoint_dir, *, duel_summaries=None):
    trials = read_csv(root / 'results/metrics/phase4_detector_trials.csv')
    result, sources = [], []
    duel_summaries = duel_summaries or {}
    for descriptor in config['detectors']:
        run = descriptor['run']
        metadata_path = root / 'results/metrics' / run / 'run_metadata.json'
        epochs_path = root / 'results/metrics' / run / 'epochs.csv'
        metadata = json.loads(metadata_path.read_bytes())
        epochs = read_csv(epochs_path, ('epoch_seconds',))
        trial = next(item for item in trials if item['trial'] == run)
        if metadata['settings']['model'] != descriptor['model']:
            raise ValueError('Selected model metadata differs from frozen descriptor.')
        archive = checkpoint_dir / descriptor['archive_file']
        checkpoint_bytes, size_status = '', 'ARCHIVE_NOT_FOUND'
        logs_status = 'LOCAL_LOGS_ARCHIVE_NOT_FOUND'
        if archive.is_file():
            if file_sha(archive) != descriptor['archive_sha256']:
                raise ValueError(f'Selected checkpoint archive checksum mismatch: {archive}')
            with zipfile.ZipFile(archive) as opened:
                checkpoint_bytes = opened.getinfo(descriptor['member']).file_size
                prefix = descriptor['member'].rsplit('/', 1)[0]
                for name, path in (('run_metadata.json', metadata_path), ('epochs.csv', epochs_path)):
                    if opened.read(f'{prefix}/{name}') != path.read_bytes():
                        raise ValueError(f'Selected training log differs from its verified archive: {name}')
            size_status = 'VERIFIED_ARCHIVE_MEMBER_LENGTH'
            logs_status = 'VERIFIED_SELECTED_ARCHIVE_BYTES'
        val = next(row for row in global_rows if row['method'] == descriptor['model'] and row['split'] == 'validation')
        test = next(row for row in global_rows if row['method'] == descriptor['model'] and row['split'] == 'test')
        record = {'method': descriptor['model'], 'run': run, 'learning_rate': descriptor['learning_rate'],
                  'selected_epoch': descriptor['epoch'], 'seed': config['seed'], 'seed_count': 1,
                  'model_input_height': 320 if descriptor['model'] == 'ssdlite320' else 480,
                  'model_input_width': 320 if descriptor['model'] == 'ssdlite320' else 640,
                  'evaluation_height': 480, 'evaluation_width': 640,
                  'num_parameters': metadata['model']['num_parameters'],
                  'checkpoint_bytes': checkpoint_bytes, 'checkpoint_size_status': size_status,
                  'checkpoint_sha256': descriptor['checkpoint_sha256'],
                  'training_recorded_epoch_seconds': sum(float(item['epoch_seconds']) for item in epochs),
                  'training_duration_scope': 'sum of recorded full epochs, excludes unrecorded partial epochs and interruptions',
                  'training_sessions': trial['sessions'],
                  **training_memory(epochs), 'training_memory_ref': epochs_path.relative_to(root).as_posix(),
                  'training_logs_verification': logs_status,
                  'validation_AP50': val['AP50'], 'test_AP50': test['AP50'],
                  'test_precision': test['precision'], 'test_recall': test['recall'], 'test_F1': test['F1'],
                  'score_threshold': test['score_threshold'],
                  'window_us': test['window_us'], 'training_metadata_ref': metadata_path.relative_to(root).as_posix(),
                  'config_ref': 'configs/phase4_final_evaluation.json', 'git_hash': metadata['git_hash'],
                  'latency_results_ref': 'results/metrics/phase5_latency.csv',
                  'gpu_inference_peak_allocated_bytes': '', 'gpu_inference_peak_reserved_bytes': '',
                  'gpu_inference_peak_scope': '', 'gpu_inference_peak_status': 'NOT_MEASURED'}
        for label in ('cpu', 'gpu'):
            source = duel_summaries.get(label)
            selected = role_latency_rows(latency, descriptor['model'], label, 'total_calc_ms', source)
            if source is not None and len(selected) != 1:
                raise ValueError(f'Explicit {label} summary requires exactly one 10 ms total_calc_ms row '
                                 f'for {descriptor["model"]}; found {len(selected)}.')
            record.update({f'{label}_latency_median_ms': '', f'{label}_latency_p95_ms': '',
                           f'{label}_latency_status': 'NOT_RUN', f'{label}_latency_machine_ref': '',
                           f'{label}_latency_summary_ref': '',
                           f'{label}_latency_selection': 'EXPLICIT_SOURCE' if source else 'UNIQUE_SOURCE_ONLY',
                           f'{label}_model_median_ms': '', f'{label}_model_p95_ms': '',
                           f'{label}_model_status': 'NOT_RUN'})
            if len(selected) == 1:
                item = selected[0]
                record.update({f'{label}_latency_median_ms': item['median_ms'],
                               f'{label}_latency_p95_ms': item['p95_ms'],
                               f'{label}_latency_status': 'COMPLETE',
                               f'{label}_latency_machine_ref': item['machine_ref'],
                               f'{label}_latency_summary_ref': item['summary_ref']})
                model_stage = role_latency_rows(latency, descriptor['model'], label, 'model_ms', item['summary_ref'])
                if source is not None and len(model_stage) != 1:
                    raise ValueError(f'Explicit {label} summary requires exactly one 10 ms model_ms row '
                                     f'for {descriptor["model"]}; found {len(model_stage)}.')
                if len(model_stage) == 1:
                    record.update({f'{label}_model_median_ms': model_stage[0]['median_ms'],
                                   f'{label}_model_p95_ms': model_stage[0]['p95_ms'],
                                   f'{label}_model_status': 'COMPLETE'})
                elif len(model_stage) > 1:
                    record[f'{label}_model_status'] = 'MULTIPLE_RUNS_SEE_LATENCY_CSV'
                if label == 'gpu':
                    gpu_metadata = json.loads((root / item['machine_ref']).read_bytes())
                    models = [model for model in gpu_metadata.get('models', [])
                              if model.get('settings', {}).get('model') == descriptor['model']
                              and model.get('checkpoint', {}).get('sha256') == descriptor['checkpoint_sha256']]
                    peak_keys = ('inference_peak_allocated_bytes', 'inference_peak_reserved_bytes', 'inference_peak_scope')
                    if len(models) == 1 and all(key in models[0] for key in peak_keys):
                        record.update({f'gpu_{key}': models[0][key] for key in peak_keys})
                        record['gpu_inference_peak_status'] = 'MEASURED_INFERENCE_NOT_TRAINING'
            elif len(selected) > 1:
                record[f'{label}_latency_status'] = 'MULTIPLE_RUNS_SEE_LATENCY_CSV'
        result.append(record)
        sources.extend([metadata_path, epochs_path])
    return result, sources


def generate_tables_and_figures(root):
    """Read the generated CSVs so figures/tables never contain hand-entered scores."""
    global_rows = read_csv(root / 'results/metrics/phase5_detection_global.csv')
    stereo = read_csv(root / 'results/metrics/phase5_stereo_sequences.csv')
    lines = ['# Phase 5 — tableaux techniques générés', '',
             'Sources : CSV `results/metrics/phase5_*`. Métriques de détection en pourcentage.', '',
             '| Split | Méthode | Images | AP50 (%) | Précision (%) | Rappel (%) | F1 (%) |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in global_rows:
        scores = ' | '.join(f'{100 * float(row[key]):.4f}' for key in ('AP50', 'precision', 'recall', 'F1'))
        lines.append(f"| {row['split']} | {NAMES[row['method']]} | {row['image_count']} | {scores} |")
    lines += ['', 'Stéréo : étude de cas indépendante, erreurs sur intersection GT/prédiction valides.', '',
              '| Séquence | Fenêtre (ms) | MAE disparité (px) | RMSE disparité (px) | MAE profondeur (m) | GT valide (%) | SGBM valide (%) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in stereo:
        values = ' | '.join(f'{float(row[key]):.4f}' for key in ('mae_px', 'rmse_px', 'depth_mae_m', 'gt_valid_pct', 'pred_valid_pct'))
        lines.append(f"| {row['sequence']} | {float(row['window_us']) / 1000:g} | {values} |")
    lines += ['', 'Les CSV de latence distinguent les séries de mesures et les étapes. '
              'Deux séries peuvent provenir de la même machine. Les valeurs manquantes '
              'restent vides avec un statut explicite. Une seule seed a été exécutée.', '']
    for filename, title in (('phase5_latency.csv', 'Latence détection'),
                            ('phase5_stereo_latency.csv', 'Latence stéréo')):
        measured = [row for row in read_csv(root / 'results/metrics' / filename)
                    if row['stage'] in ('total_calc_ms', 'total_calc') and row['median_ms'] != '']
        if not measured:
            continue
        references = sorted({row['metadata_ref'] for row in measured})
        series_ids = {reference: f'S{index + 1}' for index, reference in enumerate(references)}
        lines += [f'## {title}', '',
                  '| Méthode | Série | Device | Fenêtre (ms) | Calcul médian (ms) | Calcul p95 (ms) | Mesures |',
                  '|---|---|---|---:|---:|---:|---:|']
        for row in measured:
            lines.append(f"| {NAMES.get(row['method'], row['method'])} | {series_ids[row['metadata_ref']]} | "
                         f"{row['device']} | {float(row['window_us']) / 1000:g} | {float(row['median_ms']):.4f} | "
                         f"{float(row['p95_ms']):.4f} | {row['measurement_count']} |")
        lines += ['', *[f"- Série {series_ids[reference]} : `{reference}`" for reference in references], '']
    duel = read_csv(root / 'results/metrics/phase5_detector_duel.csv')
    lines += ['## Duel — sources de latence retenues', '',
              '| Méthode | Device | Modèle médian (ms) | Modèle p95 (ms) | Calcul médian (ms) | Calcul p95 (ms) |',
              '|---|---|---:|---:|---:|---:|']
    for row in duel:
        for role in ('cpu', 'gpu'):
            fields = [f'{role}_model_median_ms', f'{role}_model_p95_ms',
                      f'{role}_latency_median_ms', f'{role}_latency_p95_ms']
            values = ' | '.join(f'{float(row[key]):.4f}' if row[key] else 'NOT_RUN' for key in fields)
            lines.append(f"| {NAMES[row['method']]} | {role} | {values} |")
    lines += ['', *[f"- {role.upper()} : `{reference}`" for role in ('cpu', 'gpu')
                   for reference in sorted({row[f'{role}_latency_summary_ref'] for row in duel
                                             if row[f'{role}_latency_summary_ref']})], '',
              '| Méthode | Pic alloué inférence GPU (octets) | Pic réservé inférence GPU (octets) | Statut |',
              '|---|---:|---:|---|']
    for row in duel:
        lines.append(f"| {NAMES[row['method']]} | {row['gpu_inference_peak_allocated_bytes']} | "
                     f"{row['gpu_inference_peak_reserved_bytes']} | {row['gpu_inference_peak_status']} |")
    lines += ['', *[f"- Portée mémoire : {scope}" for scope in sorted({row['gpu_inference_peak_scope']
                  for row in duel if row['gpu_inference_peak_scope']})], '']
    lines.extend(window_tables(root))
    (root / 'results/reports/phase5_tables.md').write_text('\n'.join(lines), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    x = np.arange(len(METHODS))
    for ax, key in zip(axes, ('AP50', 'F1')):
        for offset, split in ((-.18, 'validation'), (.18, 'test')):
            values = [100 * float(next(row[key] for row in global_rows
                      if row['method'] == method and row['split'] == split)) for method in METHODS]
            ax.bar(x + offset, values, .36, label=split)
        ax.set_xticks(x, [NAMES[method] for method in METHODS], rotation=10)
        ax.set_ylabel(f'{key} (%)')
        ax.set_ylim(0, max(1, ax.get_ylim()[1]))
        ax.grid(axis='y', alpha=.25)
        ax.legend()
    fig.savefig(root / 'results/figures/phase5_detection_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    windows = [float(row['window_us']) / 1000 for row in stereo]
    axes[0].plot(windows, [float(row['mae_px']) for row in stereo], marker='o', label='MAE disparité (px)')
    axes[0].plot(windows, [float(row['rmse_px']) for row in stereo], marker='s', label='RMSE disparité (px)')
    axes[1].plot(windows, [float(row['gt_valid_pct']) for row in stereo], marker='o', label='GT valide')
    axes[1].plot(windows, [float(row['pred_valid_pct']) for row in stereo], marker='s', label='SGBM valide')
    axes[1].set_ylabel('Pixels (%)')
    for ax in axes:
        ax.set_xlabel('Fenêtre stéréo (ms)')
        ax.set_xticks(windows)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(root / 'results/figures/phase5_stereo_windows.png', dpi=180)
    plt.close(fig)
    plot_latency(root, root / 'results/metrics/phase5_latency.csv', 'phase5_detection_latency.png')
    plot_latency(root, root / 'results/metrics/phase5_stereo_latency.csv', 'phase5_stereo_latency.png')
    plot_duel_latency(root, duel)
    plot_window_sensitivity(root)


def window_tables(root):
    metrics = read_csv(root / 'results/metrics/phase5_window_validation.csv')
    latency = read_csv(root / 'results/metrics/phase5_window_latency.csv')
    lines = []
    if metrics:
        lines += ['## Fenêtres — diagnostic sur validation après le test figé', '',
                  'Les poids restent ceux entraînés à 10 ms et les seuils restent figés. '
                  'Le point 10 ms reprend les métriques de validation antérieures ; 5/20 ms utilisent de nouvelles inférences. '
                  'Ce diagnostic ne sélectionne aucun checkpoint ou seuil et ne modifie aucun score officiel du test.', '',
                  '| Méthode | Fenêtre (ms) | AP50 (%) | Précision (%) | Rappel (%) | F1 (%) | Origine |',
                  '|---|---:|---:|---:|---:|---:|---|']
        for row in metrics:
            scores = ' | '.join(f'{100 * float(row[key]):.4f}' for key in ('AP50', 'precision', 'recall', 'F1'))
            lines.append(f"| {NAMES[row['method']]} | {int(row['window_us']) / 1000:g} | {scores} | {row['metric_origin']} |")
        lines += ['', 'Source : `results/metrics/phase5_window_validation.csv` ; '
                  'métadonnées : `results/reports/phase5_window_sensitivity.json`.', '']
    if latency:
        lines += ['## Coût CPU des fenêtres — validation, série indépendante', '',
                  '| Méthode | Fenêtre (ms) | Calcul médian (ms) | Calcul p95 (ms) | Fenêtre + calcul médian estimé (ms) | Fenêtre + calcul p95 estimé (ms) |',
                  '|---|---:|---:|---:|---:|---:|']
        for method in METHODS:
            for window in WINDOWS_US:
                selected = [row for row in latency if row['method'] == method and int(row['window_us']) == window]
                total = next(row for row in selected if row['stage'] == 'total_calc_ms')
                effective = next(row for row in selected if row['stage'] == 'estimated_effective_ms')
                values = ' | '.join(f'{float(value):.4f}' for value in
                                    (total['median_ms'], total['p95_ms'], effective['median_ms'], effective['p95_ms']))
                lines.append(f'| {NAMES[method]} | {window / 1000:g} | {values} |')
        lines += ['', 'Source : `results/metrics/phase5_window_latency.csv`. '
                  'La durée de fenêtre est une composante estimée d’acquisition, distincte du calcul mesuré.', '']
    return lines


def plot_window_sensitivity(root):
    metrics = read_csv(root / 'results/metrics/phase5_window_validation.csv')
    if metrics:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        fig.suptitle('Validation — diagnostic des fenêtres après le test figé')
        for method in METHODS:
            selected = sorted((row for row in metrics if row['method'] == method), key=lambda row: int(row['window_us']))
            for ax, metric in zip(axes, ('AP50', 'F1')):
                ax.plot([int(row['window_us']) / 1000 for row in selected],
                        [100 * float(row[metric]) for row in selected], marker='o', label=NAMES[method])
                ax.set_ylabel(f'{metric} (%)')
        for ax in axes:
            ax.set_xlabel('Fenêtre d’observation (ms)')
            ax.set_xticks([window / 1000 for window in WINDOWS_US])
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.savefig(root / 'results/figures/phase5_window_validation.png', dpi=180)
        plt.close(fig)
    latency = read_csv(root / 'results/metrics/phase5_window_latency.csv')
    if latency:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        fig.suptitle('Validation — coût CPU par fenêtre, série indépendante')
        for method in METHODS:
            selected = sorted((row for row in latency if row['method'] == method and row['stage'] == 'total_calc_ms'),
                              key=lambda row: int(row['window_us']))
            for ax, key in zip(axes, ('median_ms', 'p95_ms')):
                ax.plot([int(row['window_us']) / 1000 for row in selected],
                        [float(row[key]) for row in selected], marker='o', label=NAMES[method])
        for ax, title in zip(axes, ('Calcul médian', 'Calcul p95')):
            ax.set_title(title)
            ax.set_xlabel('Fenêtre d’observation (ms)')
            ax.set_ylabel('Calcul mesuré (ms), hors GT/évaluation')
            ax.set_xticks([window / 1000 for window in WINDOWS_US])
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.savefig(root / 'results/figures/phase5_window_latency.png', dpi=180)
        plt.close(fig)


def plot_duel_latency(root, rows):
    selected = [row for row in rows if all(row[f'{role}_latency_selection'] == 'EXPLICIT_SOURCE'
                and row[f'{role}_model_status'] == row[f'{role}_latency_status'] == 'COMPLETE'
                for role in ('cpu', 'gpu'))]
    if not selected:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    x = np.arange(len(selected))
    for ax, stage, title in zip(axes, ('model', 'latency'), ('Modèle natif', 'Pipeline complet hors GT/évaluation')):
        for offset, role, quantile, color in ((-.27, 'cpu', 'median', 'tab:blue'),
                                             (-.09, 'cpu', 'p95', 'tab:blue'),
                                             (.09, 'gpu', 'median', 'tab:orange'),
                                             (.27, 'gpu', 'p95', 'tab:orange')):
            key = f'{role}_{stage}_{quantile}_ms'
            values = [float(row[key]) for row in selected]
            ax.bar(x + offset, values, .18, label=f'{role.upper()} {"médiane" if quantile == "median" else "p95"}',
                   color=color, alpha=1 if quantile == 'median' else .55,
                   hatch=None if quantile == 'median' else '//')
        ax.set_xticks(x, [NAMES[row['method']] for row in selected])
        ax.set_title(title)
        ax.set_ylabel('Temps mesuré (ms)')
        ax.grid(axis='y', alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(root / 'results/figures/phase5_detector_duel_latency.png', dpi=180)
    plt.close(fig)


def plot_latency(root, csv_path, filename):
    rows = [row for row in read_csv(csv_path)
            if row['stage'] in ('total_calc_ms', 'total_calc') and row['median_ms'] != '']
    if not rows:
        return
    references = sorted({row['metadata_ref'] for row in rows})
    identities = {reference: f'S{index + 1}' for index, reference in enumerate(references)}
    labels = [f"{NAMES.get(row['method'], row['method'])}\n"
              f"Série {identities[row['metadata_ref']]} · {row['device']}\n{float(row['window_us']) / 1000:g} ms"
              for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 2), 4), constrained_layout=True)
    ax.bar(x - .18, [float(row['median_ms']) for row in rows], .36, label='médiane')
    ax.bar(x + .18, [float(row['p95_ms']) for row in rows], .36, label='p95')
    ax.set_xticks(x, labels)
    ax.set_ylabel('Calcul mesuré (ms), hors GT/évaluation')
    ax.grid(axis='y', alpha=.25)
    ax.legend()
    fig.savefig(root / 'results/figures' / filename, dpi=180)
    plt.close(fig)
    series = []
    for reference in references:
        metadata = json.loads((root / reference).read_bytes())
        hardware = metadata.get('hardware', {})
        gpu = hardware.get('gpu_name', hardware.get('gpu', 'not_recorded'))
        series.append({'series': identities[reference], 'metadata_ref': reference,
                       'cpu_name': hardware.get('cpu_name', hardware.get('cpu_processor', 'not_recorded')),
                       'hostname': hardware.get('hostname', 'not_recorded'),
                       'physical_ram_bytes': hardware.get('physical_ram_bytes', hardware.get('ram_total_bytes', '')),
                       'gpu': json.dumps(gpu, sort_keys=True) if isinstance(gpu, dict) else gpu})
    # Keep the existing mapping filename; each row identifies a series, not a distinct host.
    write_csv(root / 'results/metrics' / (Path(filename).stem + '_machines.csv'), series)


def run(args):
    root = Path(args.root).resolve()
    config_path = root / 'configs/phase4_final_evaluation.json'
    config = json.loads(config_path.read_bytes())
    if config['status'] != 'FROZEN_ON_VALIDATION':
        raise ValueError('Consolidation requires the frozen final-evaluation configuration.')
    manifest_path = root / config['manifest']
    if file_sha(manifest_path) != config['source_manifest_sha256']:
        raise ValueError('Source sample manifest differs from frozen evaluation.')
    manifest = json.loads(manifest_path.read_bytes())['rows']
    global_rows, sequences, areas, sources = consolidate_detection(root, config, manifest)
    stereo, stereo_sources = consolidate_stereo(root)
    window_validation, window_sources, window_status = load_window_validation(root)
    window_latency, window_latency_sources, window_latency_status = load_window_latency(root)
    paths = args.latency_summary
    if not paths:
        paths = [path for path in (root / 'results/metrics/phase5_latency_cpu_serial/latency_summary.csv',
                                  root / 'results/metrics/phase5_latency_cpu_models_final/latency_summary.csv')
                 if path.is_file()]
    latency, latency_sources = load_latency(paths, root)
    stereo_latency_path = args.stereo_latency_summary
    default_stereo_latency = root / 'results/metrics/phase5_stereo_latency_cpu_serial/summary.csv'
    if stereo_latency_path is None and default_stereo_latency.is_file():
        stereo_latency_path = default_stereo_latency
    stereo_latency, stereo_latency_sources = load_stereo_latency(stereo_latency_path, root)
    duel_summaries = duel_summary_selectors(root, paths, args.duel_cpu_summary, args.duel_gpu_summary)
    duel, duel_sources = detector_duel(root, config, global_rows, latency, Path(args.checkpoint_dir),
                                       duel_summaries=duel_summaries)
    outputs = {'phase5_detection_global.csv': global_rows, 'phase5_detection_sequences.csv': sequences,
               'phase5_detection_area_bins.csv': areas, 'phase5_stereo_sequences.csv': stereo,
               'phase5_detector_duel.csv': duel, 'phase5_window_validation.csv': window_validation}
    for name, rows in outputs.items():
        write_csv(root / 'results/metrics' / name, rows,
                  WINDOW_METRIC_COLUMNS if name == 'phase5_window_validation.csv' else None)
    latency_columns = (*SUMMARY_COLUMNS, 'summary_ref', 'machine_ref')
    write_csv(root / 'results/metrics/phase5_latency.csv', latency, latency_columns)
    write_csv(root / 'results/metrics/phase5_stereo_latency.csv', stereo_latency,
              ('method', 'device', 'sequence', 'window_us', 'stage', 'median_ms', 'p95_ms',
               'sample_count', 'repeats', 'measurement_count', 'warmup', 'status', 'metadata_ref', 'summary_ref'))
    write_csv(root / 'results/metrics/phase5_window_latency.csv', window_latency,
              (*latency_columns, 'split', 'scope', 'config_ref', 'seed', 'seed_count', 'sequence', 'sequence_count'))
    coverage = [{'dataset': 'DSEC-MOD', 'split': 'test', 'method': method, 'window_us': 10000,
                 'status': 'COMPLETE', 'results_ref': 'results/metrics/phase5_detection_global.csv',
                 'latency_status': 'VALIDATION_BENCHMARK_SEPARATE',
                 'scope': 'frozen official test'} for method in METHODS]
    coverage.extend({'dataset': 'DSEC-MOD', 'split': 'validation', 'method': method, 'window_us': window,
                     'status': 'COMPLETE' if window_status == 'COMPLETE' else
                               ('REFERENCE_COMPLETE' if window == 10000 else window_status),
                     'results_ref': 'results/metrics/phase5_window_validation.csv' if window_status == 'COMPLETE' else
                                    ('results/metrics/phase4_validation_comparison.csv' if window == 10000 else ''),
                     'latency_status': window_latency_status,
                     'scope': 'posthoc validation-only window diagnostic; no selection or official test change'}
                    for method in METHODS for window in WINDOWS_US)
    coverage.extend({'dataset': 'DSEC', 'split': 'train_case_study', 'method': row['method'], 'window_us': row['window_us'],
                     'status': 'COMPLETE', 'results_ref': 'results/metrics/phase5_stereo_sequences.csv',
                     'latency_status': 'COMPLETE' if stereo_latency else 'NOT_RUN',
                     'scope': 'single-sequence train case study'} for row in stereo)
    write_csv(root / 'results/metrics/phase5_experiment_coverage.csv', coverage)
    sources.extend(stereo_sources + duel_sources + latency_sources + stereo_latency_sources
                   + window_sources + window_latency_sources + [config_path, manifest_path,
        root / 'results/reports/phase4_validation_comparison.json',
        root / 'results/metrics/final_detection_evaluation/final_evaluation.json',
        root / 'results/reports/phase3_metadata.json', root / 'results/reports/dsec_mod_timestamp_mapping.csv'])
    gaps = [
        {'scope': 'detection validation/test', 'field': 'event_count', 'status': 'NOT_RECORDED',
         'reason': 'Original detection exports do not store event counts for each evaluated window.'},
        {'scope': 'validation CPU inference', 'field': 'cpu_model, ram_total_bytes', 'status': 'NOT_RECORDED',
         'reason': 'Historical validation inference metadata records CPU device/threads/platform, not physical model/RAM.'},
        {'scope': 'test Colab inference', 'field': 'ram_total_bytes', 'status': 'NOT_RECORDED',
         'reason': 'Historical final evaluation records GPU/CPU logical count, not total system RAM.'},
    ]
    if window_status != 'COMPLETE':
        gaps.append({'scope': 'validation window sensitivity 5/10/20 ms', 'field': 'detection metrics',
                     'status': window_status, 'reason': 'The posthoc validation diagnostic has no complete receipt yet.'})
    if window_latency_status != 'COMPLETE':
        gaps.append({'scope': 'validation window sensitivity 5/10/20 ms', 'field': 'CPU latency',
                     'status': window_latency_status, 'reason': 'The separate window latency benchmark has no complete receipt yet.'})
    if not latency:
        gaps.append({'scope': 'latency CPU/GPU', 'field': 'median_ms,p95_ms', 'status': 'NOT_RUN',
                     'reason': 'No measured latency summary supplied to this consolidation.'})
    elif not any(row['device'].startswith('cuda') for row in latency):
        gaps.append({'scope': 'latency GPU', 'field': 'median_ms,p95_ms', 'status': 'NOT_RUN',
                     'reason': 'Colab measurements must be supplied by the student.'})
    if not stereo_latency:
        gaps.append({'scope': 'stereo latency CPU', 'field': 'median_ms,p95_ms', 'status': 'NOT_RUN',
                     'reason': 'No measured stereo latency summary is available.'})
    for row in duel:
        if row['training_peak_status'] != 'MEASURED_PYTORCH_ALLOCATED':
            gaps.append({'scope': row['method'], 'field': 'peak_gpu_training_memory',
                         'status': row['training_peak_status'],
                         'reason': 'The selected run epoch log has no training memory counters; preflight is not substituted.'})
        if row['checkpoint_size_status'] != 'VERIFIED_ARCHIVE_MEMBER_LENGTH':
            gaps.append({'scope': row['method'], 'field': 'checkpoint_bytes', 'status': row['checkpoint_size_status'],
                         'reason': 'Selected original checkpoint ZIP not found in --checkpoint-dir.'})
    metadata = {'status': 'PASS_WITH_DOCUMENTED_GAPS', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_sha(Path(__file__)), 'git_hash': 'not_available',
        'reference_resolution': 'Paths are relative to project root unless absolute.',
        'config_sha256': file_sha(config_path), 'seed_count': 1,
        'detection_sequences': {'validation': 1, 'test': 5}, 'stereo_sequences': 1,
        'aggregation': 'Copy source pooled metrics; no average of per-sequence AP or ratios.',
        'sources': [source_record(root, path) for path in dict.fromkeys(sources)],
        'outputs': {name: {'rows': len(rows), 'sha256': file_sha(root / 'results/metrics' / name)}
                    for name, rows in outputs.items()},
        'traceability': {
            'detection': {'seed': 'columns', 'configuration': 'config_ref', 'git_hash': 'column',
                'hardware_versions': 'metadata_ref -> input_evidence (validation) or hardware/versions (test)',
                'sequence': 'column', 'timestamp': 'timestamps_ref and min/max', 'window': 'window_us',
                'event_count': 'NOT_RECORDED', 'normalization': 'c_max,tau_us'},
            'stereo': {'seed': 'column', 'configuration': 'config_ref', 'git_hash': 'column',
                'hardware_versions': 'metadata_ref', 'sequence': 'column',
                'timestamp': 'per_timestamp_ref and min/max', 'window': 'window_us',
                'event_count': 'left/right raw sums and per_timestamp_ref', 'normalization': 'tau_us; c_max not applicable'},
        }, 'output_column_audit': audit_output_columns(root, [root / 'results/metrics' / name for name in outputs]
            + [root / 'results/metrics/phase5_latency.csv', root / 'results/metrics/phase5_stereo_latency.csv',
               root / 'results/metrics/phase5_window_latency.csv']),
        'missing_fields_or_experiments': gaps,
        'latency_rows': len(latency), 'latency_machine_refs': sorted({row['machine_ref'] for row in latency}),
        'duel_latency_selection': {
            'policy': 'Explicit source when supplied; otherwise use a unique source only; no latency-based choice.',
            'selected_summaries': duel_summaries,
            'required_stages': ['total_calc_ms', 'model_ms'], 'window_us': 10000,
            'unselected_series_preserved_in': 'results/metrics/phase5_latency.csv'},
        'stereo_latency_rows': len(stereo_latency),
        'window_sensitivity': {'status': window_status, 'metric_rows': len(window_validation),
                              'latency_status': window_latency_status, 'latency_rows': len(window_latency),
                              'scope': 'Posthoc validation-only diagnostic; original validation/test scores and selections remain unchanged.',
                              'models_trained_window_us': 10000, 'inference_windows_us': list(WINDOWS_US)},
        'latency_scope': 'total_calc excludes GT/evaluation; native model stage includes native resize/NMS; '
                         'read/slicing coupling is documented by benchmark metadata; machines are not pooled',
        'no_new_inference_or_training': True}
    reports = root / 'results/reports'
    reports.mkdir(parents=True, exist_ok=True)
    (root / 'results/figures').mkdir(parents=True, exist_ok=True)
    (reports / 'phase5_consolidation.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    generate_tables_and_figures(root)
    print(json.dumps({'status': metadata['status'], 'output_rows': {name: len(rows) for name, rows in outputs.items()},
                      'latency_rows': len(latency), 'documented_gaps': len(gaps)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--latency-summary', action='append', type=Path, default=[])
    parser.add_argument('--stereo-latency-summary', type=Path)
    parser.add_argument('--duel-cpu-summary', type=Path)
    parser.add_argument('--duel-gpu-summary', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path.home() / 'Downloads/Compressed')
    run(parser.parse_args())
