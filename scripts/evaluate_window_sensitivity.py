"""Evaluate fixed 5/20 ms validation diagnostics without training or test access."""

import argparse
import csv
from datetime import datetime, timezone
import gc
from hashlib import sha256
import io
import json
import logging
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pfe_events.detection_baseline import detect_active_regions
from pfe_events.detection_data import collate_fn, make_target
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.detection_training import predict_batches
from pfe_events.mod_data import ModFrameDataset, _manifest_split, _rectified_window, load_mod_boxes
from pfe_events.representations import event_counts
from benchmark_detection_latency import hardware_info
from colab_setup import sha256_file
from predict_mod_detector import load_selected_model, verify_manifest_inputs
from train_detection import _atomic_bytes, _drop_zero_area_predictions, _versions, atomic_json


METHODS = ('baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')
REFERENCE_NAMES = {'baseline_active_regions': 'active_regions', 'ssdlite320': 'ssdlite320_lr0p005',
                   'fasterrcnn_mobilenet_v3_large_fpn': 'fasterrcnn_lr0p001'}
METRICS = ('TP', 'FP', 'FN', 'precision', 'recall', 'F1', 'mean_iou', 'AP50')


def validate_protocol(config, frozen):
    """Reject changes to anything except the declared diagnostic input windows."""
    expected = {'status': 'FIXED_VALIDATION_DIAGNOSTIC', 'split': 'validation',
                'sequence': 'zurich_city_00_a', 'expected_examples': 937,
                'windows_us': [5000, 10000, 20000], 'new_inference_windows_us': [5000, 20000],
                'reference_window_us': 10000, 'c_max': 12.0, 'tau_us': 10000.0,
                'device': 'cpu', 'torch_threads': 2, 'opencv_threads': 1, 'seed': 42,
                'training_enabled': False, 'test_evaluation': 'NOT_RUN', 'protocol_changes_allowed': False}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('The sensitivity diagnostic requires the fixed validation-only 5/10/20 ms protocol')
    representation = frozen['event_representation']
    if (frozen['status'] != 'FROZEN_ON_VALIDATION' or frozen['image_size'] != [480, 640]
            or frozen['seed'] != 42 or representation != {'c_max': 12.0, 'window_us': 10000, 'tau_us': 10000.0}
            or config['source_manifest_sha256'] != frozen['source_manifest_sha256']
            or config['baseline'] != frozen['baseline']
            or config['detector_score_thresholds'] != {d['model']: d['score_threshold'] for d in frozen['detectors']}
            or config['detector_score_thresholds'] != {'ssdlite320': .2, 'fasterrcnn_mobilenet_v3_large_fpn': .5}
            or config['baseline'] != {'min_count': 3, 'min_area': 40, 'morph_kernel': 0, 'score_threshold': .9}):
        raise ValueError('Diagnostic constants, thresholds and baseline must equal the frozen protocol')


def validate_rows(rows):
    identities = [(row['sequence'], row['annotation_index'], row['t_end_us'], row['original_image_index'])
                  for row in rows]
    if (len(rows) != 937 or len(set(identities)) != 937
            or any(row['split'] != 'validation' or row['sequence'] != 'zurich_city_00_a' for row in rows)
            or identities != sorted(identities)
            or [row['annotation_index'] for row in rows] != list(range(1, 938))):
        raise ValueError('Use exactly the 937 ordered validation identities, without test images')
    return identities


def reference_metrics(records, report, frozen):
    """Copy the original 10 ms results after checking their frozen provenance."""
    original = {record['method']: record for record in report['summary']}
    if len(records) != 3 or set(original) != set(REFERENCE_NAMES.values()):
        raise ValueError('Expected all three original validation methods')
    result = {}
    for record in records:
        name = record['method']
        if name not in original or name in result:
            raise ValueError('Duplicated or unknown original validation method')
        expected = original[name]
        if (record['split'] != 'validation' or record['sequence'] != 'zurich_city_00_a'
                or int(record['examples']) != 937 or expected['examples'] != 937):
            raise ValueError('Reference rows must describe the complete validation split')
        for key in ('score_threshold', *METRICS):
            value = None if record[key] == '' else float(record[key])
            if value != expected[key]:
                raise ValueError(f'Original validation CSV differs from its frozen report: {key}')
        result[name] = {key: expected[key] for key in METRICS}
    thresholds = {'active_regions': frozen['baseline']['score_threshold'],
                  **{REFERENCE_NAMES[d['model']]: d['score_threshold'] for d in frozen['detectors']}}
    if any(original[name]['score_threshold'] != value for name, value in thresholds.items()):
        raise ValueError('Original thresholds differ from the frozen configuration')
    return {method: result[name] for method, name in REFERENCE_NAMES.items()}


def prediction_records(predictions):
    return [{key: value.tolist() for key, value in record.items()} for record in predictions]


def write_metrics(path, records):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    _atomic_bytes(path, stream.getvalue().encode('utf-8'))


def run_evaluation(args):
    root = Path(args.root).resolve()
    config_path = root / 'configs/phase5_window_sensitivity.json'
    config = json.loads(config_path.read_bytes())
    frozen_path = root / config['frozen_config_ref']
    frozen_raw = frozen_path.read_bytes()
    frozen = json.loads(frozen_raw)
    if sha256(frozen_raw).hexdigest() != config['frozen_config_sha256']:
        raise ValueError('The final configuration no longer has its frozen bytes')
    validate_protocol(config, frozen)
    manifest_path = root / frozen['manifest']
    if sha256_file(manifest_path) != config['source_manifest_sha256']:
        raise ValueError('The source manifest differs from the frozen manifest')
    rows, manifest_info = _manifest_split(manifest_path, 'validation', require_rgb=False)
    identities = validate_rows(rows)
    targets = [make_target(load_mod_boxes(row['annotation_path']), frozen['image_size']) for row in rows]
    if sum(len(target['boxes']) for target in targets) != 3276:
        raise ValueError('Validation GT count differs from the original 3276 boxes')
    samples = [{**{key: row[key] for key in ('sequence', 'annotation_index', 't_end_us')},
                **{key: target[key].tolist() for key in ('boxes', 'labels')}}
               for row, target in zip(rows, targets, strict=True)]
    report_path = root / config['reference_report_ref']
    if sha256_file(report_path) != frozen['selection']['validation_evidence_sha256']:
        raise ValueError('The original validation report differs from frozen selection evidence')
    reference_report = json.loads(report_path.read_bytes())
    reference_csv = root / config['reference_metrics_ref']
    with reference_csv.open(encoding='utf-8', newline='') as stream:
        original = reference_metrics(list(csv.DictReader(stream)), reference_report, frozen)
    cache = root / 'data/derived/phase5_window_sensitivity'
    if cache.exists() and any(cache.iterdir()):
        raise FileExistsError('Use a clean diagnostic cache to preserve an earlier run')
    output_csv = root / 'results/metrics/phase5_window_sensitivity.csv'
    output_report = root / 'results/reports/phase5_window_sensitivity.json'
    if output_csv.exists() or output_report.exists():
        raise FileExistsError('Window sensitivity results already exist; they are never overwritten')
    cache.mkdir(parents=True, exist_ok=True)
    log_path = root / 'results/reports/phase5_window_sensitivity.log'
    logger = logging.getLogger('window_sensitivity')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode='x', encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
    progress_path = cache / 'progress.json'

    def progress(method, window, completed, total):
        atomic_json(progress_path, {'status': 'RUNNING', 'method': method, 'window_us': window,
                                   'completed_images': completed, 'total_images': total,
                                   'updated_utc': datetime.now(timezone.utc).isoformat()})
        logger.info('%s %g ms: %s/%s validation images', method, window / 1000, completed, total)

    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['torch_threads'])
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(config['opencv_threads'])
    metadata = {'status': 'RUNNING', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'source_status': 'REAL_DSEC_MOD_VALIDATION_WINDOW_SENSITIVITY', 'config': config,
                'config_sha256': sha256_file(config_path), 'frozen_config_sha256': sha256_file(frozen_path),
                'manifest': manifest_info, 'source_manifest_sha256': config['source_manifest_sha256'],
                'sample_identity_sha256': sha256(json.dumps(identities, separators=(',', ':')).encode()).hexdigest(),
                'samples': samples, 'sample_count': len(samples), 'gt_box_count': 3276,
                'seed': config['seed'], 'seed_count': 1, 'sequence_count': 1, 'device': 'cpu',
                'hardware': hardware_info(), 'versions': {**_versions(), 'python': platform.python_version(),
                                                         'opencv': cv2.__version__},
                'torch_num_threads': torch.get_num_threads(),
                'opencv_num_threads': cv2.getNumThreads(), 'batch_size': 1,
                'script_sha256': sha256_file(__file__), 'git_hash': 'not_available',
                'source_code_sha256': {relative: sha256_file(root / relative) for relative in (
                    'src/pfe_events/io.py', 'src/pfe_events/rectification.py', 'src/pfe_events/representations.py',
                    'src/pfe_events/mod_data.py', 'src/pfe_events/detection_baseline.py',
                    'src/pfe_events/detection_metrics.py', 'src/pfe_events/detection_training.py',
                    'src/pfe_events/detection_models.py', 'scripts/predict_mod_detector.py')},
                'reference_metrics_sha256': sha256_file(reference_csv),
                'reference_report_sha256': sha256_file(report_path), 'models': [], 'caches': [],
                'optimizer_updates': 0, 'backward_calls': 0, 'test_evaluation': 'NOT_RUN',
                'posthoc_validation_diagnostic_after_frozen_official_test': True,
                'checkpoint_or_threshold_selection_performed': False,
                'scope': config['scope'], 'durations_are_not_latency_benchmarks': True}
    atomic_json(progress_path, {'status': 'VERIFYING_INPUTS'})
    logger.info('Verifying all validation input files; no train or test file contents are accessed')
    records = []
    threshold_map = {'baseline_active_regions': frozen['baseline']['score_threshold'],
                     **{d['model']: d['score_threshold'] for d in frozen['detectors']}}

    def result_record(method, window, values, provenance):
        return {'source_status': 'REAL_DSEC_MOD_VALIDATION_WINDOW_SENSITIVITY', 'method': method,
                'split': 'validation', 'sequence': config['sequence'], 'examples': len(rows),
                'gt_count': 3276, 'window_us': window, 'c_max': config['c_max'], 'tau_us': config['tau_us'],
                'score_threshold': threshold_map[method], 'ap_score_threshold': frozen['evaluation']['ap_score_threshold'],
                'seed': config['seed'], 'seed_count': 1, 'device': 'cpu', 'status': 'COMPLETE',
                'metric_origin': provenance, 'metadata_ref': 'results/reports/phase5_window_sensitivity.json',
                **{key: values[key] for key in METRICS}}

    def save_and_evaluate(method, window, predictions, info):
        metrics = evaluate_detection(predictions, targets, score_threshold=threshold_map[method],
                    iou_threshold=frozen['evaluation']['iou_threshold'], image_size=tuple(frozen['image_size']),
                    ap_score_threshold=frozen['evaluation']['ap_score_threshold'])
        cache_path = cache / f'{method}_{window}us.json'
        atomic_json(cache_path, {'source_status': metadata['source_status'], 'method': method,
                    'window_us': window, 'config_sha256': metadata['config_sha256'],
                    'source_manifest_sha256': config['source_manifest_sha256'],
                    'sample_identity_sha256': metadata['sample_identity_sha256'], 'samples': samples,
                    'predictions': prediction_records(predictions), **info})
        metadata['caches'].append({'path': cache_path.relative_to(root).as_posix(),
                                   'sha256': sha256_file(cache_path), 'method': method, 'window_us': window})
        records.append(result_record(method, window, metrics, 'NEW_VALIDATION_INFERENCE'))
        write_metrics(output_csv, records)
        atomic_json(output_report, metadata)
        logger.info('%s %g ms metrics: AP50=%s TP=%s FP=%s FN=%s', method, window / 1000,
                    metrics['AP50'], metrics['TP'], metrics['FP'], metrics['FN'])

    try:
        inventory = json.loads((root / 'deliverables/ssdlite_colab/data_files_manifest.json').read_bytes())
        if inventory['source_manifest_sha256'] != config['source_manifest_sha256']:
            raise ValueError('Validation input inventory uses a different source manifest')
        metadata['verified_inputs'] = verify_manifest_inputs(rows, frozen['data_root'], inventory)
        logger.info('Verified %s validation inputs', metadata['verified_inputs']['files'])
        for method in METHODS:
            records.append(result_record(method, 10000, original[method], 'COPIED_ORIGINAL_VALIDATION_NO_REPLAY'))
        for window in config['new_inference_windows_us']:
            predictions, event_info = [], []
            started = perf_counter()
            for position, row in enumerate(rows, 1):
                events, rejection = _rectified_window(row, window)
                counts = event_counts(events, image_size=tuple(frozen['image_size']))
                predictions.append(detect_active_regions(counts, **{key: frozen['baseline'][key]
                                   for key in ('min_count', 'min_area', 'morph_kernel')}))
                event_info.append({**{key: row[key] for key in ('sequence', 'annotation_index', 't_end_us')},
                                   'window_us': window, 'raw_event_count': rejection['input_count'],
                                   'event_count': rejection['kept_count'], 'dropped_event_count': rejection['dropped_count']})
                if position % 50 == 0 or position == len(rows):
                    progress('baseline_active_regions', window, position, len(rows))
            save_and_evaluate('baseline_active_regions', window, predictions,
                              {'event_counts': event_info, 'wall_seconds_including_input_loading': perf_counter() - started})
            del predictions
        for descriptor in frozen['detectors']:
            method = descriptor['model']
            logger.info('Loading selected %s checkpoint with archive and tensor-schema verification', method)
            model, provenance = load_selected_model(root, Path(args.checkpoint_dir) / descriptor['archive_file'], descriptor)
            if provenance['event_representation'] != frozen['event_representation']:
                raise ValueError('Selected checkpoint does not use the frozen representation')
            metadata['models'].append(provenance)
            for window in config['new_inference_windows_us']:
                dataset = ModFrameDataset(manifest_path, 'validation', config['c_max'], window_us=window,
                                          tau_us=config['tau_us'], require_rgb=False)
                if dataset.rows != rows:
                    raise ValueError('Detector dataset identities differ from the baseline validation identities')
                loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

                def batches():
                    for position, batch in enumerate(loader, 1):
                        yield batch
                        if position % 50 == 0 or position == len(rows):
                            progress(method, window, position, len(rows))

                started = perf_counter()
                predictions, predicted_targets = predict_batches(model, batches(), 'cpu')
                if len(predictions) != len(rows) or any(
                        not torch.equal(expected[key], observed[key])
                        for expected, observed in zip(targets, predicted_targets, strict=True)
                        for key in ('boxes', 'labels')):
                    raise ValueError('Inference did not retain all identical validation GT')
                predictions, removed = _drop_zero_area_predictions(predictions)
                save_and_evaluate(method, window, predictions, {'removed_zero_area_predictions': removed,
                    'wall_seconds_including_input_loading': perf_counter() - started,
                    'checkpoint_sha256': descriptor['checkpoint_sha256']})
                del predictions, predicted_targets
            del model
            gc.collect()
        if sha256_file(frozen_path) != config['frozen_config_sha256']:
            raise ValueError('The frozen final-test configuration changed during this diagnostic')
        records.sort(key=lambda row: (METHODS.index(row['method']), row['window_us']))
        if len(records) != 9 or any(row['TP'] + row['FN'] != 3276 for row in records):
            raise ValueError('Expected nine complete method/window combinations with identical GT')
        write_metrics(output_csv, records)
        metadata.update(status='COMPLETE', completed_utc=datetime.now(timezone.utc).isoformat(),
                        metrics=records, output_csv_sha256=sha256_file(output_csv))
        atomic_json(output_report, metadata)
        atomic_json(progress_path, {'status': 'COMPLETE', 'new_inference_variants': 6, 'metric_rows': 9,
                                   'images_per_variant': len(rows)})
        logger.info('COMPLETE: nine metric rows, six new validation variants, no training or test evaluation')
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        atomic_json(progress_path, {'status': 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else 'FAILED',
                                   'error_type': type(error).__name__, 'error': str(error)})
        logger.exception('Window sensitivity evaluation stopped')
        raise
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    run_evaluation(parser.parse_args())
