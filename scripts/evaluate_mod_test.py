"""Evaluate the three frozen methods on the complete official DSEC-MOD test split."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import io
import csv
import json
import os
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from pfe_events.detection_baseline import detect_active_regions
from pfe_events.detection_data import collate_fn, make_target
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.mod_data import ModFrameDataset, _manifest_split, _rectified_window, load_mod_boxes
from pfe_events.representations import event_counts
from predict_mod_detector import load_selected_model, verify_manifest_inputs
from train_detection import _drop_zero_area_predictions, atomic_json, _atomic_bytes


TEST_SEQUENCES = {'zurich_city_09_b', 'zurich_city_13_a', 'zurich_city_13_b',
                  'zurich_city_14_b', 'zurich_city_14_c'}
DETECTORS = {'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn'}


def load_frozen_inputs(config_path, manifest_path, inventory_path, *, data_root=None):
    config_raw = Path(config_path).read_bytes()
    config = json.loads(config_raw)
    if config.get('status') != 'FROZEN_ON_VALIDATION':
        raise ValueError('Final evaluation requires status=FROZEN_ON_VALIDATION.')
    representation = config['event_representation']
    evaluation = config['evaluation']
    if (config['image_size'] != [480, 640] or any(
            isinstance(representation[key], bool) or not isinstance(representation[key], (int, float))
            or not np.isfinite(representation[key]) or representation[key] <= 0
            for key in ('c_max', 'window_us', 'tau_us'))
            or not isinstance(representation['window_us'], int)):
        raise ValueError('Final evaluation requires native image geometry and finite positive preprocessing constants.')
    if len(config['detectors']) != 2 or {item['model'] for item in config['detectors']} != DETECTORS:
        raise ValueError('Final evaluation requires exactly the selected SSDLite and Faster R-CNN checkpoints.')
    thresholds = [config['baseline']['score_threshold'], evaluation['iou_threshold'],
                  evaluation['ap_score_threshold'], *(item['score_threshold'] for item in config['detectors'])]
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError('Every frozen score and IoU threshold must be finite and lie in [0,1].')
    if evaluation['iou_threshold'] <= 0:
        raise ValueError('The frozen IoU threshold must be greater than zero.')
    manifest_raw = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_raw)
    source_sha = manifest.get('upstream_manifest_sha256', sha256(manifest_raw).hexdigest())
    if source_sha != config['source_manifest_sha256']:
        raise ValueError('The test manifest does not derive from the frozen source manifest.')
    original_rows = [row for row in manifest['rows'] if row['split'] == 'test']
    identities = [[row['sequence'], row['annotation_index'], row['t_end_us'], row['original_image_index']]
                  for row in original_rows]
    identity_sha = sha256(json.dumps(identities, separators=(',', ':')).encode()).hexdigest()
    if identity_sha != config['test_sample_identity_sha256']:
        raise ValueError('The test sample identities or timestamps differ from the frozen split.')
    counts = Counter(row['sequence'] for row in original_rows)
    if (set(config['test_sequences']) != TEST_SEQUENCES or set(counts) != TEST_SEQUENCES
            or dict(counts) != config['expected_test_counts'] or sum(counts.values()) != 2819):
        raise ValueError('Final evaluation requires all 2819 official test images in their five frozen sequences.')
    inventory = json.loads(Path(inventory_path).read_bytes())
    inventory_sha = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    if (inventory_sha != config['test_file_manifest_sha256']
            or inventory['source_manifest_sha256'] != config['source_manifest_sha256']):
        raise ValueError('The input-file inventory differs from the frozen test inventory.')
    rows, provenance = _manifest_split(manifest_path, 'test', require_rgb=False)
    dataset_root = Path(data_root or config['data_root']).resolve()
    bindings = [
        [row['sequence'], row['annotation_index'], row['t_end_us'], row['original_image_index'],
         *(Path(row[key]).resolve().relative_to(dataset_root).as_posix()
           for key in ('annotation_path', 'event_path', 'rectify_map_path'))]
        for row in rows
    ]
    binding_sha = sha256(json.dumps(bindings, separators=(',', ':')).encode()).hexdigest()
    if binding_sha != config['test_sample_binding_sha256']:
        raise ValueError('The test sample file bindings differ from the frozen manifest.')
    return config, rows, inventory, {**provenance, 'config_sha256': sha256(config_raw).hexdigest(),
                                    'test_sample_identity_sha256': identity_sha,
                                    'test_sample_binding_sha256': binding_sha,
                                    'test_file_manifest_sha256': inventory_sha}


def method_metrics(predictions, targets, rows, config, method, threshold):
    """Compute pooled metrics and each sequence using the same immutable thresholds."""
    if len(predictions) != len(targets) or len(targets) != len(rows):
        raise ValueError('Predictions, targets and test identities must have the same length.')
    evaluation = config['evaluation']
    groups = [('ALL', list(range(len(rows))))]
    groups.extend((name, [i for i, row in enumerate(rows) if row['sequence'] == name])
                  for name in sorted({row['sequence'] for row in rows}))
    results = []
    for sequence, positions in groups:
        selected_targets = [targets[i] for i in positions]
        metrics = evaluate_detection(
            [predictions[i] for i in positions], selected_targets,
            score_threshold=threshold, iou_threshold=evaluation['iou_threshold'],
            ap_score_threshold=evaluation['ap_score_threshold'], image_size=tuple(config['image_size']),
            area_thresholds=evaluation['area_thresholds'])
        record = {'method': method, 'sequence': sequence, 'image_count': len(positions),
                  'negative_image_count': sum(not len(target['boxes']) for target in selected_targets),
                  'score_threshold': threshold, 'ap_score_threshold': evaluation['ap_score_threshold']}
        by_area = metrics.pop('by_area')
        record.update(metrics)
        for name, values in by_area.items():
            record.update({f'{name}_{key}': value for key, value in values.items()})
        results.append(record)
    return results


def _progress(output, method, completed, total):
    if completed % 100 == 0 or completed == total:
        atomic_json(output / 'progress.json', {'status': 'RUNNING', 'method': method,
                                             'images_done': completed, 'images_total': total})
        print(f'{method}: {completed}/{total} test images', flush=True)


def predict_baseline(rows, config, output):
    predictions = []
    params = {key: config['baseline'][key] for key in ('min_count', 'min_area', 'morph_kernel')}
    for position, row in enumerate(rows, start=1):
        events, _ = _rectified_window(row, config['event_representation']['window_us'])
        counts = event_counts(events, image_size=tuple(config['image_size']))
        predictions.append(detect_active_regions(counts, **params))
        _progress(output, 'baseline_active_regions', position, len(rows))
    return predictions


def predict_detector(model, dataset, device, output, method):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False,
                        num_workers=0, collate_fn=collate_fn)
    predictions = []
    model.eval()
    with torch.inference_mode():
        for position, (images, _) in enumerate(loader, start=1):
            outputs = model([image.to(device) for image in images])
            if len(outputs) != 1:
                raise ValueError('Batch-one detector inference must return one prediction record.')
            predictions.extend({key: value.detach().cpu() for key, value in item.items()} for item in outputs)
            _progress(output, method, position, len(dataset))
    return _drop_zero_area_predictions(predictions)


def _save_predictions(output, method, predictions, targets, rows):
    samples = [{'sequence': row['sequence'], 'annotation_index': row['annotation_index'],
                't_end_us': row['t_end_us'], 'boxes': target['boxes'].tolist(), 'labels': target['labels'].tolist()}
               for row, target in zip(rows, targets, strict=True)]
    records = [{key: value.tolist() for key, value in record.items()} for record in predictions]
    atomic_json(output / f'{method}_predictions.json', {'method': method, 'split': 'test',
                                                     'samples': samples, 'predictions': records})


def run_evaluation(args):
    root = Path(args.root).resolve()
    config_path = Path(args.config) if args.config else root / 'configs/phase4_final_evaluation.json'
    manifest_path = Path(args.manifest) if args.manifest else root / 'data/derived/dsec_mod/manifest.json'
    inventory_path = Path(args.data_inventory) if args.data_inventory else root / 'test_files_manifest.json'
    config, rows, inventory, provenance = load_frozen_inputs(
        config_path, manifest_path, inventory_path, data_root=args.data_root)
    data_root = Path(args.data_root or config['data_root']).resolve()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('The requested CUDA evaluation device is unavailable.')
    if device.type == 'cuda':
        torch.empty(1, device=device)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Choose an empty output directory for the frozen final test evaluation.')
    with (output / 'progress.json').open('x', encoding='utf-8') as stream:
        json.dump({'status': 'VERIFYING_TEST_INPUT_HASHES'}, stream)
    try:
        input_checks = verify_manifest_inputs(rows, data_root, inventory)
        targets = [make_target(load_mod_boxes(row['annotation_path']), image_size=tuple(config['image_size']))
                   for row in rows]
        metrics, model_checks = [], []
        predictions = predict_baseline(rows, config, output)
        metrics.extend(method_metrics(predictions, targets, rows, config, 'baseline_active_regions',
                                      config['baseline']['score_threshold']))
        _save_predictions(output, 'baseline_active_regions', predictions, targets, rows)
        del predictions
        representation = config['event_representation']
        dataset = ModFrameDataset(manifest_path, 'test', representation['c_max'],
                                  window_us=representation['window_us'], tau_us=representation['tau_us'],
                                  require_rgb=False)
        if dataset.rows != rows:
            raise ValueError('Detector and baseline test sample identities differ.')
        for descriptor in config['detectors']:
            archive_name = descriptor['archive_file']
            if Path(archive_name).name != archive_name:
                raise ValueError('Checkpoint archive_file must be a filename inside --checkpoint-dir.')
            archive = Path(args.checkpoint_dir) / archive_name
            model, checks = load_selected_model(root, archive, descriptor, device=str(device))
            if checks['event_representation'] != representation:
                raise ValueError('The selected checkpoint preprocessing differs from the frozen test representation.')
            if checks['settings']['ap_score_threshold'] != config['evaluation']['ap_score_threshold']:
                raise ValueError('The selected checkpoint AP score floor differs from the frozen evaluation policy.')
            predictions, removed = predict_detector(model, dataset, device, output, descriptor['model'])
            metrics.extend(method_metrics(predictions, targets, rows, config, descriptor['model'],
                                          descriptor['score_threshold']))
            _save_predictions(output, descriptor['model'], predictions, targets, rows)
            model_checks.append({**checks, 'removed_zero_area_predictions': removed})
            del model, predictions
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
        _atomic_bytes(output / 'metrics.csv', buffer.getvalue().encode('utf-8'))
        hardware = {'device': str(device), 'cpu_processor': platform.processor(),
                    'logical_cpus': os.cpu_count()}
        if device.type == 'cuda':
            hardware.update(gpu_name=torch.cuda.get_device_name(device),
                            gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory)
        report = {'status': 'COMPLETE', 'split': 'test', 'created_utc': datetime.now(timezone.utc).isoformat(),
                  'frozen_config': config, 'provenance': provenance, 'input_checks': input_checks,
                  'sample_count': len(rows), 'negative_image_count': sum(not len(t['boxes']) for t in targets),
                  'hardware': hardware, 'git_hash': 'not_available',
                  'device': str(device), 'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                                                     'numpy': np.__version__, 'opencv': cv2.__version__},
                  'models': model_checks, 'metrics': metrics}
        atomic_json(output / 'final_evaluation.json', report)
        atomic_json(output / 'progress.json', {'status': 'COMPLETE', 'images_per_method': len(rows), 'methods': 3})
        return report
    except (Exception, KeyboardInterrupt) as error:
        atomic_json(output / 'progress.json', {
            'status': 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else 'FAILED',
            'error_type': type(error).__name__, 'error': str(error),
        })
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--data-inventory', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    return parser


if __name__ == '__main__':
    run_evaluation(build_parser().parse_args())
