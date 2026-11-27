"""Verify a final Colab export against frozen inputs and cached predictions."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gc
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import zipfile

import numpy as np

from evaluate_mod_test import load_frozen_inputs, make_target, load_mod_boxes, method_metrics
from predict_mod_detector import verify_manifest_inputs
from colab_setup import PATH_KEYS, sha256_file
from train_detection import atomic_json


ROOT = Path(__file__).resolve().parents[1]


def compare_record(actual, expected, *, csv_strings=False):
    """Compare all fields, preserving undefined metrics as None."""
    if set(actual) != set(expected):
        raise ValueError('Metric column names differ.')
    delta = 0.0
    for key, value in expected.items():
        observed = actual[key]
        if csv_strings:
            observed = None if observed == '' else observed
        if value is None or isinstance(value, str):
            equal = observed == value
        else:
            observed = float(observed)
            equal = math.isclose(observed, value, rel_tol=1e-12, abs_tol=1e-14)
            delta = max(delta, abs(observed - value))
        if not equal:
            raise ValueError(f'Metric mismatch for {key}: {observed!r} != {value!r}')
    return delta


def save_original(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f'Refusing to replace a different original artifact: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def write_table(rows, target):
    names = {'baseline_active_regions': 'Régions actives', 'ssdlite320': 'SSDLite',
             'fasterrcnn_mobilenet_v3_large_fpn': 'Faster R-CNN'}
    lines = ['# Test officiel DSEC-MOD — tableaux générés', '',
             'Source : `results/metrics/final_detection_evaluation/metrics.csv`. '
             'Valeurs en pourcentage ; paramètres figés sur validation.', '',
             '| Méthode | Seuil | AP50 (%) | Précision (%) | Rappel (%) | F1 (%) | TP | FP | FN |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    pooled = [row for row in rows if row['sequence'] == 'ALL']
    for row in pooled:
        values = ' | '.join(f'{100 * float(row[key]):.4f}'
                            for key in ('AP50', 'precision', 'recall', 'F1'))
        lines.append(f"| {names[row['method']]} | {float(row['score_threshold']):.2f} | {values} | "
                     f"{row['TP']} | {row['FP']} | {row['FN']} |")
    lines += ['', 'Les tranches sont fixées depuis le train : petite ≤ 253 px² ; '
              'moyenne ]253, 918] px² ; grande > 918 px². '
              'Le rappel dépend du seuil opérationnel ; l’AP50 utilise le plancher 0,001.', '',
              '| Méthode | Tranche | Boîtes GT | TP | AP50 (%) | Rappel (%) |',
              '|---|---|---:|---:|---:|---:|']
    for row in pooled:
        for area in ('small', 'medium', 'large'):
            lines.append(f"| {names[row['method']]} | {area} | {row[area + '_gt_count']} | "
                         f"{row[area + '_TP']} | {100 * float(row[area + '_AP50']):.4f} | "
                         f"{100 * float(row[area + '_recall']):.4f} |")
    lines += ['', 'Les résultats par séquence sont conservés dans les 18 lignes du CSV source. '
              'Aucune latence n’est mesurée par cet export.', '']
    target.write_text('\n'.join(lines), encoding='utf-8')


def verify(args):
    config_path = ROOT / 'configs/phase4_final_evaluation.json'
    inventory_path = ROOT / 'deliverables/final_evaluation_colab/test_files_manifest.json'
    config, rows, inventory, local_provenance = load_frozen_inputs(
        config_path, ROOT / 'data/derived/dsec_mod/manifest.json', inventory_path,
        data_root=args.data_root)
    checks = []

    def check(condition, name):
        if not condition:
            raise ValueError(f'Final export verification failed: {name}')
        checks.append({'name': name, 'status': 'PASS'})

    sources, artifacts = [], []
    max_delta = 0.0
    with zipfile.ZipFile(args.results_zip) as archive, zipfile.ZipFile(args.logs_zip) as logs:
        for path, opened in ((args.results_zip, archive), (args.logs_zip, logs)):
            check(len(opened.namelist()) == len(set(opened.namelist())), f'unique_members:{path.name}')
            check(opened.testzip() is None, f'zip_crc:{path.name}')
            sources.append({'path': str(path.resolve()), 'bytes': path.stat().st_size,
                            'sha256': sha256_file(path)})
        prefix = 'final_detection_evaluation/'
        report = json.loads(archive.read(prefix + 'final_evaluation.json'))
        progress = json.loads(archive.read(prefix + 'progress.json'))
        csv_raw = archive.read(prefix + 'metrics.csv')
        records = list(csv.DictReader(io.StringIO(csv_raw.decode('utf-8'))))
        check(report['status'] == 'COMPLETE' and report['split'] == 'test'
              and progress == {'status': 'COMPLETE', 'images_per_method': 2819, 'methods': 3},
              'complete_official_test')
        check(report['frozen_config'] == config, 'frozen_config_unchanged')
        for key in ('config_sha256', 'test_sample_identity_sha256', 'test_sample_binding_sha256',
                    'test_file_manifest_sha256'):
            check(report['provenance'][key] == local_provenance[key], key)
        portable = json.loads((ROOT / 'deliverables/final_evaluation_colab/portable_test_manifest.json').read_bytes())
        runtime_rows = [{**row, **{key: str(PurePosixPath('/content/dsec_mod_test') / row[key])
                                    for key in PATH_KEYS}} for row in portable['rows']]
        runtime = {**portable, 'path_style': 'absolute_runtime_paths', 'rows': runtime_rows}
        runtime_sha = sha256((json.dumps(runtime, indent=1) + '\n').encode()).hexdigest()
        check(runtime_sha == report['provenance']['manifest_sha256'], 'runtime_manifest_reconstructed')
        print('Verifying local test file SHA256 values...', flush=True)
        local_inputs = verify_manifest_inputs(rows, Path(args.data_root).resolve(), inventory)
        check(local_inputs == report['input_checks'], 'local_input_file_hashes')
        staging = json.loads(logs.read('final_evaluation_logs/test_staging.json'))
        check(all(staging[key] == local_inputs[key]
                  for key in ('files', 'verified_bytes', 'file_manifest_sha256')), 'staging_inventory')
        targets = [make_target(load_mod_boxes(row['annotation_path']), config['image_size']) for row in rows]
        check(report['sample_count'] == len(rows) == 2819, 'image_count')
        check(report['negative_image_count'] == sum(len(t['boxes']) == 0 for t in targets) == 11,
              'negative_images_retained')
        check(sum(len(t['boxes']) for t in targets) == 10802, 'local_gt_box_count')
        check(dict(Counter(row['sequence'] for row in rows)) == config['expected_test_counts'], 'sequence_counts')
        expected_keys = {(method, seq) for method in ('baseline_active_regions',
                         *(item['model'] for item in config['detectors']))
                         for seq in ('ALL', *config['test_sequences'])}
        reported = {(row['method'], row['sequence']): row for row in report['metrics']}
        check(len(records) == len(report['metrics']) == 18 and set(reported) == expected_keys
              and {(r['method'], r['sequence']) for r in records} == expected_keys, 'all_metric_rows')
        for row in records:
            compare_record(row, reported[row['method'], row['sequence']], csv_strings=True)
        check(True, 'csv_equals_json_metrics')
        check(len(report['models']) == 2, 'two_selected_model_provenances')
        for descriptor, model in zip(config['detectors'], report['models'], strict=True):
            checkpoint = model['checkpoint']
            metadata = json.loads((ROOT / 'results/metrics' / descriptor['run'] / 'run_metadata.json').read_bytes())
            check(all(checkpoint[a] == descriptor[b] for a, b in (
                ('archive', 'archive_file'), ('archive_sha256', 'archive_sha256'),
                ('member', 'member'), ('sha256', 'checkpoint_sha256'), ('epoch', 'epoch')))
                and checkpoint['run_signature'] == metadata['run_signature']
                and model['settings'] == metadata['settings'] and model['model'] == metadata['model']
                and model['event_representation'] == config['event_representation']
                and model['strict_state_dict_loaded'] is True, f"selected_checkpoint:{descriptor['model']}")
        evaluation_log = logs.read('final_evaluation_logs/evaluation.log').decode('utf-8')
        for method in ('baseline_active_regions', *(item['model'] for item in config['detectors'])):
            print(f'Recomputing all six metric rows for {method}...', flush=True)
            member = prefix + method + '_predictions.json'
            raw = archive.read(member)
            artifacts.append({'member': member, 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()})
            cached = json.loads(raw)
            check(cached['method'] == method and cached['split'] == 'test'
                  and len(cached['samples']) == len(cached['predictions']) == len(rows), f'cache_count:{method}')
            for sample, row, target in zip(cached['samples'], rows, targets, strict=True):
                check_identity = all(sample[key] == row[key] for key in ('sequence', 'annotation_index', 't_end_us'))
                if not (check_identity and sample['boxes'] == target['boxes'].tolist()
                        and sample['labels'] == target['labels'].tolist()):
                    raise ValueError(f'Cached sample/GT differs from local annotation: {method}, {row["annotation_path"]}')
            check(True, f'all_cached_identities_and_gt_equal_local:{method}')
            predictions = [{key: np.asarray(value, dtype=np.int64 if key == 'labels' else np.float32)
                            .reshape((-1, 4) if key == 'boxes' else (-1,))
                            for key, value in item.items()} for item in cached['predictions']]
            threshold = config['baseline']['score_threshold'] if method == 'baseline_active_regions' else next(
                item['score_threshold'] for item in config['detectors'] if item['model'] == method)
            recalculated = method_metrics(predictions, targets, rows, config, method, threshold)
            for record in recalculated:
                max_delta = max(max_delta, compare_record(record, reported[method, record['sequence']]))
            check(True, f'global_sequence_and_area_metrics_recomputed:{method}')
            check(f'{method}: 2819/2819 test images' in evaluation_log, f'log_completed:{method}')
            del cached, raw, predictions
            gc.collect()
        log_raw = {name: logs.read(name) for name in logs.namelist() if not name.endswith('/')}
        check(all('Traceback (most recent call last)' not in raw.decode('utf-8') for raw in log_raw.values()),
              'logs_no_traceback')
        check('Successfully installed hdf5plugin-7.1.0' in
              log_raw['final_evaluation_logs/installation.log'].decode('utf-8'), 'installation_log_completed')
        output = ROOT / 'results/metrics/final_detection_evaluation'
        for name in ('metrics.csv', 'final_evaluation.json', 'progress.json'):
            raw = archive.read(prefix + name)
            save_original(output / name, raw)
            artifacts.append({'member': prefix + name, 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()})
        for name, raw in log_raw.items():
            save_original(output / 'logs' / PurePosixPath(name).name, raw)
            artifacts.append({'member': name, 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()})
    cache = ROOT / 'data/derived/phase4_final_evaluation/source_export.zip'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        if sha256_file(cache) != sources[0]['sha256']:
            raise FileExistsError(f'Different export already cached: {cache}')
    else:
        shutil.copyfile(args.results_zip, cache)
    check(sha256_file(cache) == sources[0]['sha256'], 'cached_export_byte_identical')
    write_table(records, ROOT / 'results/reports/phase4_final_results_table.md')
    verification = {
        'status': 'PASS', 'verified_utc': datetime.now(timezone.utc).isoformat(),
        'source_status': 'REAL_COLAB_OFFICIAL_TEST_EXPORT_VERIFIED', 'sources': sources,
        'artifacts': artifacts, 'checks': checks, 'metrics_rows_recomputed': 18,
        'maximum_absolute_metric_delta': max_delta, 'sample_count': len(rows), 'gt_box_count': 10802,
        'negative_image_count': 11, 'seed_count': 1, 'sequence_count': 5,
        'cached_export': cache.relative_to(ROOT).as_posix(),
        'frozen_config_sha256': local_provenance['config_sha256'],
        'verification_script_sha256': sha256_file(Path(__file__)),
        'verification_versions': {'python': platform.python_version(), 'numpy': np.__version__},
        'scope': 'Recompute cached predictions against all local GT; verify local test input hashes. '
                 'No inference, training, threshold selection or latency measurement.',
        'inference_hardware_as_reported': report['hardware'], 'git_hash': 'not_available',
    }
    atomic_json(ROOT / 'results/reports/phase4_final_results_verification.json', verification)
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'recomputed_rows': 18,
                      'maximum_absolute_metric_delta': max_delta}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-zip', type=Path, required=True)
    parser.add_argument('--logs-zip', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('D:/datasets'))
    verify(parser.parse_args())
