"""SYNTHETIC_TEST_ONLY: preserve pooled scores and expose missing provenance."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def consolidation():
    path = Path(__file__).resolve().parents[1] / 'scripts/consolidate_phase5.py'
    spec = importlib.util.spec_from_file_location('phase5_consolidation_tests', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pooled_ap_is_preserved_without_sequence_averaging(consolidation):
    config = {'seed': 42, 'event_representation': {'window_us': 10000, 'tau_us': 10000, 'c_max': 12},
              'evaluation': {'ap_score_threshold': .001}}
    source = {'method': 'ssdlite320_lr0p005', 'sequence': 'ALL', 'image_count': '2',
              'score_threshold': '.2', **{key: '.123456789012345' for key in consolidation.METRICS}}
    manifest = [{'split': 'test', 'sequence': seq, 't_end_us': i} for i, seq in enumerate(('a', 'b'))]
    output = consolidation.detection_row(source, split='test', scope='global', config=config,
                                         metadata_ref='evidence.json', manifest_rows=manifest)
    assert output['AP50'] == source['AP50']
    assert output['sequence_count'] == 2
    assert output['method'] == 'ssdlite320'
    assert output['event_count'] == '' and output['event_count_status'] == 'NOT_RECORDED'
    source['image_count'] = '1'
    with pytest.raises(ValueError, match='Image count'):
        consolidation.detection_row(source, split='test', scope='global', config=config,
                                     metadata_ref='evidence.json', manifest_rows=manifest)


def test_missing_columns_are_explicit_instead_of_filled(tmp_path, consolidation):
    path = tmp_path / 'summary.csv'
    path.write_text('\ufeffmethod,AP50\na,0.2\n', encoding='utf-8')
    with pytest.raises(ValueError, match='window_us'):
        consolidation.read_csv(path, ('method', 'AP50', 'window_us'))


def test_column_audit_reports_missing_reference(tmp_path, consolidation):
    path = tmp_path / 'summary.csv'
    consolidation.write_csv(path, [{'seed': 42, 'seed_count': 1, 'sequence': 'a', 'window_us': 10000,
                                   'git_hash': 'not_available', 'config_ref': 'missing.json',
                                   'metadata_ref': 'missing.json'}])
    record = consolidation.audit_output_columns(tmp_path, [path])[0]
    assert record['status'] == 'MISSING_FIELDS'
    assert record['missing_reference_files'] == ['missing.json']


def test_latency_without_warmup_is_rejected(tmp_path, consolidation):
    metadata = tmp_path / 'latency_metadata.json'
    metadata.write_text('{}')
    source = {key: '1' for key in consolidation.SUMMARY_COLUMNS}
    source.update(method='ssdlite320', device='cpu', window_us=10000, stage='total_calc_ms',
                  status='MEASURED', metadata_ref='latency_metadata.json', warmup='0')
    path = tmp_path / 'latency.csv'
    consolidation.write_csv(path, [source])
    with pytest.raises(ValueError, match='warm-up'):
        consolidation.load_latency([path], tmp_path)


@pytest.mark.parametrize('map_stage', ('map_io', 'map_io_ms'))
def test_stereo_maps_loaded_during_setup_do_not_become_zero_latency(tmp_path, consolidation, map_stage):
    (tmp_path / 'metadata.json').write_text('{"status": "COMPLETE"}')
    source = {'method': 'event_time_surface_SGBM', 'device': 'cpu', 'sequence': 'a',
              'window_us': 25000, 'sample_count': 10, 'repeat_count': 3, 'measurement_count': 30,
              'warmup_count': 10, 'status': 'COMPLETE', 'metadata_ref': 'metadata.json',
              f'{map_stage}_median_ms': '', f'{map_stage}_p95_ms': '',
              'total_calc_ms_median_ms': 12.0, 'total_calc_ms_p95_ms': 20.0}
    path = tmp_path / 'summary.csv'
    consolidation.write_csv(path, [source])
    rows, _ = consolidation.load_stereo_latency(path, tmp_path)
    assert rows[0]['stage'] == map_stage
    assert rows[0]['median_ms'] == '' and rows[0]['status'] == 'NOT_PER_REQUEST'
    assert rows[1]['median_ms'] == '12.0'


def test_multiple_latency_machines_are_not_pooled(tmp_path, consolidation):
    run_dir = tmp_path / 'results/metrics/trial'
    run_dir.mkdir(parents=True)
    (run_dir / 'run_metadata.json').write_text(json.dumps({
        'settings': {'model': 'ssdlite320'}, 'model': {'num_parameters': 100}, 'git_hash': 'not_available'}))
    consolidation.write_csv(run_dir / 'epochs.csv', [{'epoch_seconds': 12.0}])
    consolidation.write_csv(tmp_path / 'results/metrics/phase4_detector_trials.csv',
                            [{'trial': 'trial', 'sessions': 1}])
    descriptor = {'run': 'trial', 'model': 'ssdlite320', 'learning_rate': .005, 'epoch': 5,
                  'archive_file': 'absent.zip', 'checkpoint_sha256': 'hash'}
    summaries = [{'method': 'ssdlite320', 'split': split, 'AP50': .2, 'precision': .3,
                  'recall': .1, 'F1': .15, 'score_threshold': .2, 'window_us': 10000}
                 for split in ('validation', 'test')]
    latency = [{'method': 'ssdlite320', 'device': 'cpu', 'stage': 'total_calc_ms', 'median_ms': value,
                'p95_ms': value, 'window_us': 10000, 'summary_ref': f'summary{i}.csv',
                'machine_ref': f'machine{i}.json'} for i, value in enumerate((10, 30))]
    duel, _ = consolidation.detector_duel(tmp_path, {'detectors': [descriptor], 'seed': 42},
                                          summaries, latency, tmp_path)
    assert duel[0]['cpu_latency_median_ms'] == ''
    assert duel[0]['cpu_latency_status'] == 'MULTIPLE_RUNS_SEE_LATENCY_CSV'
    assert duel[0]['checkpoint_bytes'] == ''
    assert duel[0]['training_peak_status'] == 'NOT_MEASURED'


def test_latency_audit_checks_referenced_versions(tmp_path, consolidation):
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'hardware': {}, 'seed': 42, 'git_hash': 'not_available'}))
    source = {key: '1' for key in consolidation.SUMMARY_COLUMNS}
    source.update(method='ssdlite320', device='cpu', window_us=10000, stage='total_calc_ms',
                  status='MEASURED', metadata_ref='metadata.json', summary_ref='phase5_latency.csv')
    path = tmp_path / 'phase5_latency.csv'
    consolidation.write_csv(path, [source])
    audit = consolidation.audit_output_columns(tmp_path, [path])[0]
    assert audit['status'] == 'MISSING_FIELDS'
    assert audit['metadata_missing_keys'] == [{'metadata_ref': 'metadata.json', 'missing_keys': ['versions']}]


def test_explicitly_excluded_diagnostic_latency_is_rejected(tmp_path, consolidation):
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'exclude_from_consolidation': True}))
    source = {key: '1' for key in consolidation.SUMMARY_COLUMNS}
    source.update(method='ssdlite320', device='cpu', window_us=10000, stage='total_calc_ms',
                  status='MEASURED', metadata_ref='metadata.json')
    path = tmp_path / 'latency.csv'
    consolidation.write_csv(path, [source])
    with pytest.raises(ValueError, match='explicitly excluded'):
        consolidation.load_latency([path], tmp_path)


def test_duel_selector_requires_supplied_summary_and_normalizes_paths(tmp_path, consolidation):
    path = tmp_path / 'summary.csv'
    path.write_text('column\n')
    selected = consolidation.duel_summary_selectors(tmp_path, ['summary.csv'], cpu_path=path.resolve())
    assert selected == {'cpu': 'summary.csv'}
    with pytest.raises(ValueError, match='input --latency-summary'):
        consolidation.duel_summary_selectors(tmp_path, ['summary.csv'], gpu_path='other.csv')


@pytest.fixture
def explicit_duel(tmp_path, consolidation):
    run_dir = tmp_path / 'results/metrics/trial'
    run_dir.mkdir(parents=True)
    (run_dir / 'run_metadata.json').write_text(json.dumps({
        'settings': {'model': 'ssdlite320'}, 'model': {'num_parameters': 100}, 'git_hash': 'not_available'}))
    consolidation.write_csv(run_dir / 'epochs.csv', [{'epoch_seconds': 12.0}])
    consolidation.write_csv(tmp_path / 'results/metrics/phase4_detector_trials.csv',
                            [{'trial': 'trial', 'sessions': 1}])
    descriptor = {'run': 'trial', 'model': 'ssdlite320', 'learning_rate': .005, 'epoch': 5,
                  'archive_file': 'absent.zip', 'checkpoint_sha256': 'expected_hash'}
    summaries = [{'method': 'ssdlite320', 'split': split, 'AP50': .2, 'precision': .3,
                  'recall': .1, 'F1': .15, 'score_threshold': .2, 'window_us': 10000}
                 for split in ('validation', 'test')]
    (tmp_path / 'gpu_metadata.json').write_text(json.dumps({'models': [{
        'settings': {'model': 'ssdlite320'}, 'checkpoint': {'sha256': 'expected_hash'},
        'inference_peak_allocated_bytes': 345, 'inference_peak_reserved_bytes': 678,
        'inference_peak_scope': 'SYNTHETIC_TEST_ONLY inference, not training'}]}))
    latency = []
    for source, device, total, model, reference in (
            ('local.csv', 'cpu', 1, .5, 'local_metadata.json'),
            ('colab_cpu.csv', 'cpu', 150, 100, 'cpu_metadata.json'),
            ('colab_gpu.csv', 'cuda', 30, 20, 'gpu_metadata.json')):
        for stage, value in (('total_calc_ms', total), ('model_ms', model)):
            latency.append({'method': 'ssdlite320', 'device': device, 'stage': stage, 'window_us': 10000,
                            'median_ms': value, 'p95_ms': value + 2, 'summary_ref': source,
                            'machine_ref': reference})
    # GPU-source baseline remains an independent CPU result; it never enters the detector duel.
    latency.append({'method': 'baseline_active_regions', 'device': 'cpu', 'stage': 'total_calc_ms',
                    'window_us': 10000, 'median_ms': .1, 'p95_ms': .2,
                    'summary_ref': 'colab_gpu.csv', 'machine_ref': 'gpu_metadata.json'})
    return {'root': tmp_path, 'config': {'detectors': [descriptor], 'seed': 42},
            'global_rows': summaries, 'latency': latency, 'checkpoint_dir': tmp_path,
            'duel_summaries': {'cpu': 'colab_cpu.csv', 'gpu': 'colab_gpu.csv'}}


def test_explicit_duel_preserves_all_series_and_uses_only_named_sources(consolidation, explicit_duel):
    original_count = len(explicit_duel['latency'])
    rows, _ = consolidation.detector_duel(**explicit_duel)
    row = rows[0]
    assert row['cpu_latency_median_ms'] == 150  # The smaller local result is not selected.
    assert row['cpu_model_median_ms'] == 100
    assert row['gpu_latency_median_ms'] == 30
    assert row['gpu_model_median_ms'] == 20
    assert row['cpu_latency_summary_ref'] == 'colab_cpu.csv'
    assert row['gpu_latency_summary_ref'] == 'colab_gpu.csv'
    assert row['gpu_inference_peak_allocated_bytes'] == 345
    assert row['gpu_inference_peak_reserved_bytes'] == 678
    assert row['training_peak_allocated_bytes'] == '' and row['training_peak_status'] == 'NOT_MEASURED'
    assert len(explicit_duel['latency']) == original_count


@pytest.mark.parametrize('stage', ('total_calc_ms', 'model_ms'))
def test_explicit_duel_rejects_duplicate_selected_stage(consolidation, explicit_duel, stage):
    duplicate = next(row for row in explicit_duel['latency']
                     if row['summary_ref'] == 'colab_cpu.csv' and row['stage'] == stage)
    explicit_duel['latency'].append(dict(duplicate))
    with pytest.raises(ValueError, match='exactly one'):
        consolidation.detector_duel(**explicit_duel)


def test_training_memory_uses_recorded_epoch_peaks_instead_of_preflight(consolidation):
    rows = [dict(zip(('training_peak_gpu_allocated_bytes', 'epoch_peak_gpu_allocated_bytes',
                     'epoch_peak_gpu_reserved_bytes'), values))
            for values in (('100', '130', '200'), ('120', '125', '180'))]
    report = consolidation.training_memory(rows)
    assert report['training_peak_allocated_bytes'] == 120
    assert report['epoch_peak_allocated_bytes'] == 130
    assert report['epoch_peak_reserved_bytes'] == 200
    assert report['training_peak_status'] == 'MEASURED_PYTORCH_ALLOCATED'
    assert 'before validation' in report['training_peak_scope']


def test_legacy_epoch_log_does_not_invent_training_memory(consolidation):
    report = consolidation.training_memory([{'epoch_seconds': '100'}])
    assert report['training_peak_allocated_bytes'] == ''
    assert report['training_peak_status'] == 'NOT_MEASURED'


@pytest.mark.parametrize('values', (('nan', '200', '300'), ('-1', '200', '300'),
                                  ('0', '200', '300'), ('300', '200', '400'),
                                  ('100', '300', '200'), ('1.5', '200', '300'), ('', '200', '300')))
def test_invalid_training_memory_is_rejected(consolidation, values):
    row = dict(zip(('training_peak_gpu_allocated_bytes', 'epoch_peak_gpu_allocated_bytes',
                    'epoch_peak_gpu_reserved_bytes'), values))
    with pytest.raises(ValueError, match='memory counters'):
        consolidation.training_memory([row])


def test_partial_training_memory_columns_are_rejected(consolidation):
    with pytest.raises(ValueError, match='memory counters'):
        consolidation.training_memory([{'training_peak_gpu_allocated_bytes': '100'}])


def test_selected_archive_binds_training_logs_before_reporting_memory(consolidation, explicit_duel):
    import zipfile

    root = explicit_duel['root']
    descriptor = explicit_duel['config']['detectors'][0]
    descriptor['member'] = 'trial/best.pt'
    archive_path = root / descriptor['archive_file']
    run = root / 'results/metrics/trial'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.writestr('trial/best.pt', b'SYNTHETIC_TEST_ONLY')
        for name in ('epochs.csv', 'run_metadata.json'):
            archive.write(run / name, f'trial/{name}')
    descriptor['archive_sha256'] = consolidation.file_sha(archive_path)
    rows, _ = consolidation.detector_duel(**explicit_duel)
    assert rows[0]['training_logs_verification'] == 'VERIFIED_SELECTED_ARCHIVE_BYTES'
    with (run / 'epochs.csv').open('a') as stream:
        stream.write('13.0\n')
    with pytest.raises(ValueError, match='training log differs'):
        consolidation.detector_duel(**explicit_duel)


@pytest.mark.parametrize('status', ('RUNNING', 'INTERRUPTED', 'FAILED', None))
def test_partial_run_metadata_cannot_authorize_a_complete_latency_csv(tmp_path, consolidation, status):
    (tmp_path / 'metadata.json').write_text(json.dumps({'status': status}))
    source = {key: '1' for key in consolidation.SUMMARY_COLUMNS}
    source.update(method='ssdlite320', device='cpu', window_us=10000, stage='total_calc_ms',
                  status='MEASURED', metadata_ref='metadata.json')
    path = tmp_path / 'latency.csv'
    consolidation.write_csv(path, [source])
    with pytest.raises(ValueError, match='metadata must be COMPLETE'):
        consolidation.load_latency([path], tmp_path)
    source = {'method': 'event_time_surface_SGBM', 'device': 'cpu', 'sequence': 'a', 'window_us': 25000,
              'sample_count': 1, 'repeat_count': 1, 'measurement_count': 1, 'warmup_count': 1,
              'status': 'COMPLETE', 'metadata_ref': 'metadata.json', 'total_calc_ms_median_ms': 1,
              'total_calc_ms_p95_ms': 2}
    consolidation.write_csv(path, [source])
    with pytest.raises(ValueError, match='metadata must be COMPLETE'):
        consolidation.load_stereo_latency(path, tmp_path)


@pytest.mark.parametrize('samples,repeats,measured,warmup', ((0, 1, 1, 1), (2, 3, 5, 1),
                                                         (1, 1, 1, 0), (1, -1, 1, 1)))
def test_incomplete_latency_counts_are_rejected(consolidation, samples, repeats, measured, warmup):
    with pytest.raises(ValueError, match='complete sample/repeat'):
        consolidation.require_latency_counts(samples, repeats, measured, warmup)


def test_explicit_duel_rejects_wrong_window(consolidation, explicit_duel):
    for row in explicit_duel['latency']:
        if row['summary_ref'] == 'colab_cpu.csv':
            row['window_us'] = 5000
    with pytest.raises(ValueError, match='exactly one 10 ms'):
        consolidation.detector_duel(**explicit_duel)


def test_partial_window_results_are_not_consolidated(tmp_path, consolidation):
    report = tmp_path / 'results/reports/phase5_window_sensitivity.json'
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'status': 'RUNNING'}))
    partial = tmp_path / 'results/metrics/phase5_window_sensitivity.csv'
    partial.parent.mkdir(parents=True)
    partial.write_text('deliberately incomplete CSV')
    rows, sources, status = consolidation.load_window_validation(tmp_path)
    assert rows == sources == [] and status == 'RUNNING'


@pytest.fixture
def window_inputs(tmp_path, consolidation):
    config_path = tmp_path / 'configs/phase5_window_sensitivity.json'
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps({'split': 'validation', 'sequence': 'validation_seq',
                                     'expected_examples': 1, 'training_enabled': False}))
    frozen = tmp_path / 'configs/phase4_final_evaluation.json'
    frozen.write_text(json.dumps({'status': 'SYNTHETIC_TEST_ONLY'}))
    metrics = {'TP': 1, 'FP': 1, 'FN': 1, 'precision': .5, 'recall': .5,
               'F1': .5, 'mean_iou': .7, 'AP50': .2}
    original = tmp_path / 'results/metrics/phase4_validation_comparison.csv'
    consolidation.write_csv(original, [{'method': method, **metrics} for method in consolidation.METHODS])
    path = tmp_path / 'results/metrics/phase5_window_sensitivity.csv'
    rows = []
    for method in consolidation.METHODS:
        for window in consolidation.WINDOWS_US:
            rows.append({'source_status': 'SYNTHETIC_TEST_ONLY', 'method': method, 'split': 'validation',
                         'sequence': 'validation_seq', 'examples': 1, 'gt_count': 2, 'window_us': window,
                         'c_max': 12, 'tau_us': 10000, 'score_threshold': .2, 'ap_score_threshold': .001,
                         'seed': 42, 'seed_count': 1, 'device': 'cpu', 'status': 'COMPLETE',
                         'metric_origin': 'COPIED_ORIGINAL_VALIDATION_NO_REPLAY' if window == 10000 else 'NEW_VALIDATION_INFERENCE',
                         'metadata_ref': 'results/reports/phase5_window_sensitivity.json', **metrics})
    consolidation.write_csv(path, rows)
    report_path = tmp_path / 'results/reports/phase5_window_sensitivity.json'
    report_path.parent.mkdir(parents=True)
    report = {'status': 'COMPLETE', 'posthoc_validation_diagnostic_after_frozen_official_test': True,
              'checkpoint_or_threshold_selection_performed': False, 'test_evaluation': 'NOT_RUN',
              'config_sha256': consolidation.file_sha(config_path), 'frozen_config_sha256': consolidation.file_sha(frozen),
              'output_csv_sha256': consolidation.file_sha(path), 'git_hash': 'not_available',
              'samples': [{'t_end_us': 10000}]}
    report_path.write_text(json.dumps(report))
    return tmp_path, path, rows, report_path, report


def test_window_metrics_keep_nine_separate_validation_groups(consolidation, window_inputs):
    root, _, _, _, _ = window_inputs
    rows, sources, status = consolidation.load_window_validation(root)
    assert status == 'COMPLETE' and len(rows) == 9 and len(sources) == 3
    assert {(row['method'], int(row['window_us'])) for row in rows} == {
        (method, window) for method in consolidation.METHODS for window in (5000, 10000, 20000)}
    assert {row['split'] for row in rows} == {'validation'}
    assert {row['scope'] for row in rows} == {'POSTHOC_VALIDATION_ONLY_AFTER_FROZEN_OFFICIAL_TEST'}


@pytest.mark.parametrize('problem', ('duplicate_window', 'test_split', 'changed_reference'))
def test_window_metrics_reject_wrong_scope_or_grouping(consolidation, window_inputs, problem):
    root, path, rows, report_path, report = window_inputs
    if problem == 'duplicate_window':
        rows[0]['window_us'] = 10000
    elif problem == 'test_split':
        rows[0]['split'] = 'test'
    else:
        rows[1]['AP50'] = .9
    consolidation.write_csv(path, rows)
    report['output_csv_sha256'] = consolidation.file_sha(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        consolidation.load_window_validation(root)


def test_partial_window_latency_is_ignored(tmp_path, consolidation):
    path = tmp_path / 'results/metrics/phase5_window_latency_cpu/latency_metadata.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'status': 'RUNNING'}))
    rows, sources, status = consolidation.load_window_latency(tmp_path)
    assert rows == sources == [] and status == 'RUNNING'


def test_window_latency_groups_each_method_window_stage(tmp_path, consolidation):
    frozen = tmp_path / 'configs/phase4_final_evaluation.json'
    frozen.parent.mkdir(parents=True)
    frozen.write_text('{}')
    folder = tmp_path / 'results/metrics/phase5_window_latency_cpu'
    folder.mkdir(parents=True)
    metadata = {'status': 'COMPLETE', 'source_status': 'REAL_DSEC_MOD_VALIDATION_WINDOW_SENSITIVITY_LATENCY',
                'actual_windows_us': [5000, 10000, 20000], 'test_evaluation': 'NOT_RUN',
                'config_sha256': consolidation.file_sha(frozen), 'selected_samples': [{'sequence': 'validation_seq'}],
                'seed': 42, 'seed_count': 1, 'sequence_count': 1}
    (folder / 'latency_metadata.json').write_text(json.dumps(metadata))
    rows = []
    for method in consolidation.METHODS:
        for window in consolidation.WINDOWS_US:
            for stage in consolidation.LATENCY_STAGES:
                rows.append({'method': method, 'device': 'cpu', 'window_us': window, 'stage': stage,
                             'median_ms': 1, 'p95_ms': 2, 'measurement_count': 1, 'sample_count': 1,
                             'repeats': 1, 'warmup': 1, 'batch_size': 1, 'status': 'MEASURED',
                             'metadata_ref': 'latency_metadata.json'})
    summary = folder / 'latency_summary.csv'
    consolidation.write_csv(summary, rows)
    loaded, _, status = consolidation.load_window_latency(tmp_path)
    assert status == 'COMPLETE' and len(loaded) == 90
    assert {row['split'] for row in loaded} == {'validation'}
    rows[0] = dict(rows[1])
    consolidation.write_csv(summary, rows)
    with pytest.raises(ValueError, match='90 unique'):
        consolidation.load_window_latency(tmp_path)
