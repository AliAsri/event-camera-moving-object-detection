"""SYNTHETIC_TEST_ONLY: model-specific cache routing and provenance guards."""

from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    result = {}
    for key, filename in (('predictor', 'predict_mod_detector.py'), ('legacy', 'predict_mod_ssdlite.py'),
                          ('comparison', 'compare_mod_validation.py')):
        spec = importlib.util.spec_from_file_location(f'cache_audit_{key}', scripts / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result[key] = module
    return result


@pytest.mark.parametrize('model,filename', (('ssdlite320', 'ssdlite_predictions.json'),
    ('fasterrcnn_mobilenet_v3_large_fpn', 'fasterrcnn_predictions.json')))
def test_default_cache_path_is_bound_to_the_requested_model(modules, tmp_path, model, filename):
    assert modules['predictor'].prediction_output_path(tmp_path, model) == tmp_path / 'data/derived/phase4_validation' / filename


@pytest.mark.parametrize('model', ('ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn'))
def test_existing_cache_is_refused_before_config_or_model_loading(modules, monkeypatch, tmp_path, model):
    predictor = modules['predictor']
    monkeypatch.setattr(predictor, 'ROOT', tmp_path)
    destination = predictor.prediction_output_path(tmp_path, model)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b'original predictions')
    loaded = []
    monkeypatch.setattr(predictor, 'load_selected_model', lambda *args: loaded.append(True))
    with pytest.raises(FileExistsError, match='Prediction cache already exists'):
        predictor.main(['--archive', 'missing.zip', '--model', model])
    assert destination.read_bytes() == b'original predictions' and not loaded


def test_legacy_ssdlite_runner_uses_the_same_early_overwrite_guard(modules, monkeypatch, tmp_path):
    legacy = modules['legacy']
    monkeypatch.setattr(legacy, 'ROOT', tmp_path)
    destination = tmp_path / 'existing.json'
    destination.write_bytes(b'original predictions')
    loaded = []
    monkeypatch.setattr(legacy, '_verified_run', lambda *args: loaded.append(True))
    with pytest.raises(FileExistsError):
        legacy.main(['--archive', 'missing.zip', '--output', str(destination)])
    assert destination.read_bytes() == b'original predictions' and not loaded


def test_cache_created_after_preflight_is_preserved_at_publication(modules, tmp_path):
    predictor = modules['predictor']
    destination = predictor.prediction_output_path(tmp_path, 'ssdlite320')
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b'another completed run')
    with pytest.raises(FileExistsError):
        predictor.publish_predictions(destination, {'predictions': []})
    assert destination.read_bytes() == b'another completed run'
    assert sorted(path.name for path in destination.parent.iterdir()) == [destination.name]


def test_publication_respects_another_writer_and_cleans_its_own_guard(modules, tmp_path, monkeypatch):
    predictor = modules['predictor']
    destination = tmp_path / 'new.json'
    guard = tmp_path / '.new.json.publish'
    guard.write_bytes(b'another writer')
    with pytest.raises(FileExistsError):
        predictor.publish_predictions(destination, {})
    assert guard.read_bytes() == b'another writer' and not destination.exists()
    guard.unlink()

    def interrupt(*args):
        raise KeyboardInterrupt('synthetic interruption')

    monkeypatch.setattr(predictor, 'atomic_json', interrupt)
    with pytest.raises(KeyboardInterrupt):
        predictor.publish_predictions(destination, {})
    assert not guard.exists() and not destination.exists()


def test_new_prediction_cache_can_be_published_once(modules, tmp_path):
    destination = tmp_path / 'new.json'
    modules['predictor'].publish_predictions(destination, {'predictions': [], 'optimizer_updates': 0})
    assert json.loads(destination.read_bytes()) == {'predictions': [], 'optimizer_updates': 0}
    assert sorted(path.name for path in tmp_path.iterdir()) == ['new.json']


@pytest.fixture(params=('ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn'))
def cache_evidence(request, modules):
    return make_cache_evidence(request.param, modules['comparison'])


def make_cache_evidence(identifier, comparison):
    run_name, learning_rate = comparison.DETECTOR_RUNS[identifier]
    name = 'ssdlite320_mobilenet_v3_large' if identifier == 'ssdlite320' else identifier
    representation = {'c_max': 12.0, 'window_us': 10000, 'tau_us': 10000.0}
    config = {'event_representation': representation, 'image_size': [480, 640],
              'models': {'ssdlite320': {'constructor': 'ssdlite320_mobilenet_v3_large'},
                         'fasterrcnn_mobilenet_v3_large_fpn': {}},
              'evaluation': {'ap_score_threshold': .001}}
    settings = {'model': identifier, 'lr': learning_rate, 'ap_score_threshold': .001, **representation}
    info = {'name': name, 'num_classes': 2, 'num_parameters': 100, 'transform': {'min_size': [320]},
            'postprocess': {'score_thresh': .001}, 'backbone_normalization_types': ['BatchNorm2d']}
    run = {'settings': settings, 'model': info, 'run_signature': 'a' * 64,
           'manifest_sha256': 'b' * 64, 'validation_examples': 2}
    checkpoint = {'archive': 'synthetic.zip', 'archive_sha256': 'c' * 64, 'sha256': 'd' * 64,
                  'member': f'{run_name}/best.pt', 'epoch': 2, 'run_signature': run['run_signature'],
                  'colab_manifest_sha256': run['manifest_sha256'], 'colab_validation_AP50': .3}
    samples = [{'sequence': 'zurich_city_00_a', 'annotation_index': i, 't_end_us': 10000 * i,
                'boxes': [[0, 0, 1, 1]], 'labels': [1]} for i in (1, 2)]
    cache = {'checkpoint': checkpoint, 'model': deepcopy(info), 'event_representation': deepcopy(representation),
             'sequence': 'zurich_city_00_a', 'validation_examples': 2, 'samples': samples,
             'predictions': [{'boxes': [], 'scores': [], 'labels': []} for _ in samples]}
    if identifier.startswith('fasterrcnn'):
        cache.update(settings=deepcopy(settings), run_metadata={key: run[key]
                     for key in ('run_signature', 'manifest_sha256', 'validation_examples')})
    epochs = [{'epoch': '1', 'validation_AP50': '.1'}, {'epoch': '2', 'validation_AP50': '.3'}]
    selection = {'event_representation': deepcopy(representation), 'detectors': [{
        'model': identifier, 'run': run_name, 'learning_rate': learning_rate,
        'archive_file': checkpoint['archive'], 'archive_sha256': checkpoint['archive_sha256'],
        'member': checkpoint['member'], 'checkpoint_sha256': checkpoint['sha256'],
        'epoch': 2, 'colab_validation_AP50': .3}]}
    return identifier, config, run, epochs, cache, selection


@pytest.mark.parametrize('frozen', (False, True))
def test_cache_validation_supports_both_real_provenance_schemas_before_and_after_freeze(modules, cache_evidence, frozen):
    identifier, config, run, epochs, cache, selection = cache_evidence
    modules['comparison']._validate_detector_cache(cache, config, identifier, run, epochs,
                                                   selection=selection if frozen else None)


@pytest.mark.parametrize('corruption', ('model', 'signature', 'epoch', 'ap', 'member', 'colab_manifest',
                                      'window', 'c_max', 'tau', 'ap_floor', 'learning_rate', 'length', 'settings'))
def test_cache_provenance_drift_is_rejected_before_comparing_metrics(modules, cache_evidence, corruption):
    identifier, config, run, epochs, cache, selection = cache_evidence
    if corruption == 'model':
        cache['model']['name'] = 'another_detector'
    elif corruption in ('signature', 'epoch', 'ap', 'member', 'colab_manifest'):
        field = {'signature': 'run_signature', 'ap': 'colab_validation_AP50', 'colab_manifest': 'colab_manifest_sha256'}.get(corruption, corruption)
        cache['checkpoint'][field] = {'epoch': 1, 'ap': .1, 'member': 'another_run/best.pt'}.get(corruption, 'different')
    elif corruption in ('window', 'c_max', 'tau'):
        field = {'window': 'window_us', 'tau': 'tau_us'}.get(corruption, corruption)
        cache['event_representation'][field] *= 2
    elif corruption == 'ap_floor':
        cache['model']['postprocess']['score_thresh'] = .5
    elif corruption == 'learning_rate':
        run['settings']['lr'] = .1
    elif corruption == 'length':
        cache['predictions'].pop()
    else:
        cache['settings'] = {**run['settings'], 'lr': .5}
    with pytest.raises(ValueError):
        modules['comparison']._validate_detector_cache(cache, config, identifier, run, epochs, selection=selection)


def test_frozen_checkpoint_hash_is_checked_in_addition_to_run_metadata(modules, cache_evidence):
    identifier, config, run, epochs, cache, selection = cache_evidence
    cache['checkpoint']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='frozen'):
        modules['comparison']._validate_detector_cache(cache, config, identifier, run, epochs, selection=selection)


def test_comparison_rejects_mislabeled_cache_before_metrics_and_preserves_existing_report(modules, cache_evidence,
                                                                                      monkeypatch, tmp_path):
    identifier, config, run, epochs, cache, _ = cache_evidence
    config_path = tmp_path / 'configs/phase4_detection.json'
    config_path.parent.mkdir()
    config_path.write_text(json.dumps(config), encoding='utf-8')
    prediction_dir = tmp_path / 'predictions'
    prediction_dir.mkdir()
    (prediction_dir / 'baseline_predictions.json').write_text(json.dumps({'window_us': 10000, 'image_size': [480, 640]}))
    evidence = [cache_evidence]
    if identifier.startswith('fasterrcnn'):
        evidence.insert(0, make_cache_evidence('ssdlite320', modules['comparison']))
    for model, _, proof, history, predictions, _ in evidence:
        folder = tmp_path / 'results/metrics' / modules['comparison'].DETECTOR_RUNS[model][0]
        folder.mkdir(parents=True)
        (folder / 'run_metadata.json').write_text(json.dumps(proof), encoding='utf-8')
        with (folder / 'epochs.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if model == identifier:
            predictions['model']['name'] = 'another_detector'
        filename = 'ssdlite_predictions.json' if model == 'ssdlite320' else 'fasterrcnn_predictions.json'
        (prediction_dir / filename).write_text(json.dumps(predictions), encoding='utf-8')
    report = tmp_path / 'results/reports/phase4_validation_comparison.json'
    report.parent.mkdir()
    report.write_bytes(b'original report')
    evaluated = []
    monkeypatch.setattr(modules['comparison'], 'evaluate_detection', lambda *args, **kwargs: evaluated.append(True))
    with pytest.raises(ValueError, match='model'):
        modules['comparison'].compare(tmp_path, prediction_dir, include_fasterrcnn=identifier.startswith('fasterrcnn'))
    assert not evaluated and report.read_bytes() == b'original report'


@pytest.mark.parametrize('drift', ('none', 'boxes', 'labels', 'identity', 'joint_identity'))
def test_common_gt_and_manifest_identity_are_checked_before_comparison(modules, tmp_path, drift):
    comparison = modules['comparison']
    rows = [{'split': 'validation', 'sequence': 'zurich_city_00_a', 'annotation_index': i, 't_end_us': 10000 * i}
            for i in range(1, 938)]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'rows': rows}), encoding='utf-8')
    samples = [{**{key: row[key] for key in ('sequence', 'annotation_index', 't_end_us')},
                'boxes': [[0, 0, 1, 1]], 'labels': [1]} for row in rows]
    digest = comparison.sha256(manifest.read_bytes()).hexdigest()
    baseline = {'source_manifest_sha256': digest, 'samples': deepcopy(samples)}
    detector = {'source_manifest_sha256': digest, 'samples': deepcopy(samples)}
    if drift == 'boxes':
        detector['samples'][0]['boxes'][0][2] = 2
    elif drift == 'labels':
        detector['samples'][0]['labels'] = [0]
    elif drift == 'identity':
        detector['samples'][0]['t_end_us'] += 1
    elif drift == 'joint_identity':
        detector['samples'][0]['t_end_us'] += 1
        baseline['samples'][0]['t_end_us'] += 1
    if drift == 'none':
        verified, verified_digest = comparison._validation_samples(tmp_path, {'manifest': 'manifest.json'}, baseline, detector)
        assert len(verified) == 937 and verified_digest == digest
    else:
        with pytest.raises(ValueError):
            comparison._validation_samples(tmp_path, {'manifest': 'manifest.json'}, baseline, detector)
