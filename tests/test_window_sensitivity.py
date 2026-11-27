"""SYNTHETIC_TEST_ONLY: immutable validation diagnostic and historical metrics."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def sensitivity(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts'))
    spec = importlib.util.spec_from_file_location('window_sensitivity_tests', root / 'scripts/evaluate_window_sensitivity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def protocols():
    root = Path(__file__).resolve().parents[1]
    return (json.loads((root / 'configs/phase5_window_sensitivity.json').read_bytes()),
            json.loads((root / 'configs/phase4_final_evaluation.json').read_bytes()))


@pytest.mark.parametrize(('key', 'value'), [('split', 'test'), ('training_enabled', True),
    ('windows_us', [5000, 10000, 30000]), ('c_max', 20), ('tau_us', 20000),
    ('protocol_changes_allowed', True)])
def test_diagnostic_rejects_test_training_and_representation_changes(sensitivity, protocols, key, value):
    config, frozen = protocols
    sensitivity.validate_protocol(config, frozen)
    config[key] = value
    with pytest.raises(ValueError, match='fixed validation-only'):
        sensitivity.validate_protocol(config, frozen)


def test_diagnostic_rejects_new_operating_threshold(sensitivity, protocols):
    config, frozen = protocols
    config['detector_score_thresholds']['ssdlite320'] = .5
    with pytest.raises(ValueError, match='equal the frozen protocol'):
        sensitivity.validate_protocol(config, frozen)


def synthetic_rows():
    return [{'sequence': 'zurich_city_00_a', 'split': 'validation', 'annotation_index': i,
             'original_image_index': i, 't_end_us': 50_000_000 + i * 50_000} for i in range(1, 938)]


@pytest.mark.parametrize('corruption', ['test', 'duplicate', 'reordered'])
def test_diagnostic_requires_the_complete_ordered_validation_identity_set(sensitivity, corruption):
    rows = synthetic_rows()
    assert len(sensitivity.validate_rows(rows)) == 937
    if corruption == 'test':
        rows[0]['split'] = 'test'
    elif corruption == 'duplicate':
        rows[1]['annotation_index'] = 1
    else:
        rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match='without test images'):
        sensitivity.validate_rows(rows)


def synthetic_reference(sensitivity, frozen):
    points = {'active_regions': .9, 'ssdlite320_lr0p005': .2, 'fasterrcnn_lr0p001': .5}
    summary = [{'method': name, 'split': 'validation', 'sequence': 'zurich_city_00_a',
                'examples': 937, 'score_threshold': threshold, 'TP': 1, 'FP': 2, 'FN': 3,
                'precision': 1/3, 'recall': .25, 'F1': 2/7, 'mean_iou': .75, 'AP50': .5}
               for name, threshold in points.items()]
    records = [{key: str(value) for key, value in row.items()} for row in summary]
    return records, {'summary': summary}


def test_reference_metrics_are_copied_exactly_without_new_selection(sensitivity, protocols):
    _, frozen = protocols
    records, report = synthetic_reference(sensitivity, frozen)
    copied = sensitivity.reference_metrics(records, report, frozen)
    assert set(copied) == set(sensitivity.METHODS)
    assert copied['ssdlite320']['AP50'] == .5
    records[1]['AP50'] = '.9'
    with pytest.raises(ValueError, match='differs from its frozen report'):
        sensitivity.reference_metrics(records, report, frozen)


def test_reference_rejects_partial_validation_or_changed_threshold(sensitivity, protocols):
    _, frozen = protocols
    records, report = synthetic_reference(sensitivity, frozen)
    incomplete = deepcopy(records)
    incomplete[0]['examples'] = '936'
    with pytest.raises(ValueError, match='complete validation split'):
        sensitivity.reference_metrics(incomplete, report, frozen)
    records[0]['score_threshold'] = '.5'
    report['summary'][0]['score_threshold'] = .5
    with pytest.raises(ValueError, match='thresholds differ'):
        sensitivity.reference_metrics(records, report, frozen)
