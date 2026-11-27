"""SYNTHETIC_TEST_ONLY: stereo run preflight and pixel-weighted aggregation."""

from contextlib import nullcontext
import json

import cv2
import numpy as np
import pytest

from pfe_events import stereo_run
from pfe_events.stereo_metrics import disparity_metrics, depth_metrics
from pfe_events.stereo_run import aggregate_depth_bin, aggregate_metrics


def write_timeline(sequence, gt_times, image_times, png_ids):
    disparity = sequence / 'disparity'
    (disparity / 'event').mkdir(parents=True)
    (sequence / 'images').mkdir()
    (disparity / 'timestamps.txt').write_text(gt_times, encoding='utf-8')
    (sequence / 'images/timestamps.txt').write_text(image_times, encoding='utf-8')
    for png_id in png_ids:
        (disparity / 'event' / f'{png_id:06d}.png').touch()


def test_gt_timeline_accepts_single_timestamp(tmp_path):
    write_timeline(tmp_path, '1000\n', '1000\n', [0])
    paths, times = stereo_run._load_gt_timeline(tmp_path)
    assert [path.stem for path in paths] == ['000000']
    np.testing.assert_array_equal(times, np.array([1000], dtype=np.int64))


@pytest.mark.parametrize(('gt_times', 'image_times'), [('1000 1100\n', '1000\n1100\n'),
                                                    ('1000\n1000\n', '1000\n1000\n')])
def test_gt_timeline_requires_one_ordered_column(tmp_path, gt_times, image_times):
    write_timeline(tmp_path, gt_times, image_times, [0, 1])
    with pytest.raises(ValueError, match='one strictly increasing column'):
        stereo_run._load_gt_timeline(tmp_path)


@pytest.mark.parametrize('png_id', [-1, 1])
def test_gt_timeline_rejects_out_of_bounds_png_id(tmp_path, png_id):
    write_timeline(tmp_path, '1000\n', '1000\n', [png_id])
    with pytest.raises(ValueError, match='GT PNG IDs and global timestamps'):
        stereo_run._load_gt_timeline(tmp_path)


@pytest.mark.parametrize(('index', 'window'), [(0, 25), (1, 50)])
def test_run_rejects_unavailable_preview_before_processing(tmp_path, monkeypatch, index, window):
    configs = tmp_path / 'configs'
    configs.mkdir()
    config = {'seed': 42, 'opencv_threads': 1, 'sequence': 'synthetic', 'windows_us': [25],
              'preview_gt_index': index, 'preview_window_us': window}
    (configs / 'phase3_stereo.json').write_text(json.dumps(config), encoding='utf-8')
    write_timeline(tmp_path / 'data/DSEC/train/synthetic', '1000\n2000\n', '1000\n2000\n', [0, 1])
    monkeypatch.setattr(stereo_run, 'load_event_calibration', lambda path: {'Q': None})
    monkeypatch.setattr(stereo_run, 'load_rectify_map', lambda path: None)
    event_header = {'t_offset': np.array(0), 'events/t': np.array([1000, 2100])}
    monkeypatch.setattr(stereo_run.h5py, 'File', lambda *args: nullcontext(event_header))
    monkeypatch.setattr(stereo_run, '_gt_depth_statistics',
                        lambda *args: pytest.fail('Invalid preview reached the GT prepass.'))
    with pytest.raises(ValueError, match='preview timestamp or window'):
        stereo_run.run_stereo(tmp_path)
    assert not (tmp_path / 'results').exists()


@pytest.mark.parametrize(('disparities', 'expected'), [([0, 4, 16], 1), ([16, 140], 0), ([143, 144], 1)])
def test_gt_search_range_uses_both_bounds_and_only_valid_gt(tmp_path, disparities, expected):
    path = tmp_path / 'gt.png'
    raw = np.array([disparities], dtype=np.uint16) * 256
    assert cv2.imwrite(str(path), raw)
    Q = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 100], [0, 0, 5, 0]])
    _, outside = stereo_run._gt_depth_statistics([path], [0], Q,
                                                {'min_disparity': 16, 'num_disparities': 128})
    assert outside == expected


def test_gt_tertiles_report_missing_depths(tmp_path):
    path = tmp_path / 'gt.png'
    assert cv2.imwrite(str(path), np.zeros((2, 2), dtype=np.uint16))
    with pytest.raises(ValueError, match='No valid GT depths are available for depth tertiles'):
        stereo_run._gt_depth_statistics([path], [0], np.eye(4),
                                        {'min_disparity': 0, 'num_disparities': 128})


def test_aggregate_errors_are_weighted_by_pixels_not_frames():
    records = []
    for size, prediction in ((1, 2.0), (3, 4.0)):
        gt = np.ones((1, size), dtype=np.float32)
        valid = np.ones_like(gt, dtype=bool)
        records.append(disparity_metrics(gt * prediction, gt, valid, valid))
    result = aggregate_metrics(records)
    assert result['intersection_count'] == 4
    assert result['mae_px'] == pytest.approx(2.5)
    assert result['rmse_px'] == pytest.approx(np.sqrt(7))
    assert result['1pe_pct'] == 75
    assert result['3pe_pct'] == 0


def test_aggregate_missing_predictions_keep_coverage_and_undefined_errors():
    gt = np.ones((2, 2), dtype=np.float32)
    valid = np.ones_like(gt, dtype=bool)
    record = depth_metrics(np.full_like(gt, np.nan), gt, ~valid, valid)
    result = aggregate_metrics([record], depth=True)
    assert result['intersection_count'] == 0
    assert result['gt_without_valid_pred_count'] == 4
    assert result['pred_valid_on_gt_pct'] == 0
    assert result['mae_m'] is None
    assert result['rmse_m'] is None


def test_aggregate_no_records_is_not_an_experiment():
    with pytest.raises(ValueError):
        aggregate_metrics([])


def test_depth_bin_percentages_have_bin_numerators_and_full_image_denominators():
    gt = np.array([[1., 2., 3., 4.]])
    prediction = gt.copy()
    pred_valid = np.array([[True, True, False, True]])
    bins = [np.array([[True, False, False, False]]),
            np.array([[False, True, True, True]])]
    rows = [aggregate_depth_bin([depth_metrics(prediction, gt, pred_valid, mask)]) for mask in bins]
    assert [row['global_pixel_count'] for row in rows] == [4, 4]
    assert [row['global_pred_valid_count'] for row in rows] == [3, 3]
    assert [row['global_pred_valid_pct'] for row in rows] == [75, 75]
    assert [row['global_gt_valid_pct'] for row in rows] == [25, 75]
    assert [row['global_intersection_pct'] for row in rows] == [25, 50]
    assert sum(row['global_gt_valid_pct'] for row in rows) == 100
    assert sum(row['global_intersection_pct'] for row in rows) == 75
    assert [row['gt_without_valid_pred_count'] for row in rows] == [0, 1]


def test_second_sequence_config_and_middle_preview_without_touching_default_outputs(tmp_path, monkeypatch):
    config = {'seed': 42, 'opencv_threads': 1, 'sequence': 'other', 'windows_us': [25],
              'preview_gt_index': None, 'preview_window_us': 25, 'sgbm': {}}
    config_path = tmp_path / 'other.json'
    config_path.write_text(json.dumps(config), encoding='utf-8')
    write_timeline(tmp_path / 'data/DSEC/train/other', '1000\n2000\n3000\n', '1000\n2000\n3000\n', [0, 1, 2])
    monkeypatch.setattr(stereo_run, 'load_event_calibration', lambda path: {'Q': None})
    monkeypatch.setattr(stereo_run, 'load_rectify_map', lambda path: None)
    event_header = {'t_offset': np.array(0), 'events/t': np.array([900, 3100])}
    monkeypatch.setattr(stereo_run.h5py, 'File', lambda *args: nullcontext(event_header))
    seen = {}

    def stop(paths, indices, Q, sgbm):
        seen['indices'] = indices
        raise RuntimeError('SYNTHETIC_TEST_ONLY stop after preflight')

    monkeypatch.setattr(stereo_run, '_gt_depth_statistics', stop)
    with pytest.raises(RuntimeError, match='stop after preflight'):
        stereo_run.run_stereo(tmp_path, config_path, tmp_path / 'separate')
    assert seen['indices'] == [0, 1, 2]
    assert not (tmp_path / 'results').exists() and not (tmp_path / 'configs').exists()
