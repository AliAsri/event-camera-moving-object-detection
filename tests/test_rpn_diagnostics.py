"""SYNTHETIC_TEST_ONLY: per-GT stage coverage and disappearance attribution."""

import numpy as np
import pytest
import torch
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from pfe_events.detection_metrics import match_boxes
from pfe_events.rpn_diagnostics import analyze_gt_stages, capture_fasterrcnn_stages, classify_disappearance


STAGES = ('rpn_final', 'roi_regressed', 'roi_score_native', 'roi_valid',
          'roi_nms', 'roi_cap', 'roi_operational')


def stage_ious(**overrides):
    values = {name: 0.0 for name in STAGES}
    values.update(overrides)
    return values


@pytest.mark.parametrize('proposals', ([], [[0, 0, 10, 10]]))
def test_negative_image_keeps_stage_counts_without_inventing_gt(proposals):
    report = analyze_gt_stages([], {'rpn_final': proposals})
    assert report == {'stage_counts': {'rpn_final': len(proposals)}, 'per_gt': []}


def test_empty_stage_and_unaligned_nonempty_stage_have_distinct_best_indices():
    report = analyze_gt_stages([[0, 0, 10, 10]],
                              {'empty': [], 'background': [[20, 20, 30, 30], [40, 40, 50, 50]]})
    row = report['per_gt'][0]
    assert report['stage_counts'] == {'empty': 0, 'background': 2}
    assert row['best_iou'] == {'empty': 0, 'background': 0}
    assert row['best_index'] == {'empty': -1, 'background': 0}


def test_any_proposal_coverage_is_not_one_to_one_operating_recall():
    targets = [[0, 0, 10, 10], [2, 0, 12, 10]]
    proposals = [[1, 0, 11, 10]]
    report = analyze_gt_stages(targets, {'rpn_final': proposals})
    assert [row['best_iou']['rpn_final'] for row in report['per_gt']] == pytest.approx([9 / 11, 9 / 11])
    assert [row['best_index']['rpn_final'] for row in report['per_gt']] == [0, 0]
    assert sum(row['best_iou']['rpn_final'] >= .5 for row in report['per_gt']) == 2
    official = match_boxes(proposals, targets)
    assert (official['TP'], official['FN']) == (1, 1)


def test_regression_can_lose_one_gt_and_rescue_another_with_equal_aggregate_coverage():
    report = analyze_gt_stages([[0, 0, 10, 10], [30, 0, 40, 10]], {
        'rpn_final': [[0, 0, 10, 10], [100, 0, 110, 10]],
        'roi_regressed': [[100, 0, 110, 10], [30, 0, 40, 10]],
    })
    before = [row['best_iou']['rpn_final'] >= .5 for row in report['per_gt']]
    after = [row['best_iou']['roi_regressed'] >= .5 for row in report['per_gt']]
    assert before == [True, False]
    assert after == [False, True]
    assert sum(before) == sum(after) == 1


def test_area_boundaries_match_existing_small_medium_large_policy():
    boxes = [[0, 0, 23, 11], [30, 0, 157, 2], [170, 0, 204, 27], [220, 0, 250, 31]]
    report = analyze_gt_stages(boxes, {'rpn_final': []})
    assert [row['gt_index'] for row in report['per_gt']] == [0, 1, 2, 3]
    assert [row['area_px2'] for row in report['per_gt']] == [253, 254, 918, 930]
    assert [row['area_bin'] for row in report['per_gt']] == ['small', 'medium', 'medium', 'large']
    custom = analyze_gt_stages([[0, 0, 1, 1], [2, 0, 4, 1], [5, 0, 8, 1]],
                               {'rpn_final': []}, area_thresholds=(1, 2))
    assert [row['area_bin'] for row in custom['per_gt']] == ['small', 'medium', 'large']


def test_best_iou_is_not_zeroed_below_the_coverage_threshold_and_ties_use_first_index():
    report = analyze_gt_stages([[0, 0, 1, 1]],
                              {'rpn_final': [[0, 0, 2, 1], [0, 0, 2, 1]]}, iou_threshold=.75)
    assert report['per_gt'][0]['best_iou']['rpn_final'] == .5
    assert report['per_gt'][0]['best_index']['rpn_final'] == 0
    values = stage_ious(roi_operational=.5)
    assert classify_disappearance(values) == 'final_available_unmatched'
    assert classify_disappearance(values, iou_threshold=.500001) == 'no_aligned_rpn_or_roi'


def test_stage_analysis_does_not_modify_input_arrays():
    gt = np.array([[0, 0, 10, 10]], dtype=np.float32)
    proposals = np.array([[1, 0, 11, 10]], dtype=np.float32)
    gt_before, proposals_before = gt.copy(), proposals.copy()
    analyze_gt_stages(gt, {'rpn_final': proposals})
    np.testing.assert_array_equal(gt, gt_before)
    np.testing.assert_array_equal(proposals, proposals_before)


@pytest.mark.parametrize('boxes', (
    [[0, 0, 0, 1]], [[2, 0, 1, 1]], [[-1, 0, 1, 1]],
    [[0, 0, np.nan, 1]], [[0, 0, np.inf, 1]], [[0, 0, 1]],
))
def test_invalid_gt_and_stage_boxes_are_rejected(boxes):
    with pytest.raises(ValueError):
        analyze_gt_stages(boxes, {'rpn_final': []})
    with pytest.raises(ValueError):
        analyze_gt_stages([[0, 0, 1, 1]], {'rpn_final': boxes})


@pytest.mark.parametrize('bounds', ((0, 918), (253, 253), (918, 253), (253, np.inf), (np.nan, 918), (True, 918)))
def test_invalid_area_thresholds_are_rejected(bounds):
    with pytest.raises(ValueError):
        analyze_gt_stages([], {'rpn_final': []}, area_thresholds=bounds)


@pytest.mark.parametrize('threshold', (0, -1, 1.01, np.nan, np.inf, True))
def test_invalid_iou_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        analyze_gt_stages([], {'rpn_final': []}, iou_threshold=threshold)
    with pytest.raises(ValueError):
        classify_disappearance(stage_ious(), iou_threshold=threshold)


@pytest.mark.parametrize('last_aligned,reason', (
    ('rpn_final', 'roi_regression_alignment_lost'),
    ('roi_regressed', 'roi_native_score_removed'),
    ('roi_score_native', 'roi_min_size_removed'),
    ('roi_valid', 'roi_nms_removed'),
    ('roi_nms', 'detection_cap_removed'),
    ('roi_cap', 'operational_score_removed'),
    ('roi_operational', 'final_available_unmatched'),
))
def test_disappearance_uses_the_last_aligned_stage(last_aligned, reason):
    last = STAGES.index(last_aligned)
    values = {stage: 1.0 if index <= last else 0.0 for index, stage in enumerate(STAGES)}
    assert classify_disappearance(values) == reason


def test_matched_flag_distinguishes_detection_from_available_unmatched_final_box():
    values = dict.fromkeys(STAGES, 1.0)
    assert classify_disappearance(values, matched=True) == 'detected'
    assert classify_disappearance(values, matched=False) == 'final_available_unmatched'
    assert classify_disappearance(stage_ious()) == 'no_aligned_rpn_or_roi'


def test_later_roi_alignment_is_not_hidden_by_an_unaligned_rpn_stage():
    assert classify_disappearance(stage_ious(roi_regressed=.8)) == 'roi_native_score_removed'


def test_nms_can_remove_coverage_even_when_its_surviving_proposal_overlaps_the_removed_one():
    target = [[0, 0, 10, 10]]
    good, suppressor = [2.5, 0, 12.5, 10], [3.5, 0, 13.5, 10]
    # A higher-scored suppressor can remove good at native RPN NMS=.7:
    # their IoU is 9/11, while its own GT IoU is only 13/27 (<.5).
    overlap = analyze_gt_stages([good], {'suppressor': [suppressor]})['per_gt'][0]['best_iou']['suppressor']
    assert overlap == pytest.approx(9 / 11) and overlap > .7
    stages = {stage: [good, suppressor] for stage in STAGES[:4]}
    stages.update({stage: [suppressor] for stage in STAGES[4:]})
    report = analyze_gt_stages(target, stages)
    values = report['per_gt'][0]['best_iou']
    assert values['roi_valid'] == pytest.approx(.6)
    assert values['roi_nms'] == pytest.approx(13 / 27)
    assert classify_disappearance(values) == 'roi_nms_removed'


def test_disappearance_requires_all_pipeline_stages():
    values = stage_ious()
    del values['roi_cap']
    with pytest.raises((KeyError, ValueError)):
        classify_disappearance(values)


@pytest.fixture
def tiny_detector(monkeypatch):
    def forbidden_download(*args, **kwargs):
        pytest.fail('Synthetic stage capture must not download weights')
    monkeypatch.setattr(torch.hub, 'download_url_to_file', forbidden_download)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        backbone = nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1)
        model = FasterRCNN(backbone, num_classes=2, min_size=64, max_size=64,
                          rpn_anchor_generator=AnchorGenerator(sizes=((8, 16),), aspect_ratios=((1.0,),)),
                          box_roi_pool=MultiScaleRoIAlign(featmap_names=['0'], output_size=3, sampling_ratio=2),
                          rpn_pre_nms_top_n_test=20, rpn_post_nms_top_n_test=10,
                          box_score_thresh=.001, box_detections_per_img=5)
        model.eval()
        image = torch.linspace(0, 1, 3 * 64 * 64).reshape(3, 64, 64)
        try:
            yield model, image
        finally:
            torch.set_num_threads(previous_threads)


def hooks_snapshot(model):
    return (dict(model.rpn.anchor_generator._forward_hooks), dict(model.rpn.head._forward_hooks))


def assert_model_state_unchanged(model, expected_state):
    assert expected_state.keys() == model.state_dict().keys()
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in expected_state.items())
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not model.training


def test_native_capture_preserves_outputs_lineage_weights_and_hooks(tiny_detector):
    model, image = tiny_detector
    original_rpn, original_roi = model.rpn.filter_proposals, model.roi_heads.postprocess_detections
    original_hooks = hooks_snapshot(model)
    assert 'filter_proposals' not in model.rpn.__dict__
    assert 'postprocess_detections' not in model.roi_heads.__dict__
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    with torch.inference_mode():
        expected = model([image])[0]
        with capture_fasterrcnn_stages(model, operating_score=.5) as trace:
            observed = model([image])[0]
    assert trace['rpn_native_exact'] is trace['roi_native_exact'] is True
    assert trace['transformed_image_size'] == [64, 64]
    assert len(expected['boxes']) > 0
    for key in expected:
        assert torch.equal(observed[key], expected[key])
        assert not observed[key].requires_grad
    for name, boxes in trace['stages'].items():
        ids = trace['lineage'][name]
        assert boxes.ndim == 2 and boxes.shape[1] == 4
        assert ids.shape == (len(boxes),) and ids.dtype.kind in 'iu'
        assert len(set(ids.tolist())) == len(ids)
        if name in trace['scores']:
            assert trace['scores'][name].shape == (len(boxes),)
    decoded = dict(zip(trace['lineage']['rpn_decoded_clipped'], trace['stages']['rpn_decoded_clipped'], strict=True))
    for name in ('rpn_topk', 'rpn_valid', 'rpn_objectness', 'rpn_nms', 'rpn_final'):
        for identifier, box in zip(trace['lineage'][name], trace['stages'][name], strict=True):
            np.testing.assert_array_equal(box, decoded[identifier])
    regressed = dict(zip(trace['lineage']['roi_regressed'], trace['stages']['roi_regressed'], strict=True))
    assert set(regressed) <= set(trace['lineage']['rpn_final'])
    for name in ('roi_score_native', 'roi_valid', 'roi_nms', 'roi_cap', 'roi_operational'):
        for identifier, box in zip(trace['lineage'][name], trace['stages'][name], strict=True):
            np.testing.assert_array_equal(box, regressed[identifier])
    np.testing.assert_array_equal(trace['stages']['roi_cap'], observed['boxes'].numpy())
    np.testing.assert_array_equal(trace['scores']['roi_cap'], observed['scores'].numpy())
    selected = observed['scores'] >= .5
    np.testing.assert_array_equal(trace['stages']['roi_operational'], observed['boxes'][selected].numpy())
    assert model.rpn.filter_proposals == original_rpn
    assert model.roi_heads.postprocess_detections == original_roi
    assert 'filter_proposals' not in model.rpn.__dict__
    assert 'postprocess_detections' not in model.roi_heads.__dict__
    assert hooks_snapshot(model) == original_hooks
    assert_model_state_unchanged(model, state)


def test_capture_exception_restores_existing_instance_methods_and_hooks(tiny_detector):
    model, image = tiny_detector
    original_rpn, original_roi = model.rpn.filter_proposals, model.roi_heads.postprocess_detections
    # Also exercise restoration of pre-existing instance overrides and caller hooks.
    model.rpn.filter_proposals = original_rpn
    model.roi_heads.postprocess_detections = original_roi
    handle = model.rpn.anchor_generator.register_forward_hook(lambda *args: None)
    original_hooks = hooks_snapshot(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    try:
        with pytest.raises(RuntimeError, match='synthetic capture failure'):
            with torch.inference_mode(), capture_fasterrcnn_stages(model) as trace:
                model([image])
                assert trace['rpn_native_exact'] and trace['roi_native_exact']
                raise RuntimeError('synthetic capture failure')
        assert model.rpn.__dict__['filter_proposals'] is original_rpn
        assert model.roi_heads.__dict__['postprocess_detections'] is original_roi
        assert hooks_snapshot(model) == original_hooks
        assert_model_state_unchanged(model, state)
    finally:
        handle.remove()


def test_capture_retains_native_empty_rpn_and_roi_outputs(tiny_detector):
    model, image = tiny_detector
    model.rpn.score_thresh = 1.0
    original_hooks = hooks_snapshot(model)
    original_rpn, original_roi = model.rpn.filter_proposals, model.roi_heads.postprocess_detections
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    with torch.inference_mode():
        expected = model([image])[0]
        with capture_fasterrcnn_stages(model) as trace:
            observed = model([image])[0]
    assert expected['boxes'].shape == observed['boxes'].shape == (0, 4)
    assert expected['scores'].shape == observed['scores'].shape == (0,)
    assert trace['rpn_native_exact'] is trace['roi_native_exact'] is True
    assert len(trace['stages']['rpn_valid']) > 0
    for name in ('rpn_objectness', 'rpn_final', *STAGES[1:]):
        assert trace['stages'][name].shape == (0, 4)
        assert trace['lineage'][name].shape == (0,)
    for key in expected:
        assert torch.equal(expected[key], observed[key])
    assert hooks_snapshot(model) == original_hooks
    assert model.rpn.filter_proposals == original_rpn
    assert model.roi_heads.postprocess_detections == original_roi
    assert model.rpn.score_thresh == 1.0
    assert_model_state_unchanged(model, state)
