"""SYNTHETIC_TEST_ONLY: no optimizer action before the explicit checkpoint."""

import json
from unittest.mock import Mock

import pytest

from pfe_events.detection_training import require_checkpoint3, train_one_epoch


def test_missing_checkpoint_blocks_before_model_or_optimizer(tmp_path):
    model, optimizer = Mock(), Mock()
    with pytest.raises(RuntimeError, match='Checkpoint 3'):
        train_one_epoch(model, [], optimizer, 'cpu', tmp_path/'missing.json')
    model.train.assert_not_called()
    optimizer.zero_grad.assert_not_called()
    optimizer.step.assert_not_called()


@pytest.mark.parametrize('field', ['status','dataset_ready','split_verified',
                                  'real_gt_overlays_verified','data_license_resolved',
                                  'training_enabled','normalization_fitted_on','approved_by','approved_at'])
def test_incomplete_checkpoint_is_not_approval(tmp_path, field):
    record={'checkpoint':3,'status':'APPROVED','dataset_ready':True,'split_verified':True,
            'real_gt_overlays_verified':True,'data_license_resolved':True,'training_enabled':True,
            'normalization_fitted_on':'train','approved_by':'student','approved_at':'SYNTHETIC_TEST_ONLY'}
    record[field]=None
    path=tmp_path/'checkpoint.json'
    path.write_text(json.dumps(record),encoding='utf-8')
    with pytest.raises(RuntimeError, match='Checkpoint 3'):
        require_checkpoint3(path)
