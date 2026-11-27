"""SYNTHETIC_TEST_ONLY checks for loss-component logging, validation loss and determinism."""

import json

import pytest
import torch

from pfe_events.detection_models import build_detector
from pfe_events.detection_training import configure_determinism, train_one_epoch, validation_losses


def _batch():
    image = torch.zeros(3, 480, 640)
    image[:, 100:200, 100:220] = 1.0
    target = {"boxes": torch.tensor([[100., 100., 220., 200.]]), "labels": torch.ones(1, dtype=torch.int64)}
    return [image, image.clone()], [target, {k: v.clone() for k, v in target.items()}]


def _approval(tmp_path):
    record = {"checkpoint": 3, "status": "APPROVED", "dataset_ready": True, "split_verified": True,
              "real_gt_overlays_verified": True, "data_license_resolved": True, "training_enabled": True,
              "normalization_fitted_on": "train", "approved_by": "student", "approved_at": "SYNTHETIC_TEST_ONLY"}
    path = tmp_path / "checkpoint3.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_train_one_epoch_returns_native_component_means(tmp_path):
    torch.manual_seed(0)
    model = build_detector("fasterrcnn_mobilenet_v3_large_fpn")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    result = train_one_epoch(model, [_batch()], optimizer, "cpu", _approval(tmp_path))
    components = result["mean_loss_components"]
    assert set(components) == {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    assert result["mean_loss"] == pytest.approx(sum(components.values()), rel=1e-6)
    assert result["examples"] == 2


def test_validation_losses_leave_batchnorm_parameters_rng_and_mode_unchanged():
    torch.manual_seed(0)
    model = build_detector("ssdlite320")
    batchnorms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert batchnorms  # SSDLite uses ordinary BatchNorm whose statistics must stay frozen
    stats_before = [(m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked)) for m in batchnorms]
    params_before = [p.detach().clone() for p in model.parameters()]
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    result = validation_losses(model, [_batch()], "cpu")
    assert torch.equal(torch.rand(3), expected_next)  # training RNG stream untouched
    assert not model.training
    assert all(torch.equal(a, b.running_mean) and torch.equal(v, b.running_var) and n == int(b.num_batches_tracked)
               for (a, v, n), b in zip(stats_before, batchnorms))
    assert all(torch.equal(a, b) for a, b in zip(params_before, model.parameters()))
    assert set(result["mean_loss_components"]) == {"bbox_regression", "classification"}
    assert result["examples"] == 2 and result["mean_loss"] > 0
    assert all(p.grad is None for p in model.parameters())


def test_validation_losses_with_empty_loader_are_undefined():
    model = build_detector("fasterrcnn_mobilenet_v3_large_fpn")
    assert validation_losses(model, [], "cpu") == {"mean_loss": None, "examples": 0, "mean_loss_components": {}}


def test_configure_determinism_sets_and_resets_flags():
    try:
        record = configure_determinism(True)
        assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic
        assert record["warn_only"] is True and record["cublas_workspace_config"]
        configure_determinism(False)
        assert not torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.deterministic
        with pytest.raises(ValueError):
            configure_determinism("yes")
    finally:
        configure_determinism(False)
