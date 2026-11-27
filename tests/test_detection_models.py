"""SYNTHETIC_TEST_ONLY: native offline detectors, no optimization or MOD data."""

import gc
import json
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torchvision")

from pfe_events.detection_data import make_target
from pfe_events.detection_models import build_detector, detector_info


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def forbid_weight_download(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline detector smoke must not download any weight")
    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)


@pytest.fixture(scope="module", params=["ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"])
def detector(request):
    torch.manual_seed(42)
    with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Offline constructor attempted a download")):
        model = build_detector(request.param)
    yield request.param, model
    del model
    gc.collect()


def test_actual_detector_settings_and_parameter_counts(detector):
    name, model = detector
    info = detector_info(model)
    assert info["num_classes"] == 2
    assert info["num_parameters"] == sum(value.numel() for value in model.parameters())
    assert info["num_trainable_parameters"] == sum(value.numel() for value in model.parameters()
                                                   if value.requires_grad)
    assert info["pretrained_backbone"] is False
    assert info["weights"] is None and info["weights_backbone"] is None
    assert info["postprocess"]["score_thresh"] == 0.001
    assert 0 < info["postprocess"]["nms_thresh"] < 1
    assert info["postprocess"]["detections_per_img"] > 0
    assert info["parameter_count_scope"] == "OFFLINE_RANDOM_INITIALIZATION_CONFIGURATION"
    assert info["pretrained_configuration_parameter_count"] == "NOT_MEASURED"
    assert len(info["transform"]["image_mean"]) == len(info["transform"]["image_std"]) == 3
    json.dumps(info, allow_nan=False)
    if name == "ssdlite320":
        assert info["native_ssdlite_reduced_tail"] is True
        assert info["transform"]["fixed_size"] == [320, 320]
    else:
        assert info["transform"]["min_size"] == [480]
        assert info["transform"]["max_size"] == 640


def test_transform_box_roundtrip_uses_original_640_by_480_coordinates(detector):
    name, model = detector
    model.eval()
    image = torch.zeros((3, 480, 640), dtype=torch.float32)
    original = torch.tensor([[64.0, 48.0, 576.0, 432.0]])
    target = make_target(original)
    images, targets = model.transform([image], [target])
    torch.testing.assert_close(target["boxes"], original)
    if name == "ssdlite320":
        assert images.tensors.shape == (1, 3, 320, 320)
        assert images.image_sizes == [(320, 320)]
        torch.testing.assert_close(targets[0]["boxes"], torch.tensor([[32., 32., 288., 288.]]))
    else:
        assert images.image_sizes == [(480, 640)]
        assert images.tensors.shape == (1, 3, 480, 640)
        assert model.transform.size_divisible == 32  # 480 already equals 15*32.
        torch.testing.assert_close(targets[0]["boxes"], original)
    prediction = [{"boxes": targets[0]["boxes"].clone(),
                   "scores": torch.ones(1), "labels": torch.ones(1, dtype=torch.int64)}]
    restored = model.transform.postprocess(prediction, images.image_sizes, [(480, 640)])
    torch.testing.assert_close(restored[0]["boxes"], original)


def test_forward_train_with_one_empty_target_has_finite_losses_without_optimization(detector):
    _, model = detector
    torch.manual_seed(42)
    images = [torch.rand((3, 480, 640)), torch.rand((3, 480, 640))]
    targets = [make_target([]), make_target([[64, 48, 576, 432]])]
    first_parameter = next(model.parameters())
    before = first_parameter.detach().clone()
    model.train()
    # Batch2 avoids SSDLite BatchNorm's final 1x1 single-sample ambiguity.
    with torch.no_grad():
        losses = model(images, targets)
    assert losses and all(value.ndim == 0 and torch.isfinite(value) for value in losses.values())
    torch.testing.assert_close(first_parameter.detach(), before)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_eval_predictions_stay_in_original_coordinate_frame(detector):
    _, model = detector
    model.eval()
    torch.manual_seed(42)
    image = torch.rand((3, 480, 640))
    with torch.no_grad():
        result = model([image])
    assert len(result) == 1
    boxes, labels, scores = (result[0][key] for key in ("boxes", "labels", "scores"))
    assert boxes.shape == (len(scores), 4) and labels.shape == scores.shape
    assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
    assert labels.dtype == torch.int64 and torch.all(labels == 1)
    assert torch.all(boxes[:, 0::2] >= 0) and torch.all(boxes[:, 0::2] <= 640)
    assert torch.all(boxes[:, 1::2] >= 0) and torch.all(boxes[:, 1::2] <= 480)
    assert torch.all((scores >= 0) & (scores <= 1))


def test_pretrained_backbone_requires_existing_cache_without_download(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="cache"):
        build_detector("ssdlite320", pretrained_backbone=True)


@pytest.mark.parametrize("name,kwargs", [
    ("unknown", {}), ("ssdlite320", {"score_thresh": float("nan")}),
    ("ssdlite320", {"score_thresh": -0.1}),
    ("ssdlite320", {"trainable_backbone_layers": -1}),
    ("ssdlite320", {"trainable_backbone_layers": 3}),
    ("ssdlite320", {"pretrained_backbone": "yes"}),
])
def test_invalid_or_silently_ignored_configuration_is_rejected(name, kwargs):
    with pytest.raises(ValueError):
        build_detector(name, **kwargs)
