"""SYNTHETIC_TEST_ONLY: internal boxes and prepared tensors, no MOD parser."""

import numpy as np
import pytest
import torch

from pfe_events.detection_data import (
    PreparedFrameDataset, collate_fn, make_target, make_training_loader,
)


def test_target_clips_continuous_xyxy_to_width_and_height():
    result = make_target([[-10, -20, 700, 500], [0.5, 1.5, 12.5, 18.5]])
    torch.testing.assert_close(result["boxes"], torch.tensor([[0, 0, 640, 480],
                                                            [0.5, 1.5, 12.5, 18.5]]))
    assert result["boxes"].dtype == torch.float32
    assert result["labels"].dtype == torch.int64
    torch.testing.assert_close(result["labels"], torch.ones(2, dtype=torch.int64))


@pytest.mark.parametrize("boxes", [[], np.empty((0, 4)), torch.empty((0, 4))])
def test_empty_targets_are_explicitly_shaped(boxes):
    result = make_target(boxes)
    assert result["boxes"].shape == (0, 4)
    assert result["labels"].shape == (0,)
    assert result["boxes"].dtype == torch.float32
    assert result["labels"].dtype == torch.int64


@pytest.mark.parametrize("boxes", [
    [[0, 0, np.nan, 10]], [[0, 0, 10, np.inf]], [[2, 0, 1, 4]],
    [[0, 2, 4, 2]], [[700, 0, 800, 10]], [[0, -20, 10, -10]],
    [0, 0, 10, 10], [[0, 0, 10]], np.empty((0, 5)),
    [[0j, 0j, 10 + 1j, 10j]], [[False, False, True, True]],
])
def test_invalid_or_degenerate_targets_are_rejected(boxes):
    with pytest.raises(ValueError):
        make_target(boxes)


def test_target_does_not_change_or_retain_gradients_of_input_boxes():
    boxes = torch.tensor([[-1.0, -1.0, 640.0, 480.0]], requires_grad=True)
    original = boxes.detach().clone()
    target = make_target(boxes)
    torch.testing.assert_close(boxes.detach(), original)
    assert not target["boxes"].requires_grad
    target["boxes"][0, 0] = 12
    torch.testing.assert_close(boxes.detach(), original)


def test_image_size_is_height_then_width():
    target = make_target([[-1, -1, 500, 500]], image_size=(100, 200))
    torch.testing.assert_close(target["boxes"], torch.tensor([[0.0, 0.0, 200.0, 100.0]]))


@pytest.mark.parametrize("size", [(0, 640), (480.0, 640), (480,), (True, 640)])
def test_invalid_image_size_is_rejected(size):
    with pytest.raises(ValueError):
        make_target([], image_size=size)


def test_prepared_dataset_and_collate_preserve_variable_box_counts():
    image = torch.zeros((3, 480, 640), dtype=torch.float32)
    dataset = PreparedFrameDataset([(image, []), (image, [[64, 48, 576, 432]])])
    assert len(dataset) == 2
    images, targets = collate_fn([dataset[0], dataset[1]])
    assert isinstance(images, list) and isinstance(targets, list)
    assert len(images) == len(targets) == 2
    assert images[0].shape == (3, 480, 640)
    assert targets[0]["boxes"].shape == (0, 4)
    assert targets[1]["boxes"].shape == (1, 4)
    torch.testing.assert_close(targets[1]["boxes"], torch.tensor([[64.0, 48.0, 576.0, 432.0]]))
    images[0][0, 0, 0] = 1
    assert image[0, 0, 0] == 0


@pytest.mark.parametrize("defect", ["uint8", "float64", "shape", "nan", "range"])
def test_prepared_images_must_already_be_valid_event_frames(defect):
    image = torch.zeros((3, 480, 640), dtype=torch.float32)
    if defect == "uint8":
        image = image.to(torch.uint8)
    elif defect == "float64":
        image = image.to(torch.float64)
    elif defect == "shape":
        image = image[:, :320, :320]
    elif defect == "nan":
        image[0, 0, 0] = float("nan")
    elif defect == "range":
        image[0, 0, 0] = 1.1
    dataset = PreparedFrameDataset([(image, [])])
    with pytest.raises(ValueError):
        dataset[0]


def test_collate_empty_batch():
    assert collate_fn([]) == ([], [])


def test_prepared_numpy_float32_frame_needs_no_conversion_policy():
    image = np.zeros((3, 480, 640), dtype=np.float32)
    tensor, target = PreparedFrameDataset([(image, [])])[0]
    assert isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32
    assert tensor.shape == (3, 480, 640) and target["boxes"].shape == (0, 4)


def test_training_loader_drops_singleton_remainder_without_training():
    dataset = [(index, {"boxes": []}) for index in range(5)]
    loader = make_training_loader(dataset, batch_size=2)
    batches = list(loader)
    assert loader.drop_last and len(batches) == 2
    assert all(len(images) == len(targets) == 2 for images, targets in batches)
    assert len({index for images, _ in batches for index in images}) == 4


def test_training_loader_shuffle_repeats_with_the_same_dedicated_seed():
    dataset = [(index, {}) for index in range(12)]
    def order(seed):
        return [index for images, _ in make_training_loader(dataset, seed=seed)
                for index in images]
    torch.manual_seed(999)
    first = order(42)
    torch.manual_seed(123)
    assert first == order(42)
    assert first != order(43)


def test_training_loader_rejects_singletons_and_empty_epoch():
    dataset = [(index, {}) for index in range(5)]
    for batch_size in (0, 1, True, 2.0):
        with pytest.raises(ValueError):
            make_training_loader(dataset, batch_size=batch_size)
    for seed in (-1, True, 1.5):
        with pytest.raises(ValueError):
            make_training_loader(dataset, seed=seed)
    with pytest.raises(ValueError):
        make_training_loader(dataset[:1], batch_size=2)
