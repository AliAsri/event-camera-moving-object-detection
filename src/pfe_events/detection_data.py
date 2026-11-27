"""Internal prepared event frames/xyxy targets, deliberately without MOD I/O."""

from numbers import Integral

import torch
from torch.utils.data import DataLoader, Dataset


def make_target(boxes, image_size=(480, 640)) -> dict[str, torch.Tensor]:
    """Create one moving_object target in continuous original-image xyxy pixels.

    image_size is (height, width). Box edges are clipped to [0,width] and
    [0,height], including the outer boundary. Nonfinite or degenerate boxes
    cause an error, including degeneracy created by clipping. No annotation
    columns, clocks, track IDs or dataset-specific file format are inferred.
    """
    if (not isinstance(image_size, (tuple, list)) or len(image_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, Integral)
                   or value <= 0 for value in image_size)):
        raise ValueError("image_size must be two positive integers (height, width)")
    height, width = (int(value) for value in image_size)
    try:
        source = torch.as_tensor(boxes)
        if source.is_complex() or source.dtype == torch.bool:
            raise ValueError("box coordinates must be real numbers, not complex or boolean")
        values = source.to(dtype=torch.float32).detach().clone()
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("boxes must be numeric xyxy coordinates of shape (N,4)") from error
    if values.shape == (0,):
        values = values.reshape(0, 4)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("boxes must have shape (N,4)")
    if not torch.isfinite(values).all():
        raise ValueError("boxes must contain finite coordinates")
    values[:, 0::2].clamp_(0, width)
    values[:, 1::2].clamp_(0, height)
    if torch.any(values[:, 2:] <= values[:, :2]):
        raise ValueError("boxes must have positive width and height after clipping")
    return {"boxes": values,
            "labels": torch.ones(values.shape[0], dtype=torch.int64, device=values.device)}


def collate_fn(batch):
    """Keep images and variable-length targets as two lists for torchvision."""
    return [item[0] for item in batch], [item[1] for item in batch]


def make_training_loader(dataset, *, batch_size=2, seed=42):
    """Seed a train-only loader and drop incomplete batches for native SSDLite.

    SSDLite's BatchNorm at a 1x1 feature map cannot train with a singleton
    batch. Apply the same full-batch policy to both detectors. Validation/test
    loaders must keep every sample instead. This function never trains a model.
    """
    if (isinstance(batch_size, bool) or not isinstance(batch_size, Integral)
            or batch_size < 2):
        raise ValueError("training batch_size must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if len(dataset) < batch_size:
        raise ValueError("training dataset must contain at least one full batch")
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=True,
                      generator=generator, drop_last=True, num_workers=0,
                      collate_fn=collate_fn)


class PreparedFrameDataset(Dataset):
    """Wrap explicit in-memory (image, boxes) pairs; this is not a MOD reader.

    Images must already be float32 (3,480,640) in [0,1], using the fixed
    event-frame normalization established outside this class. The class does
    not resize, normalize, rectify, split sequences or load any file.
    """

    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("prepared items must be explicit (image, boxes) pairs")
        image, boxes = item
        try:
            image = torch.as_tensor(image)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError("prepared image must be a float32 tensor") from error
        if (image.dtype != torch.float32 or image.shape != (3, 480, 640)
                or not torch.isfinite(image).all() or torch.any(image < 0) or torch.any(image > 1)):
            raise ValueError("prepared image must be float32 (3,480,640), finite and in [0,1]")
        return image.detach().clone(), make_target(boxes)
