"""Native torchvision detectors with explicit offline weight handling."""

from numbers import Integral, Real
from pathlib import Path
from urllib.parse import urlparse
import math

import torch


def build_detector(name, *, pretrained_backbone=False, trainable_backbone_layers=None,
                   score_thresh=0.001, anchor_sizes=None, fixed_size=None):
    """Build a two-class native detector; default construction never downloads.

    Accepted names are ssdlite320 (or its full torchvision constructor name)
    and fasterrcnn_mobilenet_v3_large_fpn. Both detector weights are None.
    pretrained_backbone=True selects MobileNet_V3_Large_Weights.DEFAULT only
    when that ImageNet file is already cached; absence raises before the native
    constructor can fetch it. Cache provisioning belongs to an approved future
    training setup, not these offline smoke checks.

    Native torchvision ignores partial backbone freezing without pretrained
    weights. Reject that misleading configuration rather than reporting a
    freeze that did not happen; offline None/6 means all backbone stages.
    Native SSDLite uses reduced_tail with no backbone weights; native Faster
    R-CNN changes BatchNorm type with pretraining. Consequently offline counts
    must not be presented as measured counts for a future pretrained model.
    """
    aliases = {"ssdlite320": "ssdlite320_mobilenet_v3_large",
               "ssdlite320_mobilenet_v3_large": "ssdlite320_mobilenet_v3_large",
               "fasterrcnn_mobilenet_v3_large_fpn": "fasterrcnn_mobilenet_v3_large_fpn"}
    if not isinstance(name, str) or name not in aliases:
        raise ValueError(f"name must be one of {sorted(aliases)}")
    if not isinstance(pretrained_backbone, bool):
        raise ValueError("pretrained_backbone must be a boolean")
    if anchor_sizes is not None or fixed_size is not None:
        if aliases[name] != "fasterrcnn_mobilenet_v3_large_fpn":
            raise ValueError("Controlled anchors/fixed_size apply only to the native Faster R-CNN constructor")
    if anchor_sizes is not None:
        if (not isinstance(anchor_sizes, (list, tuple)) or len(anchor_sizes) != 3
                or any(not isinstance(level, (list, tuple)) or len(level) != 5 for level in anchor_sizes)
                or any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
                       for level in anchor_sizes for v in level)):
            raise ValueError("anchor_sizes must have three levels of five positive integer sizes")
        anchor_sizes = tuple(tuple(int(v) for v in level) for level in anchor_sizes)
    if fixed_size is not None:
        if (not isinstance(fixed_size, (list, tuple)) or len(fixed_size) != 2
                or any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 for v in fixed_size)):
            raise ValueError("fixed_size must contain two positive integers")
        fixed_size = tuple(int(v) for v in fixed_size)
    if (isinstance(score_thresh, bool) or not isinstance(score_thresh, Real)
            or not math.isfinite(score_thresh) or not 0 <= score_thresh <= 1):
        raise ValueError("score_thresh must be a finite number in [0,1]")
    if trainable_backbone_layers is not None:
        if (isinstance(trainable_backbone_layers, bool)
                or not isinstance(trainable_backbone_layers, Integral)
                or not 0 <= trainable_backbone_layers <= 6):
            raise ValueError("trainable_backbone_layers must be None or an integer in [0,6]")
        if not pretrained_backbone and trainable_backbone_layers != 6:
            raise ValueError("Native torchvision ignores partial freezing without pretrained weights; use None or 6 offline")
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_fpn, ssdlite320_mobilenet_v3_large,
    )

    weights_backbone = None
    if pretrained_backbone:
        weights_backbone = MobileNet_V3_Large_Weights.DEFAULT
        filename = Path(urlparse(weights_backbone.url).path).name
        cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not cached.is_file():
            raise FileNotFoundError(
                f"ImageNet backbone weights must already exist in the local cache: {cached}. "
                "No automatic download is allowed by this builder."
            )
    canonical_name = aliases[name]
    kwargs = {"weights": None, "weights_backbone": weights_backbone, "num_classes": 2,
              "trainable_backbone_layers": trainable_backbone_layers if pretrained_backbone else None,
              "progress": False}
    if canonical_name == "ssdlite320_mobilenet_v3_large":
        model = ssdlite320_mobilenet_v3_large(**kwargs, score_thresh=float(score_thresh))
    else:
        extra = {}
        if fixed_size is not None:
            extra["fixed_size"] = fixed_size
        model = fasterrcnn_mobilenet_v3_large_fpn(
            **kwargs, **extra, min_size=480, max_size=640, box_score_thresh=float(score_thresh)
        )
        if anchor_sizes is not None:
            from torchvision.models.detection.anchor_utils import AnchorGenerator
            generator = AnchorGenerator(anchor_sizes, ((.5, 1., 2.),) * 3)
            if generator.num_anchors_per_location() != model.rpn.anchor_generator.num_anchors_per_location():
                raise ValueError("Controlled anchors must preserve the native RPN head cardinality")
            model.rpn.anchor_generator = generator
    model._pfe_detector_name = canonical_name
    model._pfe_pretrained_backbone = pretrained_backbone
    model._pfe_trainable_backbone_layers = trainable_backbone_layers
    if anchor_sizes is not None or fixed_size is not None:
        model._pfe_controlled_variant = {
            "anchor_sizes": [list(level) for level in model.rpn.anchor_generator.sizes],
            "aspect_ratios": [list(level) for level in model.rpn.anchor_generator.aspect_ratios],
            "anchors_per_location": model.rpn.anchor_generator.num_anchors_per_location(),
            "fixed_size": list(fixed_size) if fixed_size is not None else None,
            "base_constructor": "fasterrcnn_mobilenet_v3_large_fpn",
        }
    return model


def detector_info(model) -> dict:
    """Return actual settings/counts for build_detector output, JSON-ready.

    The provenance tags are required: a generic externally constructed detector
    cannot reveal reliably whether pretrained weights were loaded previously.
    """
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.ssd import SSD

    if not hasattr(model, "_pfe_detector_name"):
        raise ValueError("detector_info requires a model from build_detector to report weight provenance")
    if isinstance(model, SSD):
        num_classes = int(model.head.classification_head.num_columns)
        score_threshold = model.score_thresh
        nms_threshold = model.nms_thresh
        detection_limit = model.detections_per_img
        topk = model.topk_candidates
        is_ssd = True
    elif isinstance(model, FasterRCNN):
        num_classes = int(model.roi_heads.box_predictor.cls_score.out_features)
        score_threshold = model.roi_heads.score_thresh
        nms_threshold = model.roi_heads.nms_thresh
        detection_limit = model.roi_heads.detections_per_img
        topk = None
        is_ssd = False
    else:
        raise ValueError("detector_info supports native SSD and FasterRCNN models")
    pretrained = bool(getattr(model, "_pfe_pretrained_backbone", False))
    transform = model.transform
    info = {
        "name": getattr(model, "_pfe_detector_name", type(model).__name__),
        "model_class": type(model).__name__, "num_classes": num_classes,
        "class_mapping": {"0": "background", "1": "moving_object"},
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "num_trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters()
                                             if parameter.requires_grad)),
        "num_backbone_parameters": int(sum(parameter.numel() for parameter in model.backbone.parameters())),
        "num_trainable_backbone_parameters": int(sum(parameter.numel() for parameter in model.backbone.parameters()
                                                      if parameter.requires_grad)),
        "weights": None, "weights_backbone": "MobileNet_V3_Large_Weights.DEFAULT" if pretrained else None,
        "pretrained_backbone": pretrained,
        "trainable_backbone_layers_requested": getattr(model, "_pfe_trainable_backbone_layers", None),
        "parameter_count_scope": ("INSTANTIATED_CACHED_IMAGENET_BACKBONE_CONFIGURATION" if pretrained
                                  else "OFFLINE_RANDOM_INITIALIZATION_CONFIGURATION"),
        "pretrained_configuration_parameter_count": (int(sum(parameter.numel() for parameter in model.parameters()))
                                                       if pretrained else "NOT_MEASURED"),
        "native_ssdlite_reduced_tail": (not pretrained) if is_ssd else None,
        "backbone_normalization_types": sorted({type(layer).__name__ for layer in model.backbone.modules()
                                                 if "BatchNorm" in type(layer).__name__}),
        "transform": {"image_mean": list(transform.image_mean), "image_std": list(transform.image_std),
                      "min_size": list(transform.min_size), "max_size": int(transform.max_size),
                      "fixed_size": list(transform.fixed_size) if transform.fixed_size is not None else None,
                      "size_divisible": int(transform.size_divisible)},
        "postprocess": {"score_thresh": float(score_threshold), "nms_thresh": float(nms_threshold),
                        "detections_per_img": int(detection_limit),
                        "topk_candidates": int(topk) if topk is not None else None},
    }
    if hasattr(model, "_pfe_controlled_variant"):
        info["controlled_variant"] = model._pfe_controlled_variant
    return info
