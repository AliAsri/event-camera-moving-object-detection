"""Profile cached ImageNet-backbone detectors without optimizing any parameter.

Only --download-backbone permits a weight download. No detector weights or
DSEC-MOD files are requested. Both forwards use SYNTHETIC_TEST_ONLY tensors.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import inspect
from io import BytesIO
import json
from pathlib import Path
import platform
import re
import sys
from urllib.parse import urlparse


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_models(root, *, download_backbone=False):
    """Use the project-local torch hub cache and discard each checked model."""
    root = Path(root).resolve()
    if not (root / "AGENTS.md").is_file():
        raise ValueError("root must be the pfe_prompts project directory")
    sys.path.insert(0, str(root / "src"))
    import numpy as np
    import torch
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_fpn, ssdlite320_mobilenet_v3_large,
    )
    from pfe_events.detection_checks import synthetic_fixture
    from pfe_events.detection_data import make_target
    from pfe_events.detection_models import build_detector, detector_info

    config_path = root / "configs/phase4_detection.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cache = root / ".venv/torch_cache/hub"
    torch.hub.set_dir(str(cache))
    weights = MobileNet_V3_Large_Weights.DEFAULT
    expected_url = "https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth"
    if weights.url != expected_url:
        raise RuntimeError("The installed DEFAULT ImageNet weight URL changed; review before downloading")
    weight_path = cache / "checkpoints" / Path(urlparse(weights.url).path).name
    existed = weight_path.is_file()
    if not existed and not download_backbone:
        raise FileNotFoundError(
            f"Backbone cache missing: {weight_path}. Explicit --download-backbone is required to fetch it."
        )
    if download_backbone:
        # Native torch hub performs an atomic download and checks its hash prefix.
        state = torch.hub.load_state_dict_from_url(
            weights.url, model_dir=str(weight_path.parent), map_location="cpu",
            progress=False, check_hash=True, weights_only=True,
        )
        del state
    weight_sha = sha256(weight_path)
    expected_prefix = re.search(r"-([0-9a-f]{8,64})\.pth$", weight_path.name).group(1)
    if not weight_sha.startswith(expected_prefix):
        raise RuntimeError("Cached backbone SHA256 does not match the official filename hash prefix")
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    _, frame, boxes = synthetic_fixture(config["synthetic_smoke"]["c_max"])
    image = torch.from_numpy(frame.copy())
    profiles = []
    constructors = {
        "ssdlite320": ssdlite320_mobilenet_v3_large,
        "fasterrcnn_mobilenet_v3_large_fpn": fasterrcnn_mobilenet_v3_large_fpn,
    }
    for name in ("ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"):
        torch.manual_seed(seed)
        planned = config["models"][name]
        layers = planned["planned_trainable_backbone_layers"]
        model = build_detector(
            name, pretrained_backbone=True, trainable_backbone_layers=layers,
            score_thresh=planned["ap_score_threshold"],
        ).cpu()
        info = detector_info(model)
        model.eval()
        with torch.inference_mode():
            transformed, transformed_targets = model.transform([image], [make_target(boxes)])
            outputs = model([image])
        prediction = outputs[0]
        predicted_boxes = prediction["boxes"]
        if (predicted_boxes.ndim != 2 or predicted_boxes.shape[1] != 4
                or not bool(torch.isfinite(predicted_boxes).all())
                or bool((predicted_boxes < 0).any())
                or bool((predicted_boxes[:, 0::2] > 640).any())
                or bool((predicted_boxes[:, 1::2] > 480).any())
                or not bool(torch.isfinite(prediction["scores"]).all())):
            raise RuntimeError(f"{name}: invalid synthetic native-coordinate predictions")
        # Save only into RAM, to measure an untrained state_dict serialization.
        with BytesIO() as memory_checkpoint:
            torch.save(model.state_dict(), memory_checkpoint)
            serialized_bytes = memory_checkpoint.tell()
        first_parameter = next(model.parameters())
        parameter_before = first_parameter.detach().clone()
        model.train()
        with torch.no_grad():
            losses = model([image, torch.zeros_like(image)], [make_target(boxes), make_target([])])
        if not losses or not all(bool(torch.isfinite(value)) for value in losses.values()):
            raise RuntimeError(f"{name}: nonfinite synthetic train-forward loss")
        if not torch.equal(first_parameter.detach(), parameter_before):
            raise RuntimeError("A model parameter changed during the no-grad forward")
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("Unexpected gradient during a no-grad preparation check")
        profiles.append({
            **info, "source_status": "SYNTHETIC_TEST_ONLY", "model": name,
            "constructor_signature": str(inspect.signature(constructors[name])),
            "trainable_backbone_layers": int(layers), "input_shape": [3, 480, 640],
            "transform_tensor_shape": list(transformed.tensors.shape),
            "transform_image_sizes": [list(size) for size in transformed.image_sizes],
            "transformed_artificial_boxes": transformed_targets[0]["boxes"].tolist(),
            "eval_prediction_count": len(predicted_boxes), "eval_boxes_native_coordinates": True,
            "eval_batch_size": 1, "train_forward_batch_size": 2,
            "train_forward_targets": ["artificial_boxes", "empty_(0,4)"],
            "losses": {key: float(value) for key, value in losses.items()},
            "synthetic_losses": {key: float(value) for key, value in losses.items()},
            "empty_target_included": True,
            "serialized_state_dict_bytes": int(serialized_bytes),
            "serialization_scope": "untrained instantiated state_dict in BytesIO; no checkpoint file saved",
            "optimizer_updates": 0, "backward_calls": 0, "model_discarded_after_check": True,
            "gpu_training_peak_memory": "NOT_MEASURED", "gpu_epoch_duration": "NOT_MEASURED",
        })
        del model, outputs, losses, transformed, transformed_targets
        del prediction, predicted_boxes, first_parameter, parameter_before
        gc.collect()
    report = {
        "source_status": "SYNTHETIC_TEST_ONLY_WITH_OFFICIAL_IMAGENET_BACKBONE", "checked_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "device": "cpu", "opencv_or_model_latency_benchmark": False,
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy")},
        "config_ref": "configs/phase4_detection.json", "config_sha256": sha256(config_path),
        "backbone": {
            "weights_enum": str(weights), "requested_enum": "MobileNet_V3_Large_Weights.DEFAULT",
            "url": weights.url, "cache_path": str(weight_path), "bytes": weight_path.stat().st_size,
            "cache_file": weight_path.relative_to(root).as_posix(),
            "downloaded_by_this_run": bool(download_backbone and not existed),
            "sha256": weight_sha, "filename_hash_prefix": expected_prefix,
            "check_hash_requested_on_explicit_download": bool(download_backbone),
            "filename_hash_prefix_verified_locally": True,
            "cache_existed_before_run": existed,
            "download_option_explicitly_enabled": bool(download_backbone),
            "download_required_this_run": bool(download_backbone and not existed),
        },
        "models": profiles, "optimizer_updates": 0, "backward_calls": 0,
        "detector_weights_downloaded": False, "dataset_payload_downloaded": False,
        "dataset_payloads_downloaded": False,
        "real_dsec_mod_data_used": False, "trained_checkpoint_saved": False,
        "checkpoint_3_updated": False,
        "notes": [
            "ImageNet backbone weights are real; all forward inputs and targets are artificial.",
            "Train-mode forward can update BatchNorm buffers; both disposable models are discarded.",
            "Parameter counts now describe the instantiated ImageNet-backbone configurations.",
            "No experiment training, GPU memory estimate or epoch-duration estimate is performed.",
        ],
    }
    output = root / "results/reports/phase4_pretrained_model_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--download-backbone", action="store_true",
                        help="Explicitly allow the official MobileNet ImageNet weight download into the project cache")
    arguments = parser.parse_args()
    result = profile_models(arguments.root, download_backbone=arguments.download_backbone)
    print(json.dumps({"source_status": result["source_status"], "optimizer_updates": 0,
                      "backward_calls": 0, "models": [
                          {"name": item["model"], "parameters": item["num_parameters"],
                           "serialized_state_dict_bytes": item["serialized_state_dict_bytes"]}
                          for item in result["models"]]}, indent=2))
