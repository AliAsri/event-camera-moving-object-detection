"""Measure one synthetic autograd forward, never backward or optimization.

CPU default: estimates only explicit FP32/SGD storage components and an
instrumented CPU-forward contribution. CUDA mode requires an available CUDA
build and measures the peak of one forward, not full-training peak memory.
Only an existing project-local ImageNet cache is read; no download is allowed.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _storage_key(tensor):
    storage = tensor.untyped_storage()
    return (str(tensor.device), storage.data_ptr()), storage.nbytes()


def _parameter_sha256(model):
    """Check every parameter; running BatchNorm buffers may change separately."""
    import torch
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(str(parameter.dtype).encode("ascii"))
        digest.update(str(tuple(parameter.shape)).encode("ascii"))
        raw = parameter.detach().cpu().contiguous().view(torch.uint8).numpy()
        digest.update(raw.tobytes())
    return digest.hexdigest()


def _probe_model(name, model, image, boxes, device, serialized_bytes, training_frames):
    import torch
    from pfe_events.detection_data import make_target
    from pfe_events.detection_models import detector_info

    model = model.to(device)
    images = [image.to(device), torch.zeros_like(image, device=device)]
    targets = [{key: value.to(device) for key, value in target.items()}
               for target in (make_target(boxes), make_target([]))]
    parameters = list(model.parameters())
    buffers = list(model.buffers())
    parameter_bytes = sum(tensor.numel() * tensor.element_size() for tensor in parameters)
    buffer_bytes = sum(tensor.numel() * tensor.element_size() for tensor in buffers)
    trainable_bytes = sum(tensor.numel() * tensor.element_size()
                          for tensor in parameters if tensor.requires_grad)
    excluded = {_storage_key(tensor)[0] for tensor in parameters + buffers}
    saved_storages = {}
    hook_calls = 0

    def pack(tensor):
        nonlocal hook_calls
        hook_calls += 1
        key, nbytes = _storage_key(tensor)
        if nbytes and key not in excluded and key not in saved_storages:
            saved_storages[key] = {"bytes": int(nbytes), "dtype": str(tensor.dtype)}
        # Keep original storage/shape/value, without retaining its grad_fn.
        return tensor.detach()

    def unpack(packed):
        return packed

    parameters_before = _parameter_sha256(model)
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_baseline = torch.cuda.memory_allocated(device)
    else:
        cuda_baseline = None
    start = time.perf_counter()
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        losses = model(images, targets)
        loss = sum(losses.values())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - start
    cuda_peak_allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    cuda_peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    if not losses or not loss.requires_grad or not all(bool(torch.isfinite(value)) for value in losses.values()):
        raise RuntimeError(f"{name}: expected finite autograd-enabled synthetic losses")
    gradients_absent = all(parameter.grad is None for parameter in parameters)
    parameters_after = _parameter_sha256(model)
    if not gradients_absent or parameters_before != parameters_after:
        raise RuntimeError("A parameter or its gradient changed without an authorized optimization")
    saved_bytes = sum(value["bytes"] for value in saved_storages.values())
    by_dtype = Counter()
    for value in saved_storages.values():
        by_dtype[value["dtype"]] += value["bytes"]
    batches = training_frames // 2
    partial_memory = parameter_bytes + buffer_bytes + saved_bytes + 2 * trainable_bytes
    result = {
        "model": name, "source_status": "SYNTHETIC_TEST_ONLY", "detector": detector_info(model),
        "device": str(device), "batch_size": 2, "input_shape_per_image": [3, 480, 640],
        "target_box_counts": [len(boxes), 0], "autograd_enabled": True,
        "autograd_hook_calls": hook_calls, "saved_nonmodel_unique_storage_count": len(saved_storages),
        "saved_nonmodel_unique_storage_bytes": saved_bytes, "saved_storage_bytes_by_dtype": dict(by_dtype),
        "parameter_bytes": parameter_bytes, "buffer_bytes": buffer_bytes,
        "trainable_parameter_bytes": trainable_bytes,
        "theoretical_gradient_bytes": trainable_bytes, "theoretical_sgd_momentum_bytes": trainable_bytes,
        "partial_fp32_sgd_memory_estimate_bytes": partial_memory,
        "partial_memory_formula": "parameter_bytes + buffer_bytes + saved_nonmodel_unique_storage_bytes + 2 * trainable_parameter_bytes",
        "partial_memory_scope": "Explicit storage-component proxy; neither a measured GPU training peak nor a guaranteed GPU lower/upper bound.",
        "forward_seconds_one_instrumented_call": forward_seconds,
        "forward_timing_scope": "One first train-mode forward with autograd and Python storage hooks; no warm-up, backward, optimizer, data I/O, validation or checkpoint serialization in the timed interval.",
        "train_examples_per_epoch": training_frames, "full_batches_per_epoch": batches,
        "train_examples_dropped_with_batch2": training_frames % 2,
        "cpu_forward_contribution_per_epoch_seconds": batches * forward_seconds if device.type == "cpu" else None,
        "epoch_projection_scope": "floor(9558/2) * this single CPU instrumented forward duration; forward contribution only, not epoch training duration and not a GPU duration prediction.",
        "gpu_epoch_training_duration": "NOT_MEASURED", "gpu_full_training_peak_memory": "NOT_MEASURED",
        "measured_cuda_forward_baseline_allocated_bytes": cuda_baseline,
        "measured_cuda_forward_peak_allocated_bytes": cuda_peak_allocated,
        "measured_cuda_forward_peak_reserved_bytes": cuda_peak_reserved,
        "cuda_peak_scope": "One autograd forward only; no gradient tensors or SGD momentum state have been allocated.",
        "parameter_sha256_before": parameters_before, "parameter_sha256_after": parameters_after,
        "all_parameters_unchanged": parameters_before == parameters_after,
        "all_parameter_gradients_none": gradients_absent,
        "losses": {key: float(value.detach()) for key, value in losses.items()},
        "optimizer_updates": 0, "backward_calls": 0,
        "serialized_state_dict_bytes_measured_previously": serialized_bytes,
        "estimated_model_plus_sgd_momentum_checkpoint_bytes": serialized_bytes + trainable_bytes,
        "checkpoint_estimate_scope": "Previous measured model-state serialization plus theoretical FP32 momentum tensors; optimizer/config/RNG serialization overhead excluded. No checkpoint saved.",
    }
    del loss, losses, targets, images, parameters, buffers, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def probe_resources(root, *, device_name="cpu", output=None):
    root = Path(root).resolve()
    if not (root / "AGENTS.md").is_file():
        raise ValueError("root must be the pfe_prompts project directory")
    sys.path.insert(0, str(root / "src"))
    import numpy as np
    import torch
    from torchvision.models import MobileNet_V3_Large_Weights
    from pfe_events.detection_checks import synthetic_fixture
    from pfe_events.detection_models import build_detector

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment; GPU probing is not possible")
    device = torch.device(device_name)
    destination = Path(output) if output else root / "results/reports/phase4_resource_plan.json"
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    if not destination.is_relative_to(root) or destination.exists():
        raise ValueError("output must be a new file inside the project; existing reports are not overwritten")
    config_path = root / "configs/phase4_detection.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inventory = json.loads((root / "results/reports/dsec_mod_local_inventory.json").read_text(encoding="utf-8"))
    pretrained_path = root / "results/reports/phase4_pretrained_model_checks.json"
    pretrained = json.loads(pretrained_path.read_text(encoding="utf-8"))
    torch.hub.set_dir(str(root / ".venv/torch_cache/hub"))
    weight_path = root / pretrained["backbone"]["cache_file"]
    if not weight_path.is_file() or _file_sha256(weight_path) != pretrained["backbone"]["sha256"]:
        raise RuntimeError("The verified project-local ImageNet cache must already exist; this probe never downloads")
    if MobileNet_V3_Large_Weights.DEFAULT.url != pretrained["backbone"]["url"]:
        raise RuntimeError("Installed DEFAULT weights differ from the previously profiled configuration")
    training_sequences = set(inventory["split"]["train_sequences"])
    training_frames = sum(item["annotations"] for item in inventory["sequences"] if item["sequence"] in training_sequences)
    if training_frames != 9558:
        raise RuntimeError("Training inventory changed; review the 9558-frame resource projection before running")
    torch.set_num_threads(1)
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    _, frame, boxes = synthetic_fixture(config["synthetic_smoke"]["c_max"])
    image = torch.from_numpy(frame.copy())
    previous_models = {item.get("name", item.get("model")): item for item in pretrained["models"]}
    models = []
    for name in ("ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn"):
        torch.manual_seed(seed)
        plan = config["models"][name]
        model = build_detector(name, pretrained_backbone=True,
                               trainable_backbone_layers=plan["planned_trainable_backbone_layers"],
                               score_thresh=plan["ap_score_threshold"])
        old = previous_models[model._pfe_detector_name]
        result = _probe_model(name, model, image, boxes, device,
                              int(old["serialized_state_dict_bytes"]), training_frames)
        models.append(result)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(json.dumps({"model": name, "forward_seconds": result["forward_seconds_one_instrumented_call"],
                          "saved_storage_bytes": result["saved_nonmodel_unique_storage_bytes"],
                          "partial_memory_bytes": result["partial_fp32_sgd_memory_estimate_bytes"]}), flush=True)
    epochs = int(config["planned_training"]["epochs"])
    trials = len(config["planned_training"]["learning_rate_trials_each"])
    checkpoint_policy = {"trials_per_model": trials, "retained_checkpoints_per_trial_assumption": 2,
                         "retained_kinds_assumption": ["best", "last"]}
    checkpoint_budget = sum(item["estimated_model_plus_sgd_momentum_checkpoint_bytes"] * trials * 2 for item in models)
    dataset_bytes = int(inventory["total_bytes"])
    train_val_h5_bytes = sum(item["event_hdf5"]["bytes"] + item["rectification_hdf5"]["bytes"]
                            for item in inventory["sequences"] if item["directory_split"] == "official_train_directory")
    all_precomputed = int(inventory["total_annotations"]) * 3 * 480 * 640 * 4
    report = {
        "source_status": "SYNTHETIC_TEST_ONLY_RESOURCE_PROBE", "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device), "seed": seed, "cpu_threads": torch.get_num_threads(),
        "python": platform.python_version(), "platform": platform.platform(), "cpu_processor": platform.processor(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy")},
        "cuda_available": torch.cuda.is_available(), "torch_compiled_cuda": torch.version.cuda,
        "observed_windows_video_controller": {
            "name": "AMD Radeon(TM) Graphics", "processor": "AMD Radeon Graphics Processor (0x1681)",
            "driver_version": "32.0.21045.16010", "driver_date": "2026-10-16",
            "adapter_ram_wmi_bytes": 4293918720,
            "source": "Earlier read-only Win32_VideoController/Win32_PnPSignedDriver CIM query on this machine, 2026-11-06",
            "limitation": "32-bit WMI AdapterRAM is not verified dedicated VRAM; torch CPU/CUDA status does not imply absence of a physical GPU.",
        },
        "hardware_scope": "Windows controller metadata refers to the local machine; a future Colab CUDA run has different hardware and must record its own GPU name/VRAM.",
        "measured_cuda_device": ({"name": torch.cuda.get_device_name(device),
                                  "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory}
                                 if device.type == "cuda" else None),
        "models": models, "optimizer_updates": 0, "backward_calls": 0,
        "network_requests_by_this_probe": False, "dataset_files_read_by_this_probe": False,
        "trained_checkpoint_saved": False, "checkpoint_3_updated": False,
        "config_ref": "configs/phase4_detection.json", "config_sha256": _file_sha256(config_path),
        "pretrained_profile_ref": "results/reports/phase4_pretrained_model_checks.json",
        "pretrained_profile_sha256": _file_sha256(pretrained_path),
        "training_plan_not_executed": {"epochs_per_trial": epochs, "learning_rate_trials_per_model": trials,
                                        "learning_rates_each": config["planned_training"]["learning_rate_trials_each"],
                                        "models": 2, "batch_size": 2, "drop_last": True,
                                        "train_frames": training_frames, "full_batches_per_epoch": training_frames // 2,
                                        "optimizer_assumption": "FP32 SGD with momentum, non-foreach component budget"},
        "storage_plan": {
            "dataset_total_bytes_in_local_inventory": dataset_bytes,
            "train_and_validation_event_h5_plus_rectify_bytes": train_val_h5_bytes,
            "shared_backbone_cache_bytes": int(pretrained["backbone"]["bytes"]),
            "hypothetical_all_frames_precomputed_float32_3channel_bytes": all_precomputed,
            "feature_policy": "Compute event windows/representations lazily; do not precompute the approximately49GB all-frame float32 tensor cache.",
            "checkpoint_retention_assumption": checkpoint_policy,
            "estimated_retained_checkpoint_payload_budget_bytes": checkpoint_budget,
            "output_reserve_assumption_bytes": 1024 ** 3,
            "drive_planning_budget_bytes": dataset_bytes + int(pretrained["backbone"]["bytes"]) + checkpoint_budget + 1024 ** 3,
            "drive_plan": "Persist official data, shared ImageNet cache, configs/logs/CSV and selected model+SGD states; verify actual Drive quota before copying.",
            "colab_plan": "Copy required train/validation HDF5 and rectify maps to /content plus annotations/metadata; read HDF5 locally and compute features lazily. RGB/test data need not occupy the training session. Verify actual local free space; checkpoint/output serialization overhead is extra.",
            "colab_training_inputs_lower_known_payload_bytes": train_val_h5_bytes,
            "storage_budget_status": "Planning assumptions; no Drive/Colab quota or free disk was measured by this probe.",
        },
        "limitations": [
            "Saved non-model storages include retained activations, inputs and auxiliary tensors; aliases are counted once and model parameter/buffer storage is excluded.",
            "Transient forward/backward workspaces, full gradient construction, allocator/driver overhead, optimizer temporaries, cuDNN algorithm choices, data workers and validation are outside the partial memory estimate.",
            "CPU-derived saved-storage counts do not establish a minimum or maximum CUDA training peak.",
            "The CPU epoch number is a forward-only extrapolation from one instrumented synthetic batch; it is neither full epoch duration nor a CPU-to-GPU speed prediction.",
            "No backward, autograd.grad, optimizer construction/step, real dataset read or learning experiment occurred. BatchNorm running buffers can update during the disposable train-mode forward.",
        ],
        "future_cuda_probe_command": "python scripts/probe_detection_resources.py --device cuda --output results/reports/phase4_resource_plan_cuda.json",
        "future_cuda_scope": "On an actual compatible CUDA Colab session only: measures one autograd forward peak and timing; full-training GPU memory/epoch duration remain NOT_MEASURED without a separately authorized training experiment.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="New report path inside the project; existing reports are never overwritten")
    arguments = parser.parse_args()
    result = probe_resources(arguments.root, device_name=arguments.device, output=arguments.output)
    print(json.dumps({"status": "PASS", "device": result["device"], "models": len(result["models"]),
                      "optimizer_updates": result["optimizer_updates"], "backward_calls": result["backward_calls"]}))
