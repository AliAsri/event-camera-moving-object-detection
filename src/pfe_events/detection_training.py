"""Generic training functions for canonical samples; no raw DSEC-MOD reader."""

import json
from pathlib import Path

import torch


FASTER_RCNN = "fasterrcnn_mobilenet_v3_large_fpn"


def require_fasterrcnn_trial(config, approval, learning_rate):
    """Check the authorized comparison protocol before GPU preflight or training."""
    scope = {"model": FASTER_RCNN, "epochs": 5, "batch_size": 2, "seed": 42}
    learning_rates = (0.005, 0.001)
    trials = [{**scope, "learning_rate": rate} for rate in learning_rates]
    planned = config.get("planned_training", {})
    if learning_rate not in learning_rates or planned.get("fasterrcnn_trials") != trials:
        raise ValueError("Faster R-CNN requires the two configured five-epoch trials at 0.005 and 0.001.")
    authorization = approval.get("training_authorization", {}).get("fasterrcnn_trials", {})
    if (approval.get("status") != "APPROVED" or approval.get("approved_by") != "student"
            or authorization.get("authorized_by") != "student" or not authorization.get("client_date")
            or authorization.get("settings") != trials):
        raise RuntimeError("Explicit student authorization is required for both Faster R-CNN trials.")
    expected_training = {"epochs": 5, "batch_size": 2, "optimizer": "SGD", "momentum": 0.9,
                         "weight_decay": 0.0005, "augmentation": "none", "checkpoint_selection": "validation_AP50"}
    if planned.get("drop_last") is not True or any(planned.get(key) != value for key, value in expected_training.items()):
        raise ValueError("Faster R-CNN training must match the approved SGD, batch and validation protocol.")
    representation = config.get("event_representation", {})
    model = config.get("models", {}).get(FASTER_RCNN, {})
    if (config.get("seed") != 42 or config.get("image_size") != [480, 640]
            or representation.get("c_max") != 12 or representation.get("window_us") != 10000
            or representation.get("tau_us") != 10000
            or model.get("min_size") != 480 or model.get("max_size") != 640
            or model.get("num_classes") != 2 or model.get("planned_trainable_backbone_layers") != 3
            or model.get("planned_backbone_weights") != "MobileNet_V3_Large_Weights.DEFAULT"
            or model.get("ap_score_threshold") != 0.001
            or config.get("evaluation", {}).get("ap_score_threshold") != 0.001):
        raise ValueError("Faster R-CNN requires the approved native image geometry, representation and model settings.")
    return {**scope, "learning_rate": learning_rate}


def require_checkpoint3(checkpoint_path):
    """Reject missing/incomplete approval before any optimizer operation.

    The record must be completed only after explicit student approval. It is a
    workflow guard, not an independent proof of authorship of that approval.
    """
    path=Path(checkpoint_path)
    if not path.is_file():
        raise RuntimeError('Checkpoint 3: approval record is missing; training is disabled.')
    record=json.loads(path.read_text(encoding='utf-8'))
    required=('dataset_ready','split_verified','real_gt_overlays_verified',
              'data_license_resolved','training_enabled')
    if (record.get('checkpoint')!=3 or record.get('status')!='APPROVED'
            or any(record.get(key) is not True for key in required)
            or record.get('normalization_fitted_on')!='train'
            or record.get('approved_by')!='student' or not record.get('approved_at')):
        raise RuntimeError('Checkpoint 3: data checks and explicit student approval are required before training.')
    return record


def train_one_epoch(model, loader, optimizer, device, checkpoint_path):
    """Train canonical prepared samples only after the checkpoint guard passes.

    This function is provided for later authorized runs. Preparation and smoke
    tests do not call it; no dataset format is assumed here.
    """
    require_checkpoint3(checkpoint_path)
    model.train()
    total_loss, examples=0.0,0
    component_sums={}
    for images,targets in loader:
        images=[image.to(device) for image in images]
        targets=[{key:value.to(device) for key,value in target.items()} for target in targets]
        losses=model(images,targets)
        loss=sum(losses.values())
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite detector loss; optimizer step cancelled.')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss+=float(loss.detach())*len(images)
        for key,value in losses.items():
            component_sums[key]=component_sums.get(key,0.0)+float(value.detach())*len(images)
        examples+=len(images)
    return {'mean_loss':total_loss/examples if examples else None,'examples':examples,
            'mean_loss_components':{key:value/examples for key,value in sorted(component_sums.items())}
            if examples else {}}


def validation_losses(model, loader, device):
    """Mean native detector losses on held-out samples, without changing the model.

    torchvision detectors only return losses in train mode, so train mode is
    used under no_grad. BatchNorm layers are kept in eval mode so their running
    statistics are not updated by validation data (SSDLite uses ordinary
    BatchNorm). Random proposal sampling runs inside a forked RNG so that the
    training random streams are identical with or without this measurement.
    The model is returned in eval mode. No optimizer or backward is involved.
    """
    devices=[torch.device(device)] if torch.device(device).type=='cuda' else []
    sums,examples={},0
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        try:
            for images,targets in loader:
                images=[image.to(device) for image in images]
                targets=[{key:value.to(device) for key,value in target.items()
                          if key in ('boxes','labels')} for target in targets]
                losses=model(images,targets)
                for key,value in losses.items():
                    if not bool(torch.isfinite(value)):
                        raise RuntimeError('Nonfinite validation loss.')
                    sums[key]=sums.get(key,0.0)+float(value)*len(images)
                examples+=len(images)
        finally:
            model.eval()
    means={key:value/examples for key,value in sorted(sums.items())} if examples else {}
    return {'mean_loss':sum(means.values()) if examples else None,'examples':examples,
            'mean_loss_components':means}


def configure_determinism(enabled):
    """Opt in to deterministic cuDNN/cuBLAS kernels and return what was set.

    warn_only=True keeps training possible when an operation (for example a
    CUDA RoIAlign backward) has no deterministic kernel; such operations are
    reported by PyTorch warnings rather than silently assumed deterministic.
    Bitwise reproducibility across GPUs or library versions is not implied.
    """
    import os
    if not isinstance(enabled, bool):
        raise ValueError('enabled must be a boolean')
    if enabled:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=enabled
    torch.use_deterministic_algorithms(enabled, warn_only=True)
    return {'deterministic_algorithms': enabled, 'warn_only': True,
            'cudnn_deterministic': enabled, 'cudnn_benchmark': False,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'scope': 'Reduces run-to-run kernel nondeterminism on one GPU/software stack; not a bitwise guarantee.'}


def predict_batches(model, loader, device='cpu'):
    """Return native-coordinate predictions without training or score tuning."""
    model.eval()
    predictions,targets_out=[],[]
    with torch.inference_mode():
        for images,targets in loader:
            outputs=model([image.to(device) for image in images])
            predictions.extend({key:value.detach().cpu() for key,value in output.items()} for output in outputs)
            targets_out.extend({key:value.detach().cpu() for key,value in target.items()} for target in targets)
    return predictions,targets_out
