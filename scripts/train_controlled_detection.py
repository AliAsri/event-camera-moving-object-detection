"""Run one explicit validation-only detector control after a separate CUDA preflight."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_detection as history
from pfe_events.detection_data import collate_fn, make_training_loader
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.detection_models import build_detector, detector_info
from pfe_events.detection_training import predict_batches, require_checkpoint3, train_one_epoch
from pfe_events.detection_training import configure_determinism, validation_losses
from pfe_events.mod_data import ModFrameDataset

FASTER = "fasterrcnn_mobilenet_v3_large_fpn"
COMMON = {"epochs": 5, "batch_size": 2, "seed": 42, "variant": {}, "optimizer": "SGD",
          "momentum": .9, "weight_decay": .0005, "augmentation": "none", "window_us": 10000,
          "tau_us": 10000, "c_max": 12., "ap_score_threshold": .001, "trainable_backbone_layers": 3,
          "initialization": "fresh_detector_head_cached_ImageNet_backbone",
          "checkpoint_selection": "validation_AP50"}
SCIENTIFIC_KEYS = ("seed", "image_size", "label_mapping", "event_representation", "models", "split",
                   "planned_training", "evaluation")
UPSTREAM_MANIFEST_SHA256 = "6ee43f14d726dda6257102e95d937a26437f9c3a3a017f1f713176441ede7399"
EMBEDDED_SHA256 = {
    "portable_manifest.json": "5ef4cc73e7a929c175589638ddf76e06ca5eabe061c13e4ee582f2fc6653c09d",
    "data_files_manifest.json": "927c8ff098ed2a8e4380bc8923eddcf71e5224440e5c9a8fbeade6d14362fa2f",
    "weights_info.json": "7155c10c6691932de9943e8ae19e829abad0027d74603e2896dfa7369727240f",
}


def approved_asset(name):
    """Read the pinned portable inputs/backbone metadata from the code kit."""
    path = ROOT / name
    if path.is_file():
        raw = path.read_bytes()
    else:
        with ZipFile(ROOT / "deliverables/audited_20261114/fasterrcnn/pfe_fasterrcnn_colab.zip") as archive:
            raw = archive.read(name)
    if sha256(raw).hexdigest() != EMBEDDED_SHA256[name]:
        raise ValueError(f"Approved code-kit asset checksum differs: {name}")
    return json.loads(raw)


def approved_runtime_manifest(config):
    from colab_setup import PATH_KEYS, safe_destination
    portable = approved_asset("portable_manifest.json")
    if portable.get("upstream_manifest_sha256") != UPSTREAM_MANIFEST_SHA256:
        raise ValueError("Portable manifest does not derive from the approved original manifest.")
    rows = []
    for original in portable["rows"]:
        row = dict(original)
        for key in PATH_KEYS:
            row[key] = str(safe_destination(config["dataset_root"], row[key]))
        rows.append(row)
    return {**portable, "path_style": "absolute_runtime_paths", "rows": rows}


def backbone_provenance(config):
    info = approved_asset("weights_info.json")
    path = Path(config["backbone_cache"]) / "checkpoints" / Path(info["cache_file"]).name
    if digest(path) != info["sha256"]:
        raise ValueError("Cached ImageNet backbone checksum differs from the approved weights.")
    return {"filename": path.name, "sha256": info["sha256"]}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def expected_trials():
    trials = {}
    def add(name, model, lr, factor, reference, **change):
        trials[name] = {**COMMON, "model": model, "lr": lr, "changed_factor": factor,
                        "reference_trial": reference, **change}
    add("faster_reference", FASTER, .001, "none", "faster_reference")
    add("faster_small_anchors", FASTER, .001, "anchor_sizes", "faster_reference",
        variant={"anchor_sizes": [[8, 16, 32, 64, 128]] * 3})
    add("faster_resolution320", FASTER, .001, "fixed_size", "faster_reference",
        variant={"fixed_size": [320, 320]})
    for seed in (7, 123):
        add(f"faster_seed{seed}", FASTER, .001, "seed", "faster_reference", seed=seed)
    add("ssdlite_reference", "ssdlite320", .005, "none", "ssdlite_reference")
    for seed in (7, 123):
        add(f"ssdlite_seed{seed}", "ssdlite320", .005, "seed", "ssdlite_reference", seed=seed)
    add("ssdlite_batch8", "ssdlite320", .005, "batch_size", "ssdlite_reference", batch_size=8)
    return trials


def load_trial(registry_path, trial_id):
    registry_path = Path(registry_path)
    raw = registry_path.read_bytes()
    registry = json.loads(raw)
    if (registry.get("status") != "PREPARED_NOT_RUN" or registry.get("prepared_date") != "2026-11-15"
            or registry.get("scope") != "POSTHOC_VALIDATION_ONLY_AFTER_FROZEN_OFFICIAL_TEST"
            or registry.get("automatic_trial_loop") is not False or registry.get("trials") != expected_trials()):
        raise ValueError("Controlled registry must retain the explicit single-factor prepared trials.")
    if trial_id not in registry["trials"]:
        raise ValueError("Choose one explicit trial; automatic sweeps are not supported.")
    return registry["trials"][trial_id], sha256(raw).hexdigest()


def validate_inputs(args):
    trial, registry_sha = load_trial(args.registry, args.trial)
    config = json.loads(args.config.read_bytes())
    baseline = json.loads((ROOT / "configs/phase4_detection.json").read_bytes())
    if config.get("training_enabled") is not True or any(config.get(k) != baseline.get(k) for k in SCIENTIFIC_KEYS):
        raise ValueError("Runtime must preserve the frozen base science; only the selected trial changes one factor.")
    approval = require_checkpoint3(args.checkpoint)
    plan = approval.get("training_authorization", {}).get("controlled_detection", {})
    if (plan.get("trial") != args.trial or plan.get("registry_sha256") != registry_sha
            or plan.get("prepared_by") != "student" or plan.get("prepared_at") != "2026-11-15"):
        raise RuntimeError("The selected controlled preparation must be recorded in the runtime checkpoint.")
    manifest_raw = args.manifest.read_bytes()
    manifest = json.loads(manifest_raw)
    manifest_sha = sha256(manifest_raw).hexdigest()
    if (plan.get("manifest_sha256") != manifest_sha or manifest != approved_runtime_manifest(config)):
        raise ValueError("Runtime manifest must be the exact approved portable inputs rebased to this data root.")
    approved_asset("data_files_manifest.json")
    rows = manifest.get("rows", [])
    counts = {split: sum(row.get("split") == split for row in rows) for split in ("train", "validation")}
    if (counts != {"train": 9558, "validation": 937}
            or any(row.get("split") not in ("train", "validation") for row in rows)):
        raise ValueError("Controlled inputs must contain only the approved 9558 train and 937 validation rows.")
    if args.resume is not None and (args.preflight_only or Path(args.resume).name != "last.pt"):
        raise ValueError("Only training may resume the selected run's last.pt.")
    return config, approval, trial, registry_sha, digest(args.config), manifest_sha


def build_trial_model(trial):
    return build_detector(trial["model"], pretrained_backbone=True,
                          trainable_backbone_layers=3, score_thresh=.001, **trial["variant"])


def payload(args, validated):
    config, _, trial, registry_sha, config_sha, manifest_sha = validated
    files = ("scripts/train_controlled_detection.py", "scripts/train_detection.py",
             "src/pfe_events/detection_models.py", "src/pfe_events/mod_data.py",
             "src/pfe_events/io.py", "src/pfe_events/detection_training.py")
    return {"trial_id": args.trial, "settings": trial, "registry_sha256": registry_sha,
            "config_sha256": config_sha, "manifest_sha256": manifest_sha,
            "upstream_manifest_sha256": UPSTREAM_MANIFEST_SHA256,
            "embedded_asset_sha256": EMBEDDED_SHA256, "backbone": backbone_provenance(config),
            "checkpoint3_sha256": digest(args.checkpoint), "versions": history._versions(),
            "code_sha256": {name: digest(ROOT / name) for name in files}}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def datasets(args, config, trial):
    options = {"c_max": 12, "window_us": 10000, "tau_us": 10000,
               "require_rgb": False, "include_event_metadata": True}
    train = ModFrameDataset(args.manifest, "train", **options)
    validation = ModFrameDataset(args.manifest, "validation", **options)
    history._validate_dataset_scope(train, validation, config)
    return train, validation


def preflight(args):
    validated = validate_inputs(args)
    if args.preflight_file.exists():
        raise FileExistsError("Choose a new preflight file; clear only the obsolete runtime proof explicitly.")
    config, _, trial, *_ = validated
    provenance = payload(args, validated)
    torch.hub.set_dir(config["backbone_cache"])
    device, hardware = history.require_gpu_ready(args.device)
    train, validation = datasets(args, config, trial)
    try:
        seed_everything(trial["seed"])
        batch = [train[i] for i in range(trial["batch_size"])]
        images, targets = collate_fn(batch)
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        model = build_trial_model(trial).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        with torch.no_grad():
            losses = model(images, targets)
        if not losses or any(not bool(torch.isfinite(value).all()) for value in losses.values()):
            raise RuntimeError("Selected trial has nonfinite CUDA forward losses.")
        model.eval()
        with torch.inference_mode():
            outputs = model(images[:1])
        if any(not bool(torch.isfinite(output[key]).all()) for output in outputs for key in ("boxes", "scores")):
            raise RuntimeError("Selected trial has nonfinite CUDA evaluation predictions.")
        torch.cuda.synchronize(device)
        result = {"status": "READY_FORWARD_ONLY", "created_utc": history._utc(),
                  "payload": provenance, "hardware": hardware, "model": detector_info(model),
                  "source_status": "REAL_COLAB_CONTROLLED_TRIAL_PREFLIGHT",
                  "batch_size_probed": trial["batch_size"], "finite_cuda_losses": True,
                  "train_mode_forward_losses": {k: float(v.detach().cpu()) for k, v in losses.items()},
                  "forward_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                  "forward_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                  "memory_scope": "Train-mode forward without gradients plus batch-one eval; not a complete training peak.",
                  "optimizer_updates": 0, "backward_calls": 0, "training_executed": False,
                  "full_backward_memory_verified": False, "official_test_loaded": False}
        args.preflight_file.parent.mkdir(parents=True, exist_ok=True)
        history.atomic_json(args.preflight_file, result)
        return result
    finally:
        train.close()
        validation.close()


def require_preflight(args, validated):
    proof = json.loads(args.preflight_file.read_bytes())
    if (proof.get("status") != "READY_FORWARD_ONLY" or proof.get("payload") != payload(args, validated)
            or proof.get("optimizer_updates") != 0 or proof.get("backward_calls") != 0
            or proof.get("finite_cuda_losses") is not True):
        raise RuntimeError("Run this exact selected trial's current CUDA preflight before training.")
    return proof


def run_training(args):
    validated = validate_inputs(args)
    proof = require_preflight(args, validated)
    config, _, trial, *_ = validated
    provenance = payload(args, validated)
    signature = sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    resumed = history.load_resume(args.resume, signature) if args.resume else None
    if resumed and (resumed.get("settings") != trial or resumed["completed_epoch"] > trial["epochs"]):
        raise ValueError("Resume settings or epoch budget differ from the controlled trial.")
    output = history._prepare_output(args.output_dir, args.resume)
    previous = None
    if resumed:
        previous = json.loads((output / "run_metadata.json").read_bytes())
        if previous.get("run_signature") != signature:
            raise ValueError("Resume metadata signature differs.")
        if resumed["history"][-1]["selected_as_best"]:
            history._atomic_checkpoint(output / "best.pt", resumed)
        else:
            history._require_matching_best(output / "best.pt", resumed)
        history._write_history(output / "epochs.csv", resumed["history"])
    torch.hub.set_dir(config["backbone_cache"])
    device, hardware = history.require_gpu_ready(args.device)
    if hardware.get("gpu_name") != proof.get("hardware", {}).get("gpu_name"):
        raise RuntimeError("GPU changed since the selected trial's preflight.")
    train, validation = datasets(args, config, trial)
    progress = {"status": "INITIALIZING", "trial": args.trial, "epochs": trial["epochs"],
                "completed_epochs": resumed["completed_epoch"] if resumed else 0,
                "test_evaluation": "NOT_RUN", "updated_utc": history._utc()}
    collectors = {"train": {}, "validation": {}}
    session = len(previous.get("sessions", [])) if previous else 0
    counts_file = f"event_counts_session_{session:02d}.csv"
    history.atomic_json(output / "progress.json", progress)
    try:
        determinism = configure_determinism(bool(getattr(args, "deterministic", False)))
        seed_everything(trial["seed"])
        loader = make_training_loader(train, batch_size=trial["batch_size"], seed=trial["seed"])
        val_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
        model = build_trial_model(trial).to(device)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=trial["lr"],
                                    momentum=.9, weight_decay=.0005)
        records, best = [], None
        if resumed:
            model.load_state_dict(resumed["model_state"])
            optimizer.load_state_dict(resumed["optimizer_state"])
            history.restore_rng(resumed["rng_state"], loader)
            records, best = resumed["history"], resumed["best_ap50"]
        sessions = list(previous.get("sessions", [])) if previous else []
        sessions.append({"session_index": session, "started_utc": history._utc(), "hardware": hardware,
                         "resources": history._resource_context(), "event_counts_ref": counts_file,
                         "determinism": determinism})
        metadata = {"source_status": "REAL_CONTROLLED_DSEC_MOD_TRAINING",
                    "created_utc": previous["created_utc"] if previous else history._utc(),
                    "run_signature": signature, **provenance, "preflight_sha256": digest(args.preflight_file),
                    "sessions": sessions, "model": detector_info(model), "test_evaluation": "NOT_RUN",
                    "comparison_scope": "Posthoc validation only; compare fresh controls with identical library versions.",
                    "historical_event_counts_estimated": False,
                    "determinism": "Seeds and RNG are restored; per-session kernel settings are in sessions[].determinism; "
                                   "bitwise CUDA reproducibility is not guaranteed.",
                    "loss_logging": "epochs.csv adds native train_/validation_ loss components and validation_mean_loss "
                                    "(train mode, no_grad, BatchNorm frozen, forked RNG)."}
        history.atomic_json(output / "run_metadata.json", metadata)
        history._atomic_bytes(output / "run_config.json", args.config.read_bytes())
        history._write_event_metadata(output / counts_file, collectors, {"train": train, "validation": validation}, 10000)
        for epoch in range(len(records) + 1, trial["epochs"] + 1):
            progress.update(status="RUNNING", epoch=epoch, updated_utc=history._utc())
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            trained = train_one_epoch(model, history._progress_batches(loader, progress, output / "progress.json",
                                      "training", collectors["train"]), optimizer, device, args.checkpoint)
            torch.cuda.synchronize(device)
            train_seconds, train_peak = time.perf_counter() - start, int(torch.cuda.max_memory_allocated(device))
            start = time.perf_counter()
            predictions, targets = predict_batches(model, history._progress_batches(val_loader, progress,
                                                   output / "progress.json", "validation", collectors["validation"]), device)
            predictions, removed = history._drop_zero_area_predictions(predictions)
            metrics = evaluate_detection(predictions, targets, score_threshold=.001, ap_score_threshold=.001)
            validation_loss = validation_losses(model, val_loader, device)
            if validation_loss["mean_loss"] is None or not math.isfinite(validation_loss["mean_loss"]):
                raise RuntimeError("Nonfinite validation loss; checkpoint selection cancelled.")
            ap = metrics["AP50"]
            if (ap is None or not math.isfinite(ap) or not 0 <= ap <= 1
                    or trained["mean_loss"] is None or not math.isfinite(trained["mean_loss"])):
                raise RuntimeError("Nonfinite epoch results; checkpoint selection cancelled.")
            improved = best is None or ap > best
            if improved:
                best = float(ap)
            records.append({"epoch": epoch, "session_index": session, "train_mean_loss": trained["mean_loss"],
                            "validation_AP50": float(ap), "selected_as_best": improved,
                            "learning_rate": trial["lr"], "batch_size": trial["batch_size"], "seed": trial["seed"],
                            "train_examples": trained["examples"], "validation_examples": len(targets),
                            "removed_zero_area_predictions": removed, "train_seconds": train_seconds,
                            "validation_seconds": time.perf_counter() - start,
                            "training_peak_gpu_allocated_bytes": train_peak,
                            "epoch_peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                            "epoch_peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                            "validation_mean_loss": validation_loss["mean_loss"],
                            **{f"train_{key}": value for key, value in trained.get("mean_loss_components", {}).items()},
                            **{f"validation_{key}": value
                               for key, value in validation_loss["mean_loss_components"].items()}})
            state = {"format_version": 1, "run_signature": signature, "completed_epoch": epoch,
                     "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "rng_state": history.capture_rng(loader), "history": records, "best_ap50": best,
                     "settings": trial, "test_evaluation": "NOT_RUN"}
            history._atomic_checkpoint(output / "last.pt", state)
            if improved:
                history._atomic_checkpoint(output / "best.pt", state)
            history._write_history(output / "epochs.csv", records)
            history._write_event_metadata(output / counts_file, collectors, {"train": train, "validation": validation}, 10000)
            progress.update(completed_epochs=epoch, best_AP50=best, updated_utc=history._utc())
            history.atomic_json(output / "progress.json", progress)
            print(json.dumps({"status": "EPOCH_COMPLETE", **records[-1]}), flush=True)
        progress.update(status="COMPLETE", updated_utc=history._utc())
        history.atomic_json(output / "progress.json", progress)
        return progress
    except (Exception, KeyboardInterrupt) as error:
        try:
            history._write_event_metadata(output / counts_file, collectors, {"train": train, "validation": validation}, 10000)
        except Exception as export_error:
            progress["event_count_export_error"] = str(export_error)
        progress.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                        error_type=type(error).__name__, error=str(error), updated_utc=history._utc())
        history.atomic_json(output / "progress.json", progress)
        raise
    finally:
        train.close()
        validation.close()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs/controlled_detection_trials.json")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-file", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--deterministic", action="store_true",
                        help="Opt in to deterministic cuDNN/cuBLAS kernels (recorded per session)")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight-only", action="store_true")
    modes.add_argument("--train", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    result = preflight(args) if args.preflight_only else run_training(args)
    print(json.dumps({"status": result["status"], "training_executed": not args.preflight_only}))
