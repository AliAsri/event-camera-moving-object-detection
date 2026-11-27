"""Run an approved SSDLite or Faster R-CNN trial on a verified CUDA runtime."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pfe_events.detection_data import collate_fn, make_training_loader
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.detection_models import build_detector, detector_info
from pfe_events.detection_training import (
    FASTER_RCNN, predict_batches, require_checkpoint3, require_fasterrcnn_trial, train_one_epoch,
)
from pfe_events.mod_data import ModFrameDataset, load_mod_boxes


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _digest(raw):
    return sha256(raw).hexdigest()


def _atomic_write(path, writer):
    """Publish a complete file and remove a failed write's private temporary."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_bytes(path, raw):
    _atomic_write(path, lambda handle: handle.write(raw))


def atomic_json(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def _atomic_checkpoint(path, value):
    _atomic_write(path, lambda handle: torch.save(value, handle))


def _write_history(path, history):
    if not history:
        return
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    _atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def validate_run_settings(config, args):
    """Keep training within the authorized model, LR and epoch budget."""
    if config.get("training_enabled") is not True:
        raise RuntimeError("Runtime config.training_enabled must be true after GPU preflight.")
    if args.model not in ("ssdlite320", FASTER_RCNN):
        raise ValueError("This entry point supports SSDLite320 and Faster R-CNN MobileNetV3-FPN.")
    planned = config["planned_training"]
    if getattr(args, "extend_from", None) and getattr(args, "resume", None):
        raise ValueError("Use --extend-from for a new child or --resume for that child, never both.")
    epochs = planned["epochs"] if args.epochs is None else args.epochs
    extension = bool(getattr(args, "extend_from", None) or (getattr(args, "resume", None) and config.get("training_extension")))
    if extension:
        plan = config.get("training_extension", {})
        if (args.model != FASTER_RCNN or args.lr != .001 or epochs != 15
                or plan.get("authorized_by") != "student" or not plan.get("client_date")
                or plan.get("source_epochs") != 5 or plan.get("total_epochs") != 15
                or plan.get("model") != FASTER_RCNN or plan.get("learning_rate") != .001
                or not plan.get("source_run") or not plan.get("source_last_sha256")
                or not plan.get("source_best_sha256")):
            raise ValueError("Extension requires the explicit Faster R-CNN 5-to-15 epoch plan at LR 0.001.")
    protocol_epochs = 5 if extension else epochs
    lr = planned["learning_rate_trials_each"][0] if args.lr is None else args.lr
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= protocol_epochs <= min(5, planned["epochs"]):
        raise ValueError("Training requires an integer epoch budget between one and five.")
    if lr not in (0.005, 0.001):
        raise ValueError("The authorized learning rates are 0.005 and 0.001.")
    if planned["batch_size"] != 2 or planned.get("drop_last") is not True:
        raise ValueError("The approved training loader requires batch_size=2 and drop_last=true.")
    representation = config["event_representation"]
    if representation["c_max"] != 12.0 or config["seed"] != 42:
        raise ValueError("The approved runs require the fixed c_max=12 and seed=42.")
    if args.model == FASTER_RCNN:
        if protocol_epochs != 5:
            raise ValueError("Each Faster R-CNN trial requires exactly five epochs.")
    elif lr == 0.001:
        trial = {"model": args.model, "learning_rate": lr, "epochs": 5, "batch_size": 2, "seed": 42}
        if epochs != 5 or planned.get("second_trial") != trial:
            raise ValueError("The 0.001 trial requires its explicit five-epoch configuration.")
    model_config = config["models"].get(args.model, {})
    if (model_config.get("planned_trainable_backbone_layers") != 3
            or model_config.get("planned_backbone_weights") != "MobileNet_V3_Large_Weights.DEFAULT"):
        raise ValueError("The approved run requires the cached ImageNet backbone and three trainable stages.")
    if args.model == "ssdlite320":
        expected_training = {"optimizer": "SGD", "momentum": .9, "weight_decay": .0005,
                             "augmentation": "none", "checkpoint_selection": "validation_AP50"}
        if (any(planned.get(key) != value for key, value in expected_training.items())
                or config.get("image_size") != [480, 640]
                or representation.get("window_us") != 10000 or representation.get("tau_us") != 10000
                or model_config.get("num_classes") != 2 or model_config.get("effective_resolution") != [320, 320]
                or model_config.get("ap_score_threshold") != .001
                or config.get("evaluation", {}).get("ap_score_threshold") != .001):
            raise ValueError("SSDLite requires the approved SGD, geometry, representation and AP50 protocol.")
    return {"model": args.model, "epochs": epochs, "lr": float(lr), "seed": 42,
            "batch_size": 2, "drop_last": True, "optimizer": "SGD",
            "momentum": float(planned["momentum"]), "weight_decay": float(planned["weight_decay"]),
            "c_max": float(representation["c_max"]), "window_us": representation["window_us"],
            "tau_us": representation["tau_us"],
            "ap_score_threshold": config["evaluation"]["ap_score_threshold"],
            "trainable_backbone_layers": 3, "test_evaluation": "NOT_RUN"}


def require_gpu_ready(device_name):
    """Require a working CUDA allocation; never fall back to CPU training."""
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A verified CUDA GPU is required; CPU fallback is disabled.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device is not present.")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    probe = torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    del probe
    free, total = torch.cuda.mem_get_info(device)
    return device, {"device": str(device), "gpu_name": torch.cuda.get_device_name(device),
                    "compute_capability": list(torch.cuda.get_device_capability(device)),
                    "free_gpu_bytes_at_preflight": int(free), "total_gpu_bytes": int(total),
                    "cuda_build": str(torch.version.cuda), "cuda_device_count": torch.cuda.device_count()}


def _prepare_output(output_dir, resume):
    path = Path(output_dir).resolve()
    parts = [part.lower() for part in path.parts]
    is_weights = any(parts[index:index+2] == ["data", "weights"] for index in range(len(parts)-1))
    if "outputs" not in parts and not is_weights:
        raise ValueError("output-dir must be under an outputs/ or data/weights/ directory.")
    if resume and Path(resume).resolve().parent != path:
        raise ValueError("Resume in the checkpoint's same output directory to preserve best.pt and provenance.")
    if path.exists() and not resume and any(item.name != ".gitignore" for item in path.iterdir()):
        raise FileExistsError("Output directory already contains a run; choose a new directory or --resume last.pt.")
    path.mkdir(parents=True, exist_ok=True)
    _atomic_bytes(path / ".gitignore", b"*\n")
    return path


def capture_rng(loader):
    """Use only tensors and Python primitives for weights_only=True checkpoints."""
    numpy_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": {"name": numpy_state[0], "keys": torch.tensor(numpy_state[1].astype(np.int64)),
                      "position": numpy_state[2], "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all(),
            "train_loader": loader.generator.get_state()}


def restore_rng(state, loader):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value["name"], value["keys"].cpu().numpy().astype(np.uint32),
                         value["position"], value["has_gauss"], value["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if len(state["torch_cuda"]) != torch.cuda.device_count():
        raise RuntimeError("CUDA RNG device count changed; exact epoch-boundary resume is unavailable.")
    torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])
    loader.generator.set_state(state["train_loader"].cpu())


def load_resume(path, signature):
    """Read only tensor/primitive checkpoints from this runner, with strict provenance."""
    if Path(path).name != "last.pt":
        raise ValueError("Resume requires last.pt; best.pt is reserved for model selection.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("run_signature") != signature:
        raise ValueError("Resume configuration, manifest or library versions differ from this run.")
    required = ("model_state", "optimizer_state", "rng_state", "history", "completed_epoch", "best_ap50")
    if any(key not in state for key in required):
        raise ValueError("Resume checkpoint is incomplete.")
    if (isinstance(state["completed_epoch"], bool) or not isinstance(state["completed_epoch"], int)
            or state["completed_epoch"] < 1 or not isinstance(state["history"], list)
            or len(state["history"]) != state["completed_epoch"]):
        raise ValueError("Resume must describe consecutive completed epochs.")
    best_ap50 = None
    for epoch, row in enumerate(state["history"], start=1):
        if (not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] != epoch
                or isinstance(row.get("validation_AP50"), bool)
                or not isinstance(row.get("validation_AP50"), (int, float))
                or not math.isfinite(row["validation_AP50"]) or not 0 <= row["validation_AP50"] <= 1):
            raise ValueError("Resume history must describe consecutive epochs with finite AP50.")
        improved = best_ap50 is None or row["validation_AP50"] > best_ap50
        if row.get("selected_as_best") is not improved:
            raise ValueError("Resume history selection flags differ from first-wins AP50 selection.")
        if improved:
            best_ap50 = row["validation_AP50"]
    if state["best_ap50"] != best_ap50:
        raise ValueError("Resume best AP50 differs from its committed history.")
    return state


def _require_matching_best(path, resumed):
    """Check the earlier selected checkpoint before changing resume artifacts."""
    try:
        best = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("The selected best checkpoint is missing or unreadable.") from error
    selected_epoch = next(row["epoch"] for row in resumed["history"]
                          if row["validation_AP50"] == resumed["best_ap50"])
    if (not isinstance(best, dict) or best.get("format_version") != 1
            or best.get("run_signature") != resumed["run_signature"]
            or best.get("completed_epoch") != selected_epoch
            or best.get("best_ap50") != resumed["best_ap50"]
            or best.get("history") != resumed["history"][:selected_epoch]
            or "model_state" not in best):
        raise ValueError("The selected best checkpoint does not match this run's committed history.")
    return best


def load_extension_source(path, config, settings, manifest_sha256, versions, output_dir):
    """Validate the immutable parent run before creating an extended child run."""
    path = Path(path).resolve()
    directory, output = path.parent, Path(output_dir).resolve()
    plan = config["training_extension"]
    if output == directory or output.is_relative_to(directory):
        raise ValueError("Extension output must be separate from the immutable parent run.")
    try:
        hashes_match = (_digest(path.read_bytes()) == plan["source_last_sha256"]
                        and _digest((directory / "best.pt").read_bytes()) == plan["source_best_sha256"])
    except OSError as error:
        raise ValueError("Extension requires readable parent last.pt and best.pt.") from error
    if directory.name != plan["source_run"] or not hashes_match:
        raise ValueError("Extension parent name or checkpoint SHA256 differs from its plan.")
    metadata = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    raw = (directory / "run_config.json").read_bytes()
    parent_config = json.loads(raw.decode("utf-8-sig"))
    payload = {key: metadata[key] for key in ("settings", "config_sha256", "manifest_sha256", "versions")}
    signature = _digest(json.dumps(payload, sort_keys=True).encode("utf-8"))
    if (metadata.get("run_signature") != signature or metadata["config_sha256"] != _digest(raw)
            or metadata["manifest_sha256"] != manifest_sha256 or metadata["versions"] != versions):
        raise ValueError("Extension parent configuration, manifest or library versions differ.")
    parent = load_resume(path, signature)
    parent_settings = {**settings, "epochs": plan["source_epochs"]}
    if (parent.get("settings") != parent_settings or metadata["settings"] != parent_settings
            or parent["completed_epoch"] != plan["source_epochs"]
            or parent.get("test_evaluation") != "NOT_RUN" or metadata.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Extension requires a completed compatible five-epoch parent without test evaluation.")
    # Runtime paths may change; all scientific settings remain identical.
    scientific = ("seed", "image_size", "label_mapping", "event_representation", "models", "split",
                  "planned_training", "evaluation")
    if any(parent_config.get(key) != config.get(key) for key in scientific):
        raise ValueError("Extension may change only the epoch budget, not scientific configuration.")
    with (directory / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        csv_history = list(csv.DictReader(stream))
    if csv_history != [{key: str(value) for key, value in row.items()} for row in parent["history"]]:
        raise ValueError("Parent epochs.csv differs from its committed checkpoint history.")
    best = _require_matching_best(directory / "best.pt", parent)
    if best.get("settings") != parent_settings:
        raise ValueError("Parent best checkpoint settings differ from the committed run.")
    sources = {name: _digest((directory / name).read_bytes())
               for name in ("last.pt", "best.pt", "run_metadata.json", "run_config.json", "epochs.csv")}
    lineage = {"source_run": directory.name, "source_directory": str(directory),
               "source_run_signature": signature, "source_completed_epoch": parent["completed_epoch"],
               "source_best_epoch": best["completed_epoch"], "source_file_sha256": sources,
               "authorized_by": plan["authorized_by"], "client_date": plan["client_date"],
               "total_epochs": settings["epochs"], "change": "epoch budget only; optimizer and RNG restored"}
    return parent, best, metadata, lineage


def _extended_state(state, signature, settings, lineage):
    """Rebind copied parent tensors explicitly to the child run and record their origin."""
    return {**state, "run_signature": signature, "settings": settings,
            "extension_lineage": lineage, "inherited_through_epoch": lineage["source_completed_epoch"]}


def _record_event_metadata(targets, collector):
    """Collect observed counts already computed by an opt-in dataset reader."""
    keys = ("sample_index", "raw_event_count", "rectified_event_count")
    for target in targets:
        if not any(key in target for key in keys):
            continue
        if not all(key in target for key in keys):
            raise ValueError("Incomplete event-count metadata in a prepared sample.")
        index, raw, rectified = (int(target[key].item()) for key in keys)
        if index < 0 or not 0 <= rectified <= raw:
            raise ValueError("Invalid event-count metadata.")
        counts = (raw, rectified)
        if index in collector and collector[index] != counts:
            raise ValueError("Observed event counts changed for an unchanged sample/window.")
        collector[index] = counts


def _write_event_metadata(path, collectors, datasets, window_us):
    fields = ("split", "sample_index", "sequence", "annotation_index", "t_end_us", "window_us",
              "raw_event_count", "rectified_event_count")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for split, samples in collectors.items():
        for index, (raw, rectified) in sorted(samples.items()):
            row = datasets[split].rows[index]
            writer.writerow({"split": split, "sample_index": index, "sequence": row["sequence"],
                             "annotation_index": row["annotation_index"], "t_end_us": row["t_end_us"],
                             "window_us": window_us, "raw_event_count": raw, "rectified_event_count": rectified})
    _atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _progress_batches(loader, progress, path, stage, event_counts=None):
    """Persist progress at most every five seconds and at each stage boundary."""
    total, last_write = len(loader), 0.0
    for index, batch in enumerate(loader):
        if event_counts is not None:
            _record_event_metadata(batch[1], event_counts)
        now = time.monotonic()
        if index == 0 or now-last_write >= 5:
            progress.update(stage=stage, completed_batches=index, total_batches=total, updated_utc=_utc())
            atomic_json(path, progress)
            last_write = now
        yield batch
    progress.update(stage=stage, completed_batches=total, total_batches=total, updated_utc=_utc())
    atomic_json(path, progress)


def _versions():
    versions = {}
    for name in ("torch", "torchvision", "numpy", "h5py", "hdf5plugin", "pycocotools"):
        try:
            versions[name] = str(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_available"
    return versions


def _resource_context():
    """Read current host details without estimating missing historical values."""
    cpu_model, cpu_source = None, "NOT_MEASURED"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model, cpu_source = line.split(":", 1)[1].strip(), "/proc/cpuinfo:model name"
                break
    elif os.environ.get("PROCESSOR_IDENTIFIER"):
        cpu_model, cpu_source = os.environ["PROCESSOR_IDENTIFIER"], "PROCESSOR_IDENTIFIER"
    try:
        pages, page_size = int(os.sysconf("SC_PHYS_PAGES")), int(os.sysconf("SC_PAGE_SIZE"))
        if pages <= 0 or page_size <= 0:
            raise ValueError("Nonpositive physical memory report")
        ram = pages * page_size
        ram_source = "os.sysconf:SC_PHYS_PAGES*SC_PAGE_SIZE"
    except (AttributeError, OSError, ValueError):
        ram, ram_source = None, "NOT_MEASURED"
    return {"cpu_model": cpu_model, "cpu_model_source": cpu_source,
            "ram_total_bytes": ram, "ram_source": ram_source}


def _validate_dataset_scope(train, validation, config):
    if len(validation) == 0:
        raise ValueError("A nonempty validation split is required before optimization.")
    for dataset, key in ((train, "train_sequences"), (validation, "validation_sequences")):
        if {row["sequence"] for row in dataset.rows} != set(config["split"][key]):
            raise ValueError(f"Manifest sequence scope differs from approved {key}.")
    if not any(len(load_mod_boxes(row["annotation_path"])) for row in validation.rows):
        raise ValueError("Validation has no ground truth; AP50 checkpoint selection is undefined.")


def _drop_zero_area_predictions(predictions, image_size=(480, 640)):
    """Discard boxes collapsed by clipping, preserving invalid-data checks."""
    height, width = image_size
    cleaned = []
    removed = 0
    for prediction in predictions:
        boxes, scores = prediction["boxes"], prediction["scores"]
        labels = prediction.get("labels")
        if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
            raise ValueError("Detector predictions must have aligned boxes and scores.")
        if labels is not None and labels.shape != scores.shape:
            raise ValueError("Detector predictions must have aligned labels and scores.")

        sizes = boxes[:, 2:] - boxes[:, :2]
        collapsed = (sizes == 0).any(dim=1) & (sizes >= 0).all(dim=1)
        bounds = boxes.new_tensor([width, height, width, height])
        valid_coordinates = (torch.isfinite(boxes) & (boxes >= 0) & (boxes <= bounds)).all(dim=1)
        drop = collapsed & valid_coordinates & torch.isfinite(scores)
        if labels is not None:
            drop &= (labels == 1) & (labels.dtype == torch.int64)

        kept = ~drop
        result = {**prediction, "boxes": boxes[kept], "scores": scores[kept]}
        if labels is not None:
            result["labels"] = labels[kept]
        cleaned.append(result)
        removed += int(drop.sum())
    return cleaned, removed


def run_training(args):
    config_path, manifest_path = Path(args.config).resolve(), Path(args.manifest).resolve()
    config_raw, manifest_raw = config_path.read_bytes(), manifest_path.read_bytes()
    config = json.loads(config_raw.decode("utf-8-sig"))
    settings = validate_run_settings(config, args)
    approval = require_checkpoint3(args.checkpoint)
    extension_plan = config.get("training_extension")
    if extension_plan and (getattr(args, "extend_from", None) or args.resume):
        if approval.get("training_authorization", {}).get("extension") != extension_plan:
            raise RuntimeError("The extension requires its own recorded student authorization.")
    if approval.get("gpu_resources_verified") is not True:
        raise RuntimeError("GPU resource preflight must be recorded before optimizer construction.")
    model_name = settings["model"]
    preflight_lr = approval.get("gpu_learning_rate")
    preflight_model = approval.get("gpu_model")
    if model_name == FASTER_RCNN:
        require_fasterrcnn_trial(config, approval, settings["lr"])
        if preflight_model is None or preflight_lr is None or not approval.get("gpu_manifest_sha256"):
            raise RuntimeError("Faster R-CNN requires its own model, learning-rate and manifest GPU preflight.")
    elif settings["lr"] == 0.001:
        authorization = approval.get("training_authorization", {}).get("second_trial", {})
        if (authorization.get("authorized_by") != "student" or not authorization.get("client_date")
                or authorization.get("settings") != config["planned_training"]["second_trial"]):
            raise RuntimeError("Explicit student authorization is required for the 0.001 trial.")
        if preflight_lr is None or not approval.get("gpu_manifest_sha256"):
            raise RuntimeError("The 0.001 trial requires its own GPU and manifest preflight.")
    if "gpu_model" in approval and preflight_model != model_name:
        raise RuntimeError("GPU preflight belongs to a different detector model.")
    if preflight_lr is not None and preflight_lr != settings["lr"]:
        raise RuntimeError("GPU preflight belongs to a different learning-rate trial.")
    manifest_sha256 = _digest(manifest_raw)
    expected_digest = approval.get("gpu_manifest_sha256")
    preflight_manifest_binding = "VERIFIED_INLINE"
    if expected_digest is None:
        evidence_ref = approval.get("gpu_evidence_ref")
        if evidence_ref:
            evidence = json.loads(Path(evidence_ref).read_text(encoding="utf-8-sig"))
            expected_digest = evidence.get("manifest_sha256")
            if expected_digest is None:
                raise ValueError("The GPU preflight report has no manifest SHA256. Rerun preflight.")
            preflight_manifest_binding = "VERIFIED_LEGACY_EVIDENCE"
        else:
            preflight_manifest_binding = "NOT_RECORDED_LEGACY_APPROVAL"
    if expected_digest is not None and expected_digest != manifest_sha256:
        raise ValueError("Manifest SHA256 differs from the GPU preflight. Rerun preflight for this manifest.")
    versions = _versions()
    extension = None
    if getattr(args, "extend_from", None):
        extension = load_extension_source(args.extend_from, config, settings, manifest_sha256, versions,
                                          args.output_dir)
    device, hardware = require_gpu_ready(args.device)
    record_event_counts = bool(extension_plan and (extension or args.resume))
    metadata_args = {"include_event_metadata": True} if record_event_counts else {}
    train = ModFrameDataset(manifest_path, "train", settings["c_max"], window_us=settings["window_us"],
                            tau_us=settings["tau_us"], require_rgb=False, **metadata_args)
    validation = ModFrameDataset(manifest_path, "validation", settings["c_max"], window_us=settings["window_us"],
                                 tau_us=settings["tau_us"], require_rgb=False, **metadata_args)
    _validate_dataset_scope(train, validation, config)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    train_loader = make_training_loader(train, batch_size=2, seed=42)
    validation_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    signature_payload = {"settings": settings, "config_sha256": _digest(config_raw),
                         "manifest_sha256": manifest_sha256, "versions": versions}
    signature = _digest(json.dumps(signature_payload, sort_keys=True).encode("utf-8"))
    resumed = load_resume(args.resume, signature) if args.resume else None
    inherited_best, extension_lineage = None, None
    if extension:
        parent, best, parent_metadata, extension_lineage = extension
        resumed = _extended_state(parent, signature, settings, extension_lineage)
        inherited_best = _extended_state(best, signature, settings, extension_lineage)
    if resumed and resumed["completed_epoch"] > settings["epochs"]:
        raise ValueError("Resume checkpoint exceeds the approved epoch budget.")
    output = _prepare_output(args.output_dir, args.resume)
    previous_metadata = None
    if resumed and not extension:
        if not (output / "run_metadata.json").is_file():
            raise ValueError("Resume requires the original run_metadata.json.")
        previous_metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
        if previous_metadata.get("run_signature") != signature:
            raise ValueError("Resume metadata does not match the checkpoint signature.")
        extension_lineage = resumed.get("extension_lineage")
        if extension_lineage != previous_metadata.get("extension_lineage"):
            raise ValueError("Resume extension lineage differs from its metadata.")
        if resumed["history"][-1]["selected_as_best"]:
            # last.pt commits the epoch. Restore derived files if its write was interrupted.
            _atomic_checkpoint(output / "best.pt", resumed)
        else:
            _require_matching_best(output / "best.pt", resumed)
        _write_history(output / "epochs.csv", resumed["history"])
    progress_path = output / "progress.json"
    progress = {"status": "INITIALIZING", "model": settings["model"], "epochs": settings["epochs"],
                "completed_epochs": resumed["completed_epoch"] if resumed else 0,
                "run_signature": signature, "test_evaluation": "NOT_RUN", "updated_utc": _utc()}
    atomic_json(progress_path, progress)
    try:
        if "backbone_cache" in config:
            torch.hub.set_dir(config["backbone_cache"])
        model = build_detector(model_name, pretrained_backbone=True, trainable_backbone_layers=3,
                               score_thresh=settings["ap_score_threshold"]).to(device)
        optimizer = torch.optim.SGD([value for value in model.parameters() if value.requires_grad],
                                    lr=settings["lr"], momentum=settings["momentum"],
                                    weight_decay=settings["weight_decay"])
        history = resumed["history"] if resumed else []
        best_ap50 = resumed["best_ap50"] if resumed else None
        if resumed:
            model.load_state_dict(resumed["model_state"])
            optimizer.load_state_dict(resumed["optimizer_state"])
            restore_rng(resumed["rng_state"], train_loader)
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, check=False) if shutil.which("git") else None
        prediction_type = "Faster R-CNN" if model_name == FASTER_RCNN else "SSD"
        metadata = {"source_status": "DSEC_MOD_REAL_TRAINING", "created_utc": _utc(),
                    "run_signature": signature, **signature_payload, "hardware": hardware,
                    "model": detector_info(model), "approval_record": approval,
                    "approval_sha256": _digest(Path(args.checkpoint).read_bytes()),
                    "preflight_manifest_binding": preflight_manifest_binding,
                    "python": sys.version.split()[0], "script_sha256": _digest(Path(__file__).read_bytes()),
                    "git_hash": git.stdout.strip() if git and git.returncode == 0 else "not_available",
                    "train_examples": len(train), "validation_examples": len(validation),
                    "train_batches_per_epoch": len(train_loader), "validation_batches": len(validation_loader),
                    "dropped_train_examples_per_epoch": len(train) % 2,
                    "resume_from": str(Path(args.resume).resolve()) if args.resume else None,
                    "resume_scope": "completed epoch boundary; no partial-epoch resume",
                    "test_data_loaded": False, "test_evaluation": "NOT_RUN",
                    "checkpoint_selection": "validation_AP50; first epoch wins exact ties",
                    "validation_prediction_filter": (
                        f"Discard finite, in-frame {prediction_type} predictions with zero width or height; "
                        "log removal count per epoch"
                    ),
                    "operational_threshold_tuning": "NOT_RUN; AP uses configured low score floor",
                    "pretrained_weights_downloaded_by_runner": False}
        if extension_lineage:
            metadata["extension_lineage"] = extension_lineage
            metadata["inherited_epochs"] = extension_lineage["source_completed_epoch"]
        sessions = previous_metadata.get("sessions", []) if previous_metadata else (
            list(parent_metadata.get("sessions", [])) if extension else [])
        session_index = len(sessions)
        sessions.append({"session_index": session_index, "created_utc": _utc(), "hardware": hardware,
                         "versions": versions, "start_epoch": len(history)+1,
                         "resume_from": metadata["resume_from"], "cpu_processor": platform.processor(),
                         "logical_cpus": os.cpu_count(), "ram": "not_measured"})
        resources = _resource_context()
        sessions[-1].update(resources)
        metadata["host_resources"] = resources
        event_counts = {"train": {}, "validation": {}}
        event_counts_name = f"event_counts_session_{session_index:02d}.csv"
        if record_event_counts:
            metadata["event_count_collection"] = {
                "scope": "Observed samples from this extension session only; inherited epochs are not reconstructed",
                "enabled": True, "source": event_counts_name, "historical_values_estimated": False}
            sessions[-1]["event_counts_ref"] = event_counts_name
            _write_event_metadata(output / event_counts_name, event_counts,
                                  {"train": train, "validation": validation}, settings["window_us"])
        if previous_metadata:
            metadata["created_utc"] = previous_metadata["created_utc"]
        metadata["sessions"] = sessions
        metadata["determinism"] = "Seeds/RNG are recorded; bitwise reproducibility of CUDA kernels is not guaranteed."
        atomic_json(output / "run_metadata.json", metadata)
        _atomic_bytes(output / "run_config.json", config_raw)
        if extension:
            # Child metadata and best are durable before committing copied last.pt.
            _atomic_checkpoint(output / "best.pt", inherited_best)
            _atomic_checkpoint(output / "last.pt", resumed)
            _write_history(output / "epochs.csv", resumed["history"])
        for epoch in range(len(history)+1, settings["epochs"]+1):
            progress.update(status="RUNNING", epoch=epoch, stage="training", updated_utc=_utc())
            atomic_json(progress_path, progress)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            epoch_start = time.perf_counter()
            trained = train_one_epoch(model, _progress_batches(train_loader, progress, progress_path, "training",
                                      event_counts["train"] if record_event_counts else None),
                                      optimizer, device, args.checkpoint)
            torch.cuda.synchronize(device)
            train_seconds = time.perf_counter()-epoch_start
            train_peak = int(torch.cuda.max_memory_allocated(device))
            validation_start = time.perf_counter()
            predictions, targets = predict_batches(model, _progress_batches(validation_loader, progress,
                                                    progress_path, "validation",
                                                    event_counts["validation"] if record_event_counts else None), device)
            if record_event_counts:
                _write_event_metadata(output / event_counts_name, event_counts,
                                      {"train": train, "validation": validation}, settings["window_us"])
            predictions, removed_zero_area = _drop_zero_area_predictions(predictions)
            metrics = evaluate_detection(predictions, targets, score_threshold=settings["ap_score_threshold"],
                                         ap_score_threshold=settings["ap_score_threshold"])
            torch.cuda.synchronize(device)
            validation_seconds = time.perf_counter()-validation_start
            ap50 = metrics["AP50"]
            if ap50 is None or not math.isfinite(ap50) or not 0 <= ap50 <= 1:
                raise RuntimeError("Validation AP50 is undefined or invalid; checkpoint selection cancelled.")
            if trained["mean_loss"] is None or not math.isfinite(trained["mean_loss"]):
                raise RuntimeError("Training returned no finite mean loss.")
            improved = best_ap50 is None or ap50 > best_ap50
            if improved:
                best_ap50 = float(ap50)
            history.append({"epoch": epoch, "session_index": session_index, "train_mean_loss": trained["mean_loss"],
                            "validation_AP50": float(ap50), "learning_rate": settings["lr"],
                            "train_examples": trained["examples"], "validation_examples": len(targets),
                            "removed_zero_area_predictions": removed_zero_area,
                            "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                            "epoch_seconds": time.perf_counter()-epoch_start,
                            "training_peak_gpu_allocated_bytes": train_peak,
                            "epoch_peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                            "epoch_peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                            "selected_as_best": improved, "seed": 42, "metadata": "run_metadata.json"})
            state = {"format_version": 1, "run_signature": signature, "completed_epoch": epoch,
                     "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "rng_state": capture_rng(train_loader), "history": history, "best_ap50": best_ap50,
                     "settings": settings, "test_evaluation": "NOT_RUN"}
            if extension_lineage:
                state["extension_lineage"] = extension_lineage
                state["inherited_through_epoch"] = extension_lineage["source_completed_epoch"]
            progress.update(stage="checkpointing", updated_utc=_utc())
            atomic_json(progress_path, progress)
            _atomic_checkpoint(output / "last.pt", state)
            if improved:
                _atomic_checkpoint(output / "best.pt", state)
            _write_history(output / "epochs.csv", history)
            progress.update(completed_epochs=epoch, best_AP50=best_ap50, stage="epoch_complete", updated_utc=_utc())
            atomic_json(progress_path, progress)
            print(json.dumps({"status": "EPOCH_COMPLETE", **history[-1]}, allow_nan=False), flush=True)
            del predictions, targets
        progress.update(status="COMPLETE", stage="complete", best_AP50=best_ap50,
                        completed_epochs=len(history), updated_utc=_utc())
        atomic_json(progress_path, progress)
        return progress
    except (Exception, KeyboardInterrupt) as error:
        if record_event_counts and "event_counts" in locals():
            try:
                _write_event_metadata(output / event_counts_name, event_counts,
                                      {"train": train, "validation": validation}, settings["window_us"])
            except Exception as export_error:
                progress["event_count_export_error"] = str(export_error)
        progress.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                        error_type=type(error).__name__, error=str(error), updated_utc=_utc(),
                        resume_instruction="Resume last.pt from the last completed epoch; partial epoch is rerun.")
        atomic_json(progress_path, progress)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description="Approved detector GPU trials, without official-test evaluation.")
    parser.add_argument("--model", choices=["ssdlite320", FASTER_RCNN], default="ssdlite320")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/phase4_detection.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", type=Path, default=None)
    continuation.add_argument("--extend-from", type=Path, default=None,
                              help="Fork the authorized 5-to-15 epoch extension into a new output directory")
    return parser


if __name__ == "__main__":
    run_training(build_parser().parse_args())
