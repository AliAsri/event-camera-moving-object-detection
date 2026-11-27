"""Load a selected detector checkpoint and replay the MOD validation split."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import platform
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader

from colab_setup import safe_destination, sha256_file
from train_detection import _drop_zero_area_predictions, _versions, atomic_json

from pfe_events.detection_data import collate_fn
from pfe_events.detection_models import build_detector, detector_info
from pfe_events.detection_training import predict_batches
from pfe_events.mod_data import ModFrameDataset


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_FILES = {"ssdlite320": "ssdlite_predictions.json",
                    "fasterrcnn_mobilenet_v3_large_fpn": "fasterrcnn_predictions.json"}


def prediction_output_path(root, model, output=None):
    """Bind the default cache to its model and refuse overwrite before loading."""
    if model not in PREDICTION_FILES:
        raise ValueError("Unsupported selected detector model")
    path = Path(output) if output is not None else Path(root) / "data/derived/phase4_validation" / PREDICTION_FILES[model]
    if path.exists() or path.with_name(f".{path.name}.publish").exists():
        raise FileExistsError(f"Prediction cache already exists or is being written; choose a new --output: {path}")
    return path


def publish_predictions(path, value):
    """Atomically publish a new cache while cooperating writers hold a guard."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = path.with_name(f".{path.name}.publish")
    with guard.open("x"):
        pass
    try:
        if path.exists():
            raise FileExistsError(f"Preserving existing prediction cache: {path}")
        atomic_json(path, value)
    finally:
        guard.unlink(missing_ok=True)


def load_selected_model(root, archive_path, descriptor, device="cpu"):
    """Verify archive, run settings and tensor schema before strict model loading.

    descriptor.score_threshold records the operating point. Native postprocessing
    retains the low AP score floor from the training settings.
    """
    root, archive_path = Path(root), Path(archive_path)
    if archive_path.name != descriptor["archive_file"] or sha256_file(archive_path) != descriptor["archive_sha256"]:
        raise ValueError("Selected detector archive filename or SHA-256 differs from the selection")
    member = descriptor["member"]
    prefix = PurePosixPath(member).parent.as_posix()
    if PurePosixPath(prefix).name != descriptor["run"] or PurePosixPath(member).name != "best.pt":
        raise ValueError("Selected checkpoint must be the selected run's best.pt member")
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        required = (member, f"{prefix}/run_metadata.json")
        if any(names.count(name) != 1 for name in required):
            raise ValueError("Selected checkpoint and run metadata must each appear exactly once")
        weights = archive.read(member)
        run = json.loads(archive.read(f"{prefix}/run_metadata.json"))
    if sha256(weights).hexdigest() != descriptor["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint SHA-256 differs from the selection")
    checkpoint = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    settings = run["settings"]
    if (checkpoint["format_version"] != 1 or checkpoint["run_signature"] != run["run_signature"]
            or checkpoint["settings"] != settings or checkpoint["completed_epoch"] != descriptor["epoch"]
            or settings["model"] != descriptor["model"] or settings["lr"] != descriptor["learning_rate"]
            or checkpoint["best_ap50"] != descriptor["colab_validation_AP50"]):
        raise ValueError("Checkpoint settings, epoch or validation AP50 differ from the selection")

    weights_info = root / "weights_info.json"
    if weights_info.is_file():
        cache = json.loads(weights_info.read_bytes())
    else:
        profile = json.loads((root / "results/reports/phase4_pretrained_model_checks.json").read_bytes())
        cache = profile["backbone"]
    backbone = root / cache["cache_file"]
    if sha256_file(backbone) != cache["sha256"]:
        raise ValueError("Local ImageNet backbone cache SHA-256 mismatch")
    torch.hub.set_dir(str(backbone.parent.parent))
    model = build_detector(settings["model"], pretrained_backbone=True,
                           trainable_backbone_layers=settings["trainable_backbone_layers"],
                           score_thresh=settings["ap_score_threshold"])
    info = detector_info(model)
    for key in ("name", "num_classes", "num_parameters", "transform", "postprocess", "backbone_normalization_types"):
        if info[key] != run["model"][key]:
            raise ValueError(f"Native detector architecture differs from Colab for {key}")
    expected, actual = model.state_dict(), checkpoint["model_state"]
    if expected.keys() != actual.keys():
        raise ValueError("Selected checkpoint tensor names differ from the native model")
    for key, value in actual.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype):
            raise ValueError(f"Selected checkpoint tensor shape or dtype differs for {key}")
    model.load_state_dict(actual, strict=True)
    model.to(device).eval()
    return model, {
        "checkpoint": {"archive": archive_path.name, "archive_sha256": descriptor["archive_sha256"],
                       "member": member, "sha256": descriptor["checkpoint_sha256"],
                       "epoch": checkpoint["completed_epoch"], "run_signature": run["run_signature"],
                       "colab_manifest_sha256": run["manifest_sha256"],
                       "colab_validation_AP50": checkpoint["best_ap50"]},
        "model": info, "settings": settings,
        "event_representation": {key: settings[key] for key in ("c_max", "window_us", "tau_us")},
        "versions": _versions(), "colab_versions": run["versions"],
        "run_metadata": {key: run[key] for key in ("run_signature", "manifest_sha256", "validation_examples")},
        "state_dict_tensor_count": len(actual), "state_dict_dtypes": sorted({str(value.dtype) for value in actual.values()}),
        "strict_state_dict_loaded": True,
    }


def verify_manifest_inputs(rows, data_root, file_inventory):
    """Hash the unique event, map and annotation files named by selected rows."""
    data_root = Path(data_root).resolve(strict=True)
    entries = {entry["path"]: entry for entry in file_inventory["files"]}
    if len(entries) != len(file_inventory["files"]):
        raise ValueError("Duplicate file inventory paths")
    files = {Path(row[key]).resolve(strict=True) for row in rows
             for key in ("event_path", "rectify_map_path", "annotation_path")}
    verified_bytes = 0
    for path in sorted(files):
        relative = path.relative_to(data_root).as_posix()
        if safe_destination(data_root, relative) != path or relative not in entries:
            raise ValueError(f"Selected input is missing from the file inventory: {relative}")
        entry = entries[relative]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Selected input differs from the file inventory: {relative}")
        verified_bytes += entry["bytes"]
    return {"files": len(files), "verified_bytes": verified_bytes,
            "file_manifest_sha256": sha256(json.dumps(file_inventory, sort_keys=True).encode()).hexdigest(),
            "source_manifest_sha256": file_inventory["source_manifest_sha256"]}


def _progress(loader):
    for i, batch in enumerate(loader, start=1):
        yield batch
        if i % 50 == 0 or i == len(loader):
            print(f"Validation {i}/{len(loader)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4_final_evaluation.json")
    parser.add_argument("--model", required=True, choices=tuple(PREDICTION_FILES),
                        help="Selected model identifier in config.detectors")
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "deliverables/ssdlite_colab/data_files_manifest.json")
    parser.add_argument("--output", type=Path, help="New cache file; default is selected per model")
    args = parser.parse_args(argv)
    args.output = prediction_output_path(ROOT, args.model, args.output)
    selection = json.loads(args.config.read_bytes())
    matches = [item for item in selection["detectors"] if item["model"] == args.model]
    if len(matches) != 1:
        raise ValueError("The requested model must occur once in the selected detector configuration")
    descriptor = matches[0]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, provenance = load_selected_model(ROOT, args.archive, descriptor)
    settings = provenance["settings"]
    config = json.loads((ROOT / "configs/phase4_detection.json").read_bytes())
    dataset = ModFrameDataset(ROOT / config["manifest"], "validation", settings["c_max"],
                              window_us=settings["window_us"], tau_us=settings["tau_us"], require_rgb=False)
    if (len(dataset) != provenance["run_metadata"]["validation_examples"] or len(dataset) != 937
            or {row["sequence"] for row in dataset.rows} != {"zurich_city_00_a"}):
        raise ValueError("Expected the original 937 validation examples of zurich_city_00_a")
    inventory = json.loads(args.inventory.read_bytes())
    if inventory["source_manifest_sha256"] != dataset.provenance["manifest_sha256"]:
        raise ValueError("Source manifest differs from the Colab file inventory")
    verified = verify_manifest_inputs(dataset.rows, config["dataset_root"], inventory)
    preflight_path = ROOT / "results/metrics" / descriptor["run"] / "gpu_preflight_from_user_message.json"
    preflight = json.loads(preflight_path.read_bytes())
    if (verified["file_manifest_sha256"] != preflight["staging"]["file_manifest_sha256"]
            or preflight["manifest_sha256"] != provenance["run_metadata"]["manifest_sha256"]):
        raise ValueError("Validation inputs differ from the recorded Colab preflight")
    print(f"Verified {verified['files']} validation inputs against the Colab inventory", flush=True)

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    start = perf_counter()
    predictions, targets = predict_batches(model, _progress(loader), "cpu")
    predictions, removed = _drop_zero_area_predictions(predictions)
    result = {**provenance,
        "source_status": "DSEC_MOD_REAL_VALIDATION_CPU_INFERENCE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": dataset.provenance["manifest_sha256"],
        "sequence": "zurich_city_00_a", "validation_examples": len(dataset),
        "verified_input_files": verified["files"], "colab_data_inventory_sha256": verified["file_manifest_sha256"],
        "selected_operational_score_threshold": descriptor["score_threshold"],
        "device": "cpu", "batch_size": 1, "torch_num_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(), "python": sys.version.split()[0],
        "platform": platform.platform(), "script_sha256": sha256_file(__file__),
        "prediction_wall_seconds_including_input_loading": perf_counter() - start,
        "zero_area_predictions_removed": removed, "optimizer_updates": 0, "test_evaluation": "NOT_RUN",
        "predictions": [{key: pred[key].tolist() for key in ("boxes", "scores", "labels")} for pred in predictions],
        "samples": [{**{key: row[key] for key in ("sequence", "annotation_index", "t_end_us")},
                     "boxes": target["boxes"].tolist(), "labels": target["labels"].tolist()}
                    for row, target in zip(dataset.rows, targets, strict=True)],
    }
    publish_predictions(args.output, result)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
