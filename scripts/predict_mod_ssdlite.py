"""Replay the verified Colab SSDLite checkpoint on the MOD validation sequence."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader

from colab_setup import sha256_file
from train_detection import _drop_zero_area_predictions, _versions

from pfe_events.detection_data import collate_fn
from pfe_events.detection_models import build_detector, detector_info
from pfe_events.detection_training import predict_batches
from pfe_events.mod_data import ModFrameDataset
from predict_mod_detector import prediction_output_path, publish_predictions


ROOT = Path(__file__).resolve().parents[1]
RUN = "ssdlite_seed42_lr0p005_trial01"
SEQUENCE = "zurich_city_00_a"
ARCHIVE_SHA256 = "08c12074090e3b2ff7c82883609285c7ec668ee77abdf8a99fbe8d70b51fc486"
CHECKPOINT_SHA256 = "ab101a1150261ddeff15267f9e0c0778fffcac9f53b37c24343448eb29787d8f"


def _verified_run(archive_path):
    if sha256_file(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Archive SHA-256 differs from the verified Colab export")
    prefix = f"outputs/{RUN}"
    with ZipFile(archive_path) as archive:
        weights = archive.read(f"{prefix}/best.pt")
        run = json.loads(archive.read(f"{prefix}/run_metadata.json"))
        preflight = json.loads(archive.read(f"outputs/{RUN}_gpu_preflight.json"))
    if sha256(weights).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("best.pt SHA-256 differs from the verified checkpoint")
    checkpoint = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    settings = run["settings"]
    if (checkpoint["format_version"] != 1 or checkpoint["run_signature"] != run["run_signature"]
            or checkpoint["settings"] != settings or checkpoint["completed_epoch"] != 5
            or settings["model"] != "ssdlite320" or run["manifest_sha256"] != preflight["manifest_sha256"]):
        raise ValueError("Checkpoint, training settings and preflight are inconsistent")
    return checkpoint, run, preflight


def _verify_validation_inputs(dataset, data_root, inventory_path, preflight):
    inventory = json.loads(inventory_path.read_bytes())
    digest = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    if digest != preflight["staging"]["file_manifest_sha256"]:
        raise ValueError("Data inventory SHA-256 differs from the Colab preflight")
    if inventory["source_manifest_sha256"] != dataset.provenance["manifest_sha256"]:
        raise ValueError("Local source manifest differs from the Colab inventory")
    files = {Path(row[key]).resolve() for row in dataset.rows
             for key in ("event_path", "rectify_map_path", "annotation_path")}
    entries = {entry["path"]: entry for entry in inventory["files"]}
    for path in sorted(files):
        relative = path.relative_to(data_root).as_posix()
        entry = entries[relative]
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Validation input differs from Colab: {relative}")
    return len(files), digest


def _progress(loader):
    for i, batch in enumerate(loader, start=1):
        yield batch
        if i % 50 == 0 or i == len(loader):
            print(f"Validation {i}/{len(loader)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "deliverables/ssdlite_colab/data_files_manifest.json")
    parser.add_argument("--output", type=Path, help="New cache file; defaults to ssdlite_predictions.json")
    args = parser.parse_args(argv)
    args.output = prediction_output_path(ROOT, "ssdlite320", args.output)

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checkpoint, run, preflight = _verified_run(args.archive)
    settings = run["settings"]
    config = json.loads((ROOT / "configs/phase4_detection.json").read_bytes())
    dataset = ModFrameDataset(ROOT / config["manifest"], "validation", settings["c_max"],
                              window_us=settings["window_us"], tau_us=settings["tau_us"], require_rgb=False)
    if (len(dataset) != run["validation_examples"] or len(dataset) != 937
            or {row["sequence"] for row in dataset.rows} != {SEQUENCE}):
        raise ValueError("Expected the original 937 validation examples of zurich_city_00_a")
    files, inventory_sha = _verify_validation_inputs(
        dataset, Path(config["dataset_root"]).resolve(strict=True), args.inventory, preflight)
    print(f"Verified {files} validation inputs against the Colab inventory", flush=True)

    profile = json.loads((ROOT / "results/reports/phase4_pretrained_model_checks.json").read_bytes())
    backbone = ROOT / profile["backbone"]["cache_file"]
    if sha256_file(backbone) != profile["backbone"]["sha256"]:
        raise ValueError("Local ImageNet backbone cache checksum mismatch")
    torch.hub.set_dir(str(backbone.parent.parent))
    model = build_detector(settings["model"], pretrained_backbone=True,
                           trainable_backbone_layers=settings["trainable_backbone_layers"],
                           score_thresh=settings["ap_score_threshold"])
    info = detector_info(model)
    for key in ("name", "num_classes", "num_parameters", "transform", "postprocess"):
        if info[key] != run["model"][key]:
            raise ValueError(f"CPU architecture differs from Colab for {key}")
    model.load_state_dict(checkpoint["model_state"], strict=True)

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    start = perf_counter()
    predictions, targets = predict_batches(model, _progress(loader), "cpu")
    predictions, removed = _drop_zero_area_predictions(predictions)
    result = {
        "source_status": "DSEC_MOD_REAL_VALIDATION_CPU_INFERENCE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": dataset.provenance["manifest_sha256"],
        "sequence": SEQUENCE,
        "validation_examples": len(dataset),
        "verified_input_files": files,
        "colab_data_inventory_sha256": inventory_sha,
        "checkpoint": {"archive": args.archive.name, "archive_sha256": ARCHIVE_SHA256,
                       "member": f"outputs/{RUN}/best.pt", "sha256": CHECKPOINT_SHA256,
                       "epoch": checkpoint["completed_epoch"], "run_signature": run["run_signature"],
                       "colab_manifest_sha256": run["manifest_sha256"],
                       "colab_validation_AP50": checkpoint["best_ap50"]},
        "event_representation": {key: settings[key] for key in ("c_max", "window_us", "tau_us")},
        "model": info,
        "device": "cpu",
        "batch_size": 1,
        "torch_num_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": _versions(),
        "colab_versions": run["versions"],
        "prediction_wall_seconds_including_input_loading": perf_counter() - start,
        "zero_area_predictions_removed": removed,
        "optimizer_updates": 0,
        "test_evaluation": "NOT_RUN",
        "predictions": [{key: pred[key].tolist() for key in ("boxes", "scores", "labels")}
                        for pred in predictions],
        "samples": [{**{key: row[key] for key in ("sequence", "annotation_index", "t_end_us")},
                     "boxes": target["boxes"].tolist(), "labels": target["labels"].tolist()}
                    for row, target in zip(dataset.rows, targets, strict=True)],
    }
    publish_predictions(args.output, result)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
