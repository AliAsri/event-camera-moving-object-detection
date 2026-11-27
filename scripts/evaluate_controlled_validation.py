"""Evaluate completed controlled trials or Faster extension15 on validation only."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
import tempfile

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_controlled_detection as controlled
import train_detection as history
from colab_setup import safe_destination
from predict_mod_detector import verify_manifest_inputs
from pfe_events.detection_data import collate_fn
from pfe_events.detection_metrics import evaluate_detection
from pfe_events.detection_models import detector_info
from pfe_events.detection_training import predict_batches
from pfe_events.mod_data import ModFrameDataset

PAYLOAD_KEYS = ("trial_id", "settings", "registry_sha256", "config_sha256", "manifest_sha256",
                "upstream_manifest_sha256", "embedded_asset_sha256", "backbone", "checkpoint3_sha256",
                "versions", "code_sha256")
TRAIN_CODE = ("scripts/train_controlled_detection.py", "scripts/train_detection.py",
              "src/pfe_events/detection_models.py", "src/pfe_events/mod_data.py",
              "src/pfe_events/io.py", "src/pfe_events/detection_training.py")
EXPECTED_VALIDATION = 937
SIGNED_SOURCE_SNAPSHOTS = (ROOT / "results/provenance/signed_training_sources_20261115",
                           ROOT / "results/provenance/signed_training_sources_20261119")


def recorded_source_available(name, expected, root=None):
    """True if the signed bytes exist locally or in a frozen snapshot of signed sources."""
    root = ROOT if root is None else Path(root)
    snapshots = [root / s.relative_to(ROOT) for s in SIGNED_SOURCE_SNAPSHOTS]
    return any((base / name).is_file() and digest(base / name) == expected for base in (root, *snapshots))


def recorded_source_digests(recorded, root=None):
    """Return the recorded digests when every file is available, else the current local digests."""
    root = ROOT if root is None else Path(root)
    if set(recorded) == set(TRAIN_CODE) and all(recorded_source_available(n, h, root) for n, h in recorded.items()):
        return dict(recorded)
    return {name: digest(root / name) for name in TRAIN_CODE}


SEQUENCE = "zurich_city_00_a"
PROTOCOL = {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253., 918.],
            "image_size": [480, 640], "matching": "greedy_descending_IoU", "AP50": "COCOeval_101_max100"}
EXTENSION_SOURCE = {
    "source_run": "fasterrcnn_seed42_lr0p001_trial02",
    "source_run_signature": "93a8e4c6d4f66d45eea0b5416bab3cc6af1dfba7d965e88f56130878226cfdf2",
    "source_last_sha256": "3487ae66541cafb36c3c3f483a4320f60c33670ef9305a2a553f1bebe2567186",
    "source_best_sha256": "95dc439c2bdd5698d2f4408b766bea43195d282e122cf1b68ba0a405950256f7",
}


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def run_kind(metadata):
    if metadata.get("source_status") == "REAL_CONTROLLED_DSEC_MOD_TRAINING":
        return "CONTROLLED_TRIAL"
    if metadata.get("source_status") == "DSEC_MOD_REAL_TRAINING" and metadata.get("extension_lineage"):
        return "FASTER_EXTENSION15"
    raise ValueError("Only controlled trials or the signed Faster 5-to-15 extension are accepted.")


def extension_settings(config, metadata):
    expected = {"model": controlled.FASTER, "epochs": 15, "lr": .001, "seed": 42, "batch_size": 2,
                "drop_last": True, "optimizer": "SGD", "momentum": .9, "weight_decay": .0005,
                "c_max": 12., "window_us": 10000, "tau_us": 10000., "ap_score_threshold": .001,
                "trainable_backbone_layers": 3, "test_evaluation": "NOT_RUN"}
    lineage = metadata["extension_lineage"]
    source = lineage.get("source_file_sha256", {})
    plan = config.get("training_extension", {})
    model = config.get("models", {}).get(controlled.FASTER, {})
    representation = config.get("event_representation", {})
    planned = config.get("planned_training", {})
    evaluation = config.get("evaluation", {})
    if (metadata.get("settings") != expected
            or any(lineage.get(k) != EXTENSION_SOURCE[k] for k in ("source_run", "source_run_signature"))
            or source.get("last.pt") != EXTENSION_SOURCE["source_last_sha256"]
            or source.get("best.pt") != EXTENSION_SOURCE["source_best_sha256"]
            or lineage.get("source_completed_epoch") != 5 or lineage.get("source_best_epoch") != 5
            or lineage.get("total_epochs") != 15 or lineage.get("authorized_by") != "student"
            or not lineage.get("client_date")
            or plan.get("source_last_sha256") != source.get("last.pt")
            or plan.get("source_best_sha256") != source.get("best.pt")
            or plan.get("source_run") != EXTENSION_SOURCE["source_run"]
            or plan.get("source_epochs") != 5 or plan.get("total_epochs") != 15
            or plan.get("model") != controlled.FASTER or plan.get("learning_rate") != .001
            or plan.get("authorized_by") != "student" or not plan.get("client_date")
            or config.get("seed") != 42 or config.get("image_size") != [480, 640]
            or config.get("label_mapping") != {"0": "background", "1": "moving_object"}
            or any(representation.get(k) != expected[k] for k in ("c_max", "window_us", "tau_us"))
            or representation.get("channels") != ["positive_count", "negative_count", "time_surface"]
            or any(planned.get(k) != v for k, v in {"epochs": 5, "batch_size": 2, "drop_last": True,
                "optimizer": "SGD", "momentum": .9, "weight_decay": .0005, "augmentation": "none",
                "checkpoint_selection": "validation_AP50"}.items())
            or evaluation.get("ap_score_threshold") != .001 or evaluation.get("iou_threshold") != .5
            or evaluation.get("box_size_bins", {}).get("train_area_tertiles_px2") != [253., 918.]
            or model.get("min_size") != 480 or model.get("max_size") != 640 or model.get("num_classes") != 2
            or model.get("planned_trainable_backbone_layers") != 3
            or model.get("planned_backbone_weights") != "MobileNet_V3_Large_Weights.DEFAULT"
            or model.get("ap_score_threshold") != .001):
        raise ValueError("Extension settings, frozen parent lineage or native geometry differ.")
    return expected


def validate_run(run_dir, registry):
    """Validate the committed last/best pair, its science and original source bytes."""
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "run_metadata.json").read_bytes())
    kind = run_kind(metadata)
    if metadata.get("test_evaluation") != "NOT_RUN":
        raise ValueError("Official-test evaluation is not supported by this validation tool.")
    keys = PAYLOAD_KEYS if kind == "CONTROLLED_TRIAL" else ("settings", "config_sha256", "manifest_sha256", "versions")
    payload = {key: metadata[key] for key in keys}
    signature = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if signature != metadata.get("run_signature"):
        raise ValueError("Run metadata signature is inconsistent.")
    config_path = run_dir / "run_config.json"
    if digest(config_path) != payload["config_sha256"]:
        raise ValueError("Run configuration bytes differ from its signature.")
    config = json.loads(config_path.read_bytes())
    if kind == "CONTROLLED_TRIAL":
        trial, registry_sha = controlled.load_trial(registry, payload["trial_id"])
        if (payload["settings"] != trial or payload["registry_sha256"] != registry_sha
                or payload["upstream_manifest_sha256"] != controlled.UPSTREAM_MANIFEST_SHA256
                or payload["embedded_asset_sha256"] != controlled.EMBEDDED_SHA256):
            raise ValueError("Controlled trial, registry or canonical input provenance differs.")
        if set(payload["code_sha256"]) != set(TRAIN_CODE):
            raise ValueError("The recorded training source inventory is incomplete.")
        for name, expected in payload["code_sha256"].items():
            if not recorded_source_available(name, expected):
                raise ValueError(f"Use the original recorded training source version: {name}")
        weights = controlled.approved_asset("weights_info.json")
        expected_backbone = {"filename": Path(weights["cache_file"]).name, "sha256": weights["sha256"]}
        if payload["backbone"] != expected_backbone:
            raise ValueError("The run does not use the canonical ImageNet backbone.")
    else:
        trial = extension_settings(config, metadata)
    last = history.load_resume(run_dir / "last.pt", signature)
    if (last.get("settings") != trial or last.get("test_evaluation") != "NOT_RUN"
            or last["completed_epoch"] != trial["epochs"]):
        raise ValueError("Evaluate only a completed run at its declared epoch budget.")
    best = history._require_matching_best(run_dir / "best.pt", last)
    if best.get("settings") != trial or best.get("test_evaluation") != "NOT_RUN":
        raise ValueError("Selected best checkpoint settings or split differ.")
    if kind == "FASTER_EXTENSION15" and any(
            state.get("extension_lineage") != metadata["extension_lineage"]
            or state.get("inherited_through_epoch") != 5 for state in (last, best)):
        raise ValueError("Extension checkpoint lineage differs from its metadata.")
    with (run_dir / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if rows != [{key: str(value) for key, value in row.items()} for row in last["history"]]:
        raise ValueError("epochs.csv differs from committed history; resume the original runner to repair it.")
    return metadata, config, best


def validation_manifest(source_path, metadata, config, data_root):
    """Bind the original manifest, then rebase only its pinned portable paths for replay."""
    portable = controlled.approved_asset("portable_manifest.json")
    if portable["upstream_manifest_sha256"] != controlled.UPSTREAM_MANIFEST_SHA256:
        raise ValueError("Portable input ancestry differs.")
    base = config["dataset_root"]
    source_root = PureWindowsPath(base) if PureWindowsPath(base).drive else PurePosixPath(base)
    path_keys = ("annotation_path", "event_path", "rectify_map_path", "rgb_path")
    expected = []
    for row in portable["rows"]:
        original = dict(row)
        for key in path_keys:
            original[key] = str(source_root / PurePosixPath(row[key]))
        expected.append(original)
    canonical = {**portable, "path_style": "absolute_runtime_paths", "rows": expected}
    raw = Path(source_path).read_bytes() if source_path is not None else (json.dumps(canonical, indent=1)+"\n").encode()
    if sha256(raw).hexdigest() != metadata["manifest_sha256"]:
        raise ValueError("Supply the exact original runtime manifest; canonical reconstruction does not match its recorded SHA.")
    manifest = json.loads(raw)
    if manifest != canonical or any(row["split"] not in ("train", "validation") for row in manifest["rows"]):
        raise ValueError("Runtime manifest must exactly match the canonical train/validation population.")
    selected = []
    for row in portable["rows"]:
        if row["split"] != "validation":
            continue
        local = dict(row)
        for key in path_keys:
            local[key] = str(safe_destination(data_root, row[key]))
        selected.append(local)
    if len(selected) != EXPECTED_VALIDATION or {row["sequence"] for row in selected} != {SEQUENCE}:
        raise ValueError("Expected the complete 937-image validation sequence.")
    return {**portable, "path_style": "absolute_validation_evaluation_paths",
            "partition_counts": {"validation": len(selected)}, "rows": selected}, selected


def load_variant_model(metadata, checkpoint, backbone_cache, device):
    """Reconstruct the recorded native architecture before loading learned tensors."""
    config = {"backbone_cache": str(backbone_cache)}
    observed_backbone = controlled.backbone_provenance(config)
    kind = run_kind(metadata)
    if kind == "CONTROLLED_TRIAL" and observed_backbone != metadata["backbone"]:
        raise ValueError("Evaluation backbone cache differs from the training provenance.")
    torch.hub.set_dir(str(backbone_cache))
    model = (controlled.build_trial_model(metadata["settings"]) if kind == "CONTROLLED_TRIAL" else
             history.build_detector(controlled.FASTER, pretrained_backbone=True,
                                    trainable_backbone_layers=3, score_thresh=.001))
    actual = detector_info(model)
    if actual != metadata["model"]:
        raise ValueError("Native model, anchors or transform differ from the recorded controlled variant.")
    expected, state = model.state_dict(), checkpoint["model_state"]
    if expected.keys() != state.keys() or any(
            not isinstance(state[key], torch.Tensor) or state[key].shape != value.shape or state[key].dtype != value.dtype
            for key, value in expected.items()):
        raise ValueError("Checkpoint tensor names, shapes or dtypes differ from the variant.")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), actual


def evaluate_records(predictions, targets, rows, model_name):
    if len(predictions) != len(targets) or len(rows) != EXPECTED_VALIDATION or len(targets) != len(rows):
        raise ValueError("Validation outputs must retain every ordered input sample.")
    identities = [(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in rows]
    if (any(r["split"] != "validation" for r in rows) or len(set(identities)) != len(rows)
            or {r["sequence"] for r in rows} != {SEQUENCE}):
        raise ValueError("Only unique validation identities are accepted.")
    threshold = .5 if model_name == controlled.FASTER else .2
    if model_name not in (controlled.FASTER, "ssdlite320"):
        raise ValueError("Unsupported controlled detector.")
    metrics = evaluate_detection(predictions, targets, score_threshold=threshold,
                                iou_threshold=.5, ap_score_threshold=.001,
                                area_thresholds=(253., 918.), image_size=(480, 640))
    return metrics, {**PROTOCOL, "score_threshold": threshold}, identities


def run(args):
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError("Choose a new validation output directory.")
    metadata, config, best = validate_run(args.run_dir, args.registry)
    kind = run_kind(metadata)
    trial_id = metadata.get("trial_id", "faster_extension15")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("Choose an available explicit CPU/CUDA device; no fallback is used.")
    data_root = Path(args.data_root or config["dataset_root"]).resolve(strict=True)
    replay, rows = validation_manifest(args.manifest, metadata, config, data_root)
    inventory = controlled.approved_asset("data_files_manifest.json")
    verified = verify_manifest_inputs(rows, data_root, inventory)
    cache = Path(args.backbone_cache or config["backbone_cache"]).resolve(strict=True)
    model, info = load_variant_model(metadata, best, cache, device)
    with tempfile.TemporaryDirectory(prefix="controlled-validation-") as temporary:
        manifest_path = Path(temporary) / "manifest.json"
        manifest_path.write_text(json.dumps(replay, indent=1)+"\n", encoding="utf-8")
        with ModFrameDataset(manifest_path, "validation", c_max=12, window_us=10000,
                             tau_us=10000, require_rgb=False, include_event_metadata=True) as dataset:
            if dataset.rows != rows:
                raise ValueError("Dataset changed the canonical validation order.")
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
            predictions, targets = predict_batches(model, loader, device)
    predictions, removed = history._drop_zero_area_predictions(predictions)
    metrics, protocol, identities = evaluate_records(predictions, targets, rows, metadata["settings"]["model"])
    samples = [{**{k: row[k] for k in ("sequence", "annotation_index", "t_end_us")}, "split": "validation",
                "boxes": target["boxes"].tolist(), "labels": target["labels"].tolist(),
                "raw_event_count": int(target["raw_event_count"]),
                "rectified_event_count": int(target["rectified_event_count"])}
               for row, target in zip(rows, targets, strict=True)]
    cache_record = {"source_status": "REAL_CONTROLLED_DSEC_MOD_VALIDATION" if kind == "CONTROLLED_TRIAL" else "REAL_FASTER_EXTENSION_VALIDATION", "split": "validation",
                    "trial_id": trial_id, "source_kind": kind, "run_signature": metadata["run_signature"],
                    "model": info, "settings": metadata["settings"], "checkpoint_sha256": digest(Path(args.run_dir)/"best.pt"),
                    "selected_epoch": best["completed_epoch"], "source_manifest_sha256": metadata["manifest_sha256"],
                    "upstream_manifest_sha256": controlled.UPSTREAM_MANIFEST_SHA256,
                    "predictions": [{k: p[k].tolist() for k in ("boxes", "scores", "labels")} for p in predictions],
                    "samples": samples, "official_test_evaluated": False}
    report = {"status": "COMPLETE_CONTROLLED_VALIDATION" if kind == "CONTROLLED_TRIAL" else "COMPLETE_EXTENSION_VALIDATION", "created_utc": history._utc(),
              "scope": "Posthoc validation only; native model variant preserved, no official-test access.",
              "trial_id": trial_id, "source_kind": kind, "settings": metadata["settings"],
              "run_signature": metadata["run_signature"], "selected_epoch": best["completed_epoch"],
              "selected_validation_AP50_recorded": best["best_ap50"],
              "training_versions": metadata["versions"], "evaluation_versions": history._versions(),
              "training_code_sha256": metadata.get("code_sha256"), "registry_sha256": metadata.get("registry_sha256"),
              "training_source_code_binding": "VERIFIED_RECORDED_SHA256" if kind == "CONTROLLED_TRIAL" else "SIX_FILE_INVENTORY_NOT_RECORDED_BY_EXTENSION_RUNNER",
              "training_runner_sha256_recorded": metadata.get("script_sha256"),
              "training_runner_sha256_signature_binding": "NOT_INCLUDED_IN_LEGACY_SIGNATURE" if kind == "FASTER_EXTENSION15" else "INCLUDED_IN_SIX_FILE_SIGNATURE_INVENTORY",
              "backbone": controlled.backbone_provenance({"backbone_cache": str(cache)}),
              "training_backbone_sha256_binding": "VERIFIED_RECORDED_SHA256" if kind == "CONTROLLED_TRIAL" else "NOT_RECORDED_CANONICAL_EVALUATION_BACKBONE_VERIFIED",
              "extension_lineage": metadata.get("extension_lineage"),
              "upstream_manifest_sha256": controlled.UPSTREAM_MANIFEST_SHA256,
              "runtime_manifest_source": "SUPPLIED_EXACT_BYTES" if args.manifest is not None else "EXACT_SHA_VERIFIED_CANONICAL_RECONSTRUCTION",
              "validation_identity_sha256": sha256(json.dumps(identities).encode()).hexdigest(),
              "validation_examples": len(rows), "protocol": protocol, "metrics": metrics,
              "by_sequence": {SEQUENCE: metrics}, "verified_inputs": verified,
              "model": info, "evaluation_device": str(device), "zero_area_predictions_removed": removed,
              "training_gpu_names": sorted({s.get("hardware", {}).get("gpu_name") or "NOT_RECORDED" for s in metadata.get("sessions", [])}),
              "source_sha256": {name: digest(Path(args.run_dir)/name) for name in ("run_metadata.json", "run_config.json", "last.pt", "best.pt", "epochs.csv")},
              "evaluation_script_sha256": digest(__file__), "evaluation_optimizer_updates": 0,
              "new_training": False, "official_test_evaluated": False}
    output.mkdir(parents=True, exist_ok=False)
    history.atomic_json(output / "predictions.json", cache_record)
    report["predictions_sha256"] = digest(output / "predictions.json")
    flat = {k: metrics[k] for k in ("TP", "FP", "FN", "precision", "recall", "F1", "mean_iou", "AP50")}
    for label, values in metrics["by_area"].items():
        flat.update({f"{label}_{k}": values[k] for k in ("gt_count", "TP", "recall", "AP50")})
    with (output/"metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sequence", *flat])
        writer.writeheader()
        writer.writerow({"sequence": "ALL", **flat})
        writer.writerow({"sequence": SEQUENCE, **flat})
    report["metrics_csv_sha256"] = digest(output/"metrics.csv")
    history.atomic_json(output / "report.json", report)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Optional original runtime manifest; otherwise reconstruct and require its exact recorded SHA")
    parser.add_argument("--registry", type=Path, default=ROOT/"configs/controlled_detection_trials.json")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--backbone-cache", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    result = run(build_parser().parse_args())
    print(json.dumps({"status": result["status"], "trial": result["trial_id"], "metrics": result["metrics"]}))
