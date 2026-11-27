"""Audit an interrupted reference checkpoint; never train or label it complete."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
import torch

from audit_controlled_results import import_archive
import evaluate_controlled_validation as evaluation
from verify_extension_results import check_event_counts, csv_rows

ROOT = evaluation.ROOT


def validate_partial(run):
    """Keep the complete-run guard intact and inspect only committed state."""
    run = Path(run)
    try:
        evaluation.validate_run(run, ROOT / "configs/controlled_detection_trials.json")
    except ValueError as error:
        if str(error) != "Evaluate only a completed run at its declared epoch budget.":
            raise
    else:
        raise ValueError("This auditor requires an incomplete run.")
    metadata = json.loads((run / "run_metadata.json").read_bytes())
    settings = metadata["settings"]
    if metadata["trial_id"] != "faster_reference":
        raise ValueError("Expected the declared native Faster reference trial.")
    last = evaluation.history.load_resume(run / "last.pt", metadata["run_signature"])
    if (not 1 <= last["completed_epoch"] < settings["epochs"]
            or last["settings"] != settings or last.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Partial checkpoint settings, split or committed budget differ.")
    best = evaluation.history._require_matching_best(run / "best.pt", last)
    if best.get("settings") != settings or best.get("test_evaluation") != "NOT_RUN":
        raise ValueError("Partial best checkpoint settings differ.")
    rows = csv_rows(run / "epochs.csv")
    if rows != [{k: str(v) for k, v in row.items()} for row in last["history"]]:
        raise ValueError("Epoch CSV differs from committed checkpoint history.")
    rng = last["rng_state"]
    random.Random().setstate(rng["python"])
    state = rng["numpy"]
    np.random.RandomState().set_state((state["name"], state["keys"].numpy().astype(np.uint32),
                                     state["position"], state["has_gauss"], state["cached_gaussian"]))
    for key in ("torch_cpu", "train_loader"):
        torch.Generator(device="cpu").set_state(rng[key])
    cuda_count = metadata["sessions"][-1]["hardware"]["cuda_device_count"]
    if len(rng["torch_cuda"]) != cuda_count or any(
        t.dtype != torch.uint8 or t.ndim != 1 or t.numel() == 0 for t in rng["torch_cuda"]
    ):
        raise ValueError("CUDA RNG state count or tensor format differs.")
    optimizer = last["optimizer_state"]
    if not optimizer["state"] or len(optimizer["param_groups"]) != 1:
        raise ValueError("Missing SGD state for the committed optimizer.")
    group = optimizer["param_groups"][0]
    if any(group[k] != settings[k] for k in ("lr", "momentum", "weight_decay")):
        raise ValueError("SGD settings differ from the signed trial.")
    return metadata, last, best, rows


def audit(archive_path, import_dir, output_dir):
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("Choose a new partial audit directory.")
    run = import_archive(archive_path, import_dir)
    metadata, last, best, rows = validate_partial(run)
    progress = json.loads((run / "progress.json").read_bytes())
    if (progress["completed_epochs"] != last["completed_epoch"] or progress["trial"] != metadata["trial_id"]
            or progress["epochs"] != metadata["settings"]["epochs"] or progress["best_AP50"] != last["best_ap50"]
            or progress["test_evaluation"] != "NOT_RUN"):
        raise ValueError("Progress snapshot differs from the committed checkpoint.")
    portable = evaluation.controlled.approved_asset("portable_manifest.json")
    config = json.loads((run / "run_config.json").read_bytes())
    evaluation.validation_manifest(None, metadata, config, Path("D:/datasets"))
    counts = {}
    for path in sorted(run.glob("event_counts_session_*.csv")):
        counts[path.name] = {"populations": check_event_counts(csv_rows(path), portable["rows"]),
                             "sha256": evaluation.digest(path)}
    if not counts:
        raise ValueError("No observed event counts supplied.")
    model, _ = evaluation.load_variant_model(metadata, best, ROOT / ".venv/torch_cache/hub", torch.device("cpu"))
    del model
    small_dir = ROOT / "results/imported/small_anchors_20261117/controlled_faster_small_anchors_v1"
    small_meta = json.loads((small_dir / "run_metadata.json").read_bytes())
    for key in ("versions", "code_sha256", "registry_sha256", "upstream_manifest_sha256", "manifest_sha256",
                "embedded_asset_sha256", "backbone"):
        if metadata[key] != small_meta[key]:
            raise ValueError(f"Matched-epoch comparison differs in {key}.")
    removed = {"variant", "changed_factor", "reference_trial"}
    if {k: v for k, v in metadata["settings"].items() if k not in removed} != {
        k: v for k, v in small_meta["settings"].items() if k not in removed
    }:
        raise ValueError("Reference and candidate differ in other declared trial settings.")
    gpu_names = lambda value: sorted({s["hardware"]["gpu_name"] for s in value["sessions"]})
    if gpu_names(metadata) != gpu_names(small_meta):
        raise ValueError("Reference and candidate training GPU names differ.")
    small_rows = {int(r["epoch"]): r for r in csv_rows(small_dir / "epochs.csv")}
    matched = [{"epoch": int(row["epoch"]), "reference_AP50": float(row["validation_AP50"]),
                "small_anchors_AP50": float(small_rows[int(row["epoch"])]["validation_AP50"]),
                "small_minus_reference_percentage_points": 100 * (
                    float(small_rows[int(row["epoch"])]["validation_AP50"]) - float(row["validation_AP50"]))}
               for row in rows]
    output.mkdir(parents=True)
    with (output / "matched_epochs.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matched[0]))
        writer.writeheader(); writer.writerows(matched)
    report = {"status": "PASS_PARTIAL_REFERENCE_CHECKPOINT_AUDIT", "created_utc": datetime.now(timezone.utc).isoformat(),
              "archive_sha256": evaluation.digest(archive_path), "archive_path": str(Path(archive_path).resolve()),
              "CRC": "PASS", "imported_run": str(run.resolve()), "run_signature": metadata["run_signature"],
              "committed_epochs": last["completed_epoch"], "planned_epochs": metadata["settings"]["epochs"],
              "next_resume_epoch": last["completed_epoch"] + 1,
              "epochs_remaining": metadata["settings"]["epochs"] - last["completed_epoch"],
              "partial_selected_epoch": best["completed_epoch"], "partial_best_AP50": last["best_ap50"],
              "interruption_reason": "USER_REPORTED_COLAB_FREE_GPU_LIMIT",
              "original_progress_snapshot": progress, "progress_snapshot_is_not_a_live_process_check": True,
              "optimizer_state_present": True, "CPU_and_loader_RNG_states_validated": True,
              "CUDA_RNG_state_count_and_format_validated": len(last["rng_state"]["torch_cuda"]),
              "strict_native_model_tensor_load": "PASS_CPU_NO_FORWARD", "source_signature_and_six_hashes": "PASS",
              "event_counts": counts, "matched_epoch_history_comparison": matched,
              "complete_five_epoch_comparison": False, "full_validation_evaluator_correctly_rejects_partial_run": True,
              "resume_conditions": ["Same trial, output path, code, source versions, config, manifest and checkpoint3 SHA.",
                                    "Fresh CUDA preflight; compatible CUDA device count; original Tesla T4 for comparability.",
                                    "Resume last.pt at the start of the next committed epoch; unfinished work is recomputed."],
              "training_executed": False, "detector_forward_executed": False, "official_test_evaluated": False,
              "file_sha256": {p.name: evaluation.digest(p) for p in sorted(run.iterdir()) if p.is_file()},
              "source_sha256": {"scripts/audit_partial_reference.py": evaluation.digest(__file__),
                                "scripts/evaluate_controlled_validation.py": evaluation.digest(ROOT / "scripts/evaluate_controlled_validation.py")},
              "comparison_csv_sha256": evaluation.digest(output / "matched_epochs.csv")}
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "committed_epochs", "next_resume_epoch", "partial_best_AP50")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--import-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    audit(args.archive, args.import_dir, args.output_dir)
