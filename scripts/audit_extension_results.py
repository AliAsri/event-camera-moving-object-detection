"""Import a completed extension archive and audit it without detector inference."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import stat
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from colab_setup import safe_destination
from evaluate_controlled_validation import ROOT, digest, validate_run

RUN = "fasterrcnn_seed42_lr0p001_extension15"
FILES = {".gitignore", "epochs.csv", "run_config.json", "progress.json", "run_metadata.json",
         "event_counts_session_01.csv", "event_counts_session_02.csv", "last.pt", "best.pt"}


def import_archive(archive_path, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new import directory; prior run files are preserved.")
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        expected = {f"{RUN}/{name}" for name in FILES}
        if len(names) != len(expected) or set(names) != expected or archive.testzip() is not None:
            raise ValueError("Unexpected extension ZIP members or invalid CRC.")
        members = []
        for item in archive.infolist():
            target = safe_destination(destination, item.orig_filename)
            if item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Only regular run files are accepted.")
            members.append((item, target))
        needed = sum(i.file_size for i, _ in members)
        if needed > 1024**3 or shutil.disk_usage(destination.parent).free < needed + 2 * 1024**3:
            raise ValueError("Insufficient workspace reserve or excessive import size.")
        destination.mkdir(parents=True)
        for item, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 8 * 1024**2)
    return destination / RUN


def audit(archive_path, imported, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new audit output directory.")
    imported = Path(imported)
    imported.parent.mkdir(parents=True, exist_ok=True)
    run = import_archive(archive_path, imported)
    metadata, config, best = validate_run(run, ROOT / "configs/controlled_detection_trials.json")
    progress = json.loads((run / "progress.json").read_bytes())
    if (progress.get("status") != "COMPLETE" or progress.get("completed_epochs") != 15
            or progress.get("best_AP50") != best["best_ap50"]
            or progress.get("run_signature") != metadata["run_signature"]
            or progress.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Progress differs from the completed checkpoints.")
    with (run / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    parent = ROOT / "results/metrics/phase4_detector_trials.csv"
    with parent.open(encoding="utf-8", newline="") as stream:
        trials = list(csv.DictReader(stream))
    reference = next(r for r in trials if r["trial"] == metadata["extension_lineage"]["source_run"])
    parent_ap = float(reference["best_validation_AP50"])
    counts = {}
    for name in sorted(FILES):
        if not name.startswith("event_counts_"):
            continue
        with (run / name).open(encoding="utf-8", newline="") as stream:
            events = list(csv.DictReader(stream))
        counts[name] = {"sha256": digest(run / name), "rows": len(events),
                        "columns": list(events[0]) if events else []}
    output.mkdir(parents=True)
    summary = {"trial": RUN, "model": metadata["settings"]["model"], "learning_rate": .001,
               "seed": 42, "validation_sequence": "zurich_city_00_a", "validation_examples": 937,
               "completed_epochs": 15, "sessions": len(metadata["sessions"]),
               "best_epoch": best["completed_epoch"], "best_validation_AP50": best["best_ap50"],
               "recorded_epoch_seconds": sum(float(r["epoch_seconds"]) for r in rows), "test_evaluation": "NOT_RUN"}
    with (output / "trials_with_extension.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader(); writer.writerows([*trials, summary])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    epochs = [int(r["epoch"]) for r in rows]
    axes[0].plot(epochs, [100 * float(r["validation_AP50"]) for r in rows], marker="o")
    axes[0].scatter([best["completed_epoch"]], [100 * best["best_ap50"]], color="red", zorder=3, label="Selected best")
    axes[0].set_ylabel("Validation AP50 (%)"); axes[0].legend()
    axes[1].plot(epochs, [float(r["train_mean_loss"]) for r in rows], marker="o")
    axes[1].set_ylabel("Recorded training mean loss")
    for axis in axes:
        axis.axvline(5.5, color="gray", linestyle="--", label="Extension starts")
        axis.set_xlabel("Epoch"); axis.set_xticks(epochs); axis.grid(alpha=.2)
    fig.suptitle("Faster R-CNN: inherited epochs 1–5 and extension 6–15")
    fig.savefig(output / "extension_curves.png", dpi=160); plt.close(fig)
    report = {"status": "PASS_COMPLETED_EXTENSION_CHECKPOINT_AUDIT", "created_utc": datetime.now(timezone.utc).isoformat(),
              "archive_sha256": digest(archive_path), "archive_path": str(Path(archive_path).resolve()),
              "imported_run": str(run.resolve()), "CRC": "PASS", "file_sha256": {n: digest(run / n) for n in sorted(FILES)},
              "run_signature": metadata["run_signature"], "lineage": metadata["extension_lineage"],
              "settings": metadata["settings"], "training_versions": metadata["versions"],
              "selected_epoch": best["completed_epoch"], "best_validation_AP50": best["best_ap50"],
              "parent_best_validation_AP50": parent_ap, "delta_AP50_percentage_points": 100 * (best["best_ap50"] - parent_ap),
              "relative_AP50_change_percent": 100 * (best["best_ap50"] / parent_ap - 1),
              "recorded_added_epoch_seconds": sum(float(r["epoch_seconds"]) for r in rows[5:]),
              "recorded_all_epoch_seconds": summary["recorded_epoch_seconds"],
              "duration_scope": "Sum of completed epoch compute durations; excludes interrupted attempts and wall-clock downtime.",
              "event_count_files": counts, "sessions": metadata["sessions"],
              "source_code_binding": "Runner hash recorded separately; complete signed training-source inventory not recorded by extension runner.",
              "test_evaluation": "NOT_RUN", "new_training": False, "detector_inference_executed_by_audit": False,
              "source_sha256": {"scripts/audit_extension_results.py": digest(__file__),
                                "scripts/evaluate_controlled_validation.py": digest(ROOT / "scripts/evaluate_controlled_validation.py")},
              "output_sha256": {n: digest(output / n) for n in ("extension_curves.png", "trials_with_extension.csv")}}
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "selected_epoch", "best_validation_AP50", "delta_AP50_percentage_points")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--import-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    audit(args.archive, args.import_dir, args.output_dir)
