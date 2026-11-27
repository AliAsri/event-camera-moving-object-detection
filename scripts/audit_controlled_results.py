"""Import and verify one completed controlled detector run, without inference."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from colab_setup import safe_destination
from evaluate_controlled_validation import ROOT, digest, validate_run

REQUIRED = {"run_metadata.json", "run_config.json", "epochs.csv", "progress.json", "best.pt", "last.pt"}


def import_archive(archive_path, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new import directory; previous run files are preserved.")
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        paths = [PurePosixPath(name) for name in names]
        if (not names or len(names) > 100 or len(names) != len(set(names))
                or len({p.parts[0] for p in paths if p.parts}) != 1
                or any(len(p.parts) != 2 for p in paths) or archive.testzip() is not None):
            raise ValueError("Invalid controlled-run archive layout or CRC.")
        filenames = {p.name for p in paths}
        if not REQUIRED <= filenames or any(
            name not in REQUIRED | {".gitignore"} and not re.fullmatch(r"event_counts_session_\d{2}\.csv", name)
            for name in filenames
        ):
            raise ValueError("Unexpected or incomplete controlled-run files.")
        members = []
        for item in archive.infolist():
            target = safe_destination(destination, item.orig_filename)
            if item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Only regular run files are accepted.")
            members.append((item, target))
        needed = sum(item.file_size for item, _ in members)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if needed > 1024**3 or shutil.disk_usage(destination.parent).free < needed + 2 * 1024**3:
            raise ValueError("Insufficient workspace reserve or excessive archive size.")
        destination.mkdir()
        for item, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 8 * 1024**2)
    return destination / paths[0].parts[0]


def audit(archive_path, imported, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new audit output directory.")
    run = import_archive(archive_path, imported)
    metadata, config, best = validate_run(run, ROOT / "configs/controlled_detection_trials.json")
    if metadata["source_status"] != "REAL_CONTROLLED_DSEC_MOD_TRAINING":
        raise ValueError("Only registry-controlled trials are supported.")
    progress = json.loads((run / "progress.json").read_bytes())
    if (progress.get("status") != "COMPLETE" or progress.get("trial") != metadata["trial_id"]
            or progress.get("completed_epochs") != metadata["settings"]["epochs"]
            or progress.get("best_AP50") != best["best_ap50"]
            or progress.get("test_evaluation") != "NOT_RUN"):
        raise ValueError("Progress differs from the completed signed run.")
    with (run / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output.mkdir(parents=True)
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(epochs, [100 * float(row["validation_AP50"]) for row in rows], marker="o")
    axes[0].scatter([best["completed_epoch"]], [100 * best["best_ap50"]], color="red", label="Selected best", zorder=3)
    axes[0].set_ylabel("Recorded validation AP50 (%)"); axes[0].legend()
    axes[1].plot(epochs, [float(row["train_mean_loss"]) for row in rows], marker="o")
    axes[1].set_ylabel("Recorded training mean loss")
    for axis in axes:
        axis.set_xlabel("Epoch"); axis.set_xticks(epochs); axis.grid(alpha=.2)
    fig.suptitle(metadata["trial_id"])
    fig.savefig(output / "training_curves.png", dpi=160); plt.close(fig)
    report = {"status": "PASS_COMPLETED_CONTROLLED_RUN_AUDIT", "created_utc": datetime.now(timezone.utc).isoformat(),
              "archive_path": str(Path(archive_path).resolve()), "archive_sha256": digest(archive_path),
              "CRC": "PASS", "imported_run": str(run.resolve()), "trial_id": metadata["trial_id"],
              "run_signature": metadata["run_signature"], "settings": metadata["settings"], "model": metadata["model"],
              "training_versions": metadata["versions"], "training_code_sha256_verified": metadata["code_sha256"],
              "selected_epoch": best["completed_epoch"], "best_validation_AP50": best["best_ap50"],
              "file_sha256": {path.name: digest(path) for path in sorted(run.iterdir()) if path.is_file()},
              "sessions": metadata["sessions"], "preflight_sha256_recorded": metadata["preflight_sha256"],
              "standalone_preflight_in_archive": False,
              "recorded_completed_training_seconds": sum(float(row["train_seconds"]) for row in rows),
              "recorded_completed_validation_seconds": sum(float(row["validation_seconds"]) for row in rows),
              "duration_scope": "Completed epoch compute durations; not wall time including downtime or an inference-latency benchmark.",
              "source_sha256": {"scripts/audit_controlled_results.py": digest(__file__),
                                "scripts/evaluate_controlled_validation.py": digest(ROOT / "scripts/evaluate_controlled_validation.py")},
              "figure_sha256": digest(output / "training_curves.png"), "new_training": False,
              "detector_inference_executed_by_audit": False, "official_test_evaluated": False}
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "trial_id", "selected_epoch", "best_validation_AP50")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--import-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.import_dir, args.output_dir)
