"""Render real DSEC event windows and record the controls for Checkpoint 2."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from numbers import Integral
import os
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from .io import load_disparity_timeline, load_rectify_map, read_dsec_window
from .pipeline import stereo_event_frames
from .representations import event_frame, quantize_uint8


def _rgb(frame):
    """Display fixed-scale positive activity in red, negative activity in blue."""
    return np.stack((frame[0], np.zeros_like(frame[0]), frame[1]), axis=-1)


def _guides(axis):
    axis.set_xlabel("x (pixel)")
    axis.set_ylabel("y (pixel)")
    for row in (80, 160, 240, 320, 400):
        axis.axhline(row, color="white", alpha=0.45, linewidth=0.5)


def _save_figures(windows, raw_frames, output_dir, config, end_us):
    """Save real-data plots with shared scales; no stereo matching is performed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    selected = windows[config["preview_window_us"]]
    left, right = selected["left"]["frame"], selected["right"]["frame"]
    overlay = np.stack((np.maximum(right[0], right[1]),
                        np.maximum(left[0], left[1]),
                        np.maximum(right[0], right[1])), axis=-1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    for axis, view, title in zip(
        axes, (_rgb(left), _rgb(right), overlay),
        ("Gauche rectifiée — + rouge / − bleu", "Droite rectifiée — + rouge / − bleu",
         "Superposition : G vert / D magenta\nDisparité non compensée"),
    ):
        axis.imshow(view, interpolation="nearest")
        axis.set_title(title, fontsize=11)
        _guides(axis)
    start = end_us - config["preview_window_us"]
    fig.suptitle(
        f"DSEC réel — {config['sequence']} — Checkpoint 2 À VALIDER\n"
        f"[{start}, {end_us}) µs — {config['preview_window_us']/1000:g} ms — 640 × 480",
        fontsize=13,
    )
    paths = [output_dir / "phase2_stereo_real.png"]
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    for side, frame in (("left", left), ("right", right)):
        path = output_dir / f"phase2_{side}_real_{config['preview_window_us']/1000:g}ms.png"
        plt.imsave(path, _rgb(frame))
        paths.append(path)

    fig, axes = plt.subplots(len(windows), 3, figsize=(13, 10.5), squeeze=False,
                             layout="constrained")
    for row, (duration, result) in enumerate(windows.items()):
        for col, side in enumerate(("left", "right")):
            axes[row, col].imshow(_rgb(result[side]["frame"]), interpolation="nearest")
            axes[row, col].set_title(f"{duration/1000:g} ms — {'Gauche' if side == 'left' else 'Droite'}")
        axes[row, 2].imshow(result["left"]["frame"][2], cmap="magma", vmin=0, vmax=1)
        axes[row, 2].set_title(f"{duration/1000:g} ms — Time-surface gauche")
        for axis in axes[row]:
            axis.set_axis_off()
    fig.suptitle(f"DSEC réel — {config['sequence']} — fin commune {end_us} µs\n"
                 f"c_max={config['c_max']:g} fixe ; tau={config['tau_us']:g} µs ; À VALIDER")
    paths.append(output_dir / "phase2_windows_real.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    for row, (side, frame) in enumerate((("Gauche", left), ("Droite", right))):
        for col, (name, cmap) in enumerate((("positif", "Reds"), ("négatif", "Blues"), ("time-surface", "magma"))):
            image = axes[row, col].imshow(frame[col], cmap=cmap, vmin=0, vmax=1)
            axes[row, col].set_title(f"{side} — {name}")
            axes[row, col].set_axis_off()
            fig.colorbar(image, ax=axes[row, col], shrink=0.75, ticks=[0, 0.5, 1])
    fig.suptitle(f"DSEC réel — {config['sequence']} — 3 canaux float32, échelles [0,1]\n"
                 f"Fenêtre {config['preview_window_us']/1000:g} ms ; c_max provisoire ; À VALIDER")
    paths.append(output_dir / "phase2_channels_real.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), layout="constrained")
    for row, (side, label) in enumerate((("left", "Gauche"), ("right", "Droite"))):
        for col, (frame, name) in enumerate(((raw_frames[side], "repère brut"), (selected[side]["frame"], "rectifiée"))):
            axes[row, col].imshow(_rgb(frame), interpolation="nearest")
            axes[row, col].set_title(f"{label} — {name}")
            _guides(axes[row, col])
    fig.suptitle(f"DSEC réel — {config['sequence']} — avant/après rectify_map[y,x]\n"
                 "Même fenêtre, même normalisation ; lignes horizontales témoins ; À VALIDER")
    paths.append(output_dir / "phase2_rectification_real.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)
    return paths


def run_real_frames(project_root, sequence_dir=None):
    """Generate a real-data checkpoint bundle without marking it approved."""
    root = Path(project_root).resolve()
    config = json.loads((root / "configs/phase2_real.json").read_text(encoding="utf-8"))
    sequence = Path(sequence_dir).resolve() if sequence_dir else root / "data/DSEC/train" / config["sequence"]
    _, timestamps, image_times, png_ids = load_disparity_timeline(sequence)
    index = config["disparity_timestamp_index"]
    if (isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral)
            or not 0 <= index < len(timestamps)):
        raise ValueError("disparity_timestamp_index must select an available nonnegative GT index")
    durations = config["windows_us"]
    if (not isinstance(durations, list) or not durations
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0
                   for value in durations) or len(set(durations)) != len(durations)
            or isinstance(config["preview_window_us"], bool)
            or not isinstance(config["preview_window_us"], Integral)
            or config["preview_window_us"] not in durations):
        raise ValueError("windows_us must contain distinct positive integer durations including preview_window_us")
    end_us = int(timestamps[index])
    image_size = (config["image_height"], config["image_width"])
    paths = {f"{side}_{kind}_path": sequence / f"events/{side}/{name}"
             for side in ("left", "right")
             for kind, name in (("events", "events.h5"), ("map", "rectify_map.h5"))}
    windows, rows, raw_frames = {}, [], {}
    for duration in config["windows_us"]:
        result = stereo_event_frames(**paths, start_us=end_us-duration, end_us=end_us,
                                     c_max=config["c_max"], tau_us=config["tau_us"], image_size=image_size)
        windows[duration] = result
        for side in ("left", "right"):
            events, frame = result[side]["events"], result[side]["frame"]
            if not len(events["t"]) or not np.isfinite(frame).all() or np.any((frame < 0) | (frame > 1)):
                raise ValueError("Expected an active, finite real event frame in [0,1].")
            if not np.all((events["t"] >= end_us-duration) & (events["t"] < end_us)):
                raise ValueError("Returned event timestamps lie outside the global window.")
            quantized = quantize_uint8(frame[2])
            rows.append({
                "source_status": "DSEC_OFFICIAL_REAL_DATA", "sequence": config["sequence"],
                "side": side, "window_us": duration, "start_us": end_us-duration, "end_us": end_us,
                "image_index": int(png_ids[index]), "image_timestamp_us": int(image_times[png_ids[index]]),
                "image_gt_delta_us": int(image_times[png_ids[index]])-end_us,
                "first_event_us": int(events["t"][0]), "last_event_us": int(events["t"][-1]),
                **result[side]["rectification"],
                "height": image_size[0], "width": image_size[1], "channels": frame.shape[0],
                "dtype": str(frame.dtype), "min": float(frame.min()), "max": float(frame.max()),
                "uint8_min": int(quantized.min()), "uint8_max": int(quantized.max()),
                "c_max": config["c_max"], "tau_us": config["tau_us"],
                "metadata": "phase2_real_metadata.json", "checkpoint_2": "AWAITING_STUDENT_VALIDATION",
            })
    for side in ("left", "right"):
        raw = read_dsec_window(paths[f"{side}_events_path"], end_us-config["preview_window_us"], end_us)
        raw_frames[side] = event_frame(raw, end_us, c_max=config["c_max"], tau_us=config["tau_us"], image_size=image_size)
    figures = _save_figures(windows, raw_frames, root / "results/figures", config, end_us)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                         text=True, check=False) if shutil.which("git") else None
    report = {
        "source_status": "DSEC_OFFICIAL_REAL_DATA", "created_utc": datetime.now(timezone.utc).isoformat(),
        "sequence": config["sequence"], "config": config, "seed": config["seed"], "random_operations": False,
        "git_hash": git.stdout.strip() if git and git.returncode == 0 else "not_available",
        "python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "gpu": "not_used", "ram": "not_measured",
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "h5py", "hdf5plugin", "matplotlib")},
        "input_directory": str(sequence), "download_manifest": "results/reports/dsec_download_manifest.json",
        "clock_metadata_reference": "results/reports/dsec_real_read_check.json",
        "independent_checks_reference": "results/reports/phase2_real_independent_checks.json",
        "disparity_timestamp_index": index, "image_index": int(png_ids[index]), "end_us": end_us,
        "timestamp_association": {"disparity_maps": len(png_ids), "image_timestamps": len(image_times),
                                  "max_absolute_gt_image_delta_us": 0},
        "rectify_maps": {side: {"shape": list(load_rectify_map(paths[f"{side}_map_path"]).shape),
                                 "lookup": "rectify_map[y,x]", "rasterization": config["rasterization"]}
                         for side in ("left", "right")},
        "windows": rows, "figures": [path.relative_to(root).as_posix() for path in figures],
        "checkpoint_2": "AWAITING_STUDENT_VALIDATION",
        "epipolar_residual_measurement": "NOT_RUN_PHASE_3", "stereo_matching": "NOT_RUN",
        "note": "Horizontal guides support visual inspection; no measured epipolar residual or general synchronization guarantee is claimed.",
    }
    output = root / "results/reports"
    output.mkdir(parents=True, exist_ok=True)
    (output / "phase2_real_metadata.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    (output / "phase2_real_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    with (output / "phase2_real_windows.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate real DSEC Event Frames for Checkpoint 2.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--sequence-dir", type=Path)
    args = parser.parse_args()
    report = run_real_frames(args.root, args.sequence_dir)
    print(json.dumps({"sequence": report["sequence"], "end_us": report["end_us"],
                      "checkpoint_2": report["checkpoint_2"], "figures": report["figures"]}, indent=2))
