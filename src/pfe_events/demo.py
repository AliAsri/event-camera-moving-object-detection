"""Generate a reproducible synthetic stereo example, never dataset results."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys

import h5py
import numpy as np

from .pipeline import stereo_event_frames


STATUS = "SYNTHETIC_TEST_ONLY"


def write_synthetic_inputs(folder, *, seed=42, t_offset_us=50_000_000_000):
    """Write small Blosc/ZSTD fixtures with a known artificial stereo shift."""
    import hdf5plugin

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    count = 24000
    t = np.sort(rng.integers(0, 100000, count, dtype=np.int64))
    edge = rng.integers(0, 4, count)
    moving_x = 210 + t // 4000
    x = moving_x + rng.integers(0, 81, count)
    y = 205 + rng.integers(0, 66, count)
    y[edge == 0] = 205
    y[edge == 1] = 270
    x[edge == 2] = moving_x[edge == 2]
    x[edge == 3] = moving_x[edge == 3] + 80
    noise = rng.random(count) < 0.05
    x[noise] = rng.integers(50, 590, noise.sum())
    y[noise] = rng.integers(50, 430, noise.sum())
    p = (edge % 2).astype(np.int8)
    index = np.searchsorted(t, np.arange(101, dtype=np.int64) * 1000)
    yy, xx = np.mgrid[:480, :640]
    mapping = np.stack((xx + 1.0, yy.astype(float)), axis=-1).astype(np.float32)
    paths = {}
    for side in ("left", "right"):
        event_path = folder / f"{side}_events.h5"
        map_path = folder / f"{side}_rectify_map.h5"
        with h5py.File(event_path, "w") as handle:
            handle.attrs["source_status"] = STATUS
            values = {
                "x": (x if side == "left" else x - 12).astype(np.uint16),
                "y": y.astype(np.uint16),
                "t": t,
                "p": p if side == "left" else (2 * p - 1).astype(np.int8),
            }
            for key, value in values.items():
                handle.create_dataset(
                    f"events/{key}", data=value,
                    **hdf5plugin.Blosc(cname="zstd", clevel=5),
                )
            handle.create_dataset("ms_to_idx", data=index)
            handle.create_dataset("t_offset", data=np.int64(t_offset_us))
        with h5py.File(map_path, "w") as handle:
            handle.attrs["source_status"] = STATUS
            handle.create_dataset("rectify_map", data=mapping)
        paths[f"{side}_events_path"] = event_path
        paths[f"{side}_map_path"] = map_path
    return paths


def polarity_rgb(frame):
    """Map positive activity to red and negative activity to blue."""
    return np.stack((frame[0], np.zeros_like(frame[0]), frame[1]), axis=-1)


def render_synthetic_figures(windows, output_dir):
    """Save labelled views and window comparisons without performance claims."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_duration = min(windows, key=lambda duration: abs(duration - 10000))
    selected = windows[selected_duration]
    left = selected["left"]["frame"]
    right = selected["right"]["frame"]
    left_activity = np.maximum(left[0], left[1])
    right_activity = np.maximum(right[0], right[1])
    overlay = np.stack((right_activity, left_activity, right_activity), axis=-1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    views = [polarity_rgb(left), polarity_rgb(right), overlay]
    titles = ["Gauche : positif rouge / négatif bleu", "Droite : positif rouge / négatif bleu", "Superposition : gauche vert / droite magenta"]
    for axis, view, title in zip(axes, views, titles):
        axis.imshow(view)
        axis.set_title(title, fontsize=10)
        axis.set_xlim(0, 639)
        axis.set_ylim(479, 0)
        axis.set_xlabel("x (pixel)")
        axis.set_ylabel("y (pixel)")
        for row in (120, 205, 270, 360):
            axis.axhline(row, color="white", alpha=0.3, linewidth=0.5)
    fig.suptitle(
        f"{STATUS} — 640 × 480 — fenêtre {selected_duration / 1000:g} ms\n"
        f"[{selected['start_us']}, {selected['end_us']}) µs, horloge globale",
        fontsize=13,
    )
    stereo_path = output_dir / "phase2_stereo_synthetic.png"
    fig.savefig(stereo_path, dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(len(windows), 3, figsize=(12, 10), layout="constrained", squeeze=False)
    for row, (duration, result) in enumerate(windows.items()):
        left = result["left"]["frame"]
        right = result["right"]["frame"]
        axes[row, 0].imshow(polarity_rgb(left))
        axes[row, 1].imshow(polarity_rgb(right))
        axes[row, 2].imshow(left[2], cmap="magma", vmin=0, vmax=1)
        for axis, name in zip(axes[row], ("Gauche ±", "Droite ±", "Time-surface gauche")):
            axis.set_title(f"{duration / 1000:g} ms — {name}", fontsize=10)
            axis.set_axis_off()
    labels = " / ".join(f"{duration / 1000:g}" for duration in windows)
    fig.suptitle(f"{STATUS} — fenêtres {labels} ms\nComptes normalisés avec une constante fixe", fontsize=13)
    comparison_path = output_dir / "phase2_windows_synthetic.png"
    fig.savefig(comparison_path, dpi=120)
    plt.close(fig)
    return [stereo_path, comparison_path]


def run_synthetic_demo(project_root, config_path=None):
    """Run the synthetic workflow and save figures plus traceable metadata."""
    root = Path(project_root).resolve()
    config_path = Path(config_path) if config_path else root / "configs/phase2.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config["image_height"], config["image_width"]) != (480, 640):
        raise ValueError("The synthetic scene is defined at 480 x 640.")
    if config["synthetic_duration_us"] != 100000:
        raise ValueError("The synthetic fixture duration is fixed at 100000 us.")
    paths = write_synthetic_inputs(
        root / "data/synthetic/phase2", seed=config["seed"],
        t_offset_us=config["synthetic_t_offset_us"],
    )
    end_us = config["synthetic_t_offset_us"] + config["synthetic_duration_us"]
    windows = {}
    window_records = []
    for duration in config["detection_windows_us"]:
        if not 0 < duration <= config["synthetic_duration_us"]:
            raise ValueError("Synthetic windows must fit inside the fixture duration.")
        result = stereo_event_frames(
            **paths, start_us=end_us - duration, end_us=end_us,
            c_max=config["c_max"], tau_us=config["tau_us"],
        )
        windows[duration] = result
        record = {"source_status": STATUS, "start_us": result["start_us"], "end_us": end_us, "window_us": duration}
        for side in ("left", "right"):
            events = result[side]["events"]
            record[side] = {
                "event_count": len(events["t"]),
                "first_event_global_us": int(events["t"][0]) if len(events["t"]) else None,
                "last_event_global_us": int(events["t"][-1]) if len(events["t"]) else None,
                "frame_shape": list(result[side]["frame"].shape),
                "rectification": result[side]["rectification"],
            }
        window_records.append(record)
    figures = render_synthetic_figures(windows, root / "results/figures")
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
        check=False,
    ) if shutil.which("git") else None
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "h5py", "hdf5plugin", "matplotlib", "pytest")}
    report = {
        "source_status": STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "real_sequence_configured": config["sequence"],
        "real_data_status": "NOT_RUN",
        "git_hash": git.stdout.strip() if git and git.returncode == 0 else "not_available",
        "seed": config["seed"],
        "python": sys.version.split()[0], "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "gpu": "not_used", "ram": "not_measured",
        "versions": versions, "config": config,
        "input_paths": {key: path.relative_to(root).as_posix() for key, path in paths.items()},
        "rectify_map_shape": [480, 640, 2],
        "synthetic_geometry": "Both maps translate x by +1 pixel; right events shift x by -12 pixels. Not a real calibration.",
        "synthetic_image_timestamp_global_us": end_us,
        "clock_check": "Synthetic image endpoint and event query endpoint share the same global timestamp; offset is applied only by the reader.",
        "windows": window_records,
        "figures": [path.relative_to(root).as_posix() for path in figures],
        "real_timestamp_alignment": "NOT_RUN", "real_epipolar_alignment": "NOT_RUN",
    }
    report_dir = root / "results/reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "phase2_synthetic_metadata.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (report_dir / "phase2_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC_TEST_ONLY event frames.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run_synthetic_demo(args.root)
    print(json.dumps({"source_status": STATUS, "figures": result["figures"]}, indent=2))
