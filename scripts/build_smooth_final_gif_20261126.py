"""Real-speed version of the single-scene final-results GIF; never runs a model.

Consecutive DSEC-MOD test annotations of one sequence (20 Hz, 10 ms event
windows) are replayed at their real cadence (50 ms per image) with the archived
SSDLite and Faster R-CNN predictions of the verified official-test export.
One palette for all frames removes colour shimmer. No interpolation and no
tracking: every image shows exactly what each detector returned for it.
Writes a GIF, an MP4 (same frames) and a JSON evidence file.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

import build_final_results_gif_20261123 as final_layout
from build_final_results_gif_20261123 import OUT_SIZE, static_layout
from build_recent_detection_gif import event_rgb, gif_palette
from build_soutenance_demo import BLUE, GREEN, MUTED, ORANGE, PANEL, digest, panel, read_csv, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfe_events.detection_data import make_target  # noqa: E402
from pfe_events.detection_metrics import match_boxes  # noqa: E402
from pfe_events.mod_data import _manifest_split, _rectified_window, load_mod_boxes  # noqa: E402
from pfe_events.representations import event_frame  # noqa: E402

FOLDER = ROOT.parent / "DOSSIER_SOUTENANCE_PFE"
METHODS = ("ssdlite320", "fasterrcnn_mobilenet_v3_large_fpn")
PREFIX = {"ssdlite320": "ssdlite", "fasterrcnn_mobilenet_v3_large_fpn": "fasterrcnn"}
PANELS = (("Vérité terrain", GREEN), ("SSDLite · score ≥ 0,20", BLUE), ("Faster R-CNN · score ≥ 0,50", ORANGE))
SCALE = 400 / 640


def identity(item):
    return item["sequence"], int(item["annotation_index"]), int(item["t_end_us"])


def load_predictions(config, keys):
    verification = json.loads((ROOT / "results/reports/phase4_final_results_verification.json").read_bytes())
    archive = ROOT / "data/derived/phase4_final_evaluation/source_export.zip"
    if digest(archive) != verification["sources"][0]["sha256"]:
        raise ValueError("The prediction archive differs from the verified official-test export")
    thresholds = {d["model"]: d["score_threshold"] for d in config["detectors"]}
    found, hashes = {}, {}
    with zipfile.ZipFile(archive) as stored:
        for method in METHODS:
            member = f"final_detection_evaluation/{method}_predictions.json"
            raw = stored.read(member)
            hashes[method] = sha256(raw).hexdigest()
            if hashes[method] != next(a["sha256"] for a in verification["artifacts"] if a["member"] == member):
                raise ValueError("Verified predictions changed: " + method)
            cached = json.loads(raw)
            found[method] = {identity(s): p for s, p in zip(cached["samples"], cached["predictions"]) if identity(s) in keys}
            if set(found[method]) != keys:
                raise ValueError("Both models must cover every selected image")
            del raw, cached
    return found, thresholds, hashes, digest(archive)


def kept(prediction, threshold):
    boxes = np.asarray(prediction["boxes"], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(prediction["scores"], dtype=np.float32)
    return boxes[(scores >= threshold) & np.all(boxes[:, 2:] > boxes[:, :2], axis=1)]


def draw_panel(image, view, boxes, x, color):
    image.paste(view, (x, 225))
    draw = ImageDraw.Draw(image)
    for x1, y1, x2, y2 in boxes:
        draw.rectangle((x + max(0, x1) * SCALE, 225 + max(0, y1) * SCALE,
                        x + min(639, x2) * SCALE, 225 + min(479, y2) * SCALE), outline=color, width=3)


def compose(layout, frame, gt, predictions, totals, row, first_us):
    image = layout.copy()
    panel(image, (1390, 16, 1860, 56), PANEL)
    text(image, (1408, 19), f"VITESSE RÉELLE · 20 im/s · t = +{(row['t_end_us'] - first_us) / 1e6:.2f} s", 22, BLUE, True)
    view = Image.fromarray(event_rgb(frame)).resize((400, 300), Image.Resampling.BILINEAR)
    for i, ((label, color), boxes) in enumerate(zip(PANELS, [gt] + [predictions[m] for m in METHODS])):
        x = 60 + i * 440
        text(image, (x, 190), label, 23, color, True)
        draw_panel(image, view, boxes, x, color)
        if i == 0:
            caption = f"{len(gt)} objets annotés"
        else:
            prefix = PREFIX[METHODS[i - 1]]
            caption = f"TP {totals[prefix + '_frame']} · cumul TP {totals[prefix]} / {totals['gt']} objets"
        image.paste(Image.new("RGB", (420, 34), "#091322"), (x, 530))
        text(image, (x, 534), caption, 22, color, True)
    return image.resize(OUT_SIZE, Image.Resampling.LANCZOS)


def shared_palette(layout):
    """One 256-colour palette from the fixed layout plus every event display colour."""
    swatch = gif_palette()
    sample = layout.resize(OUT_SIZE).convert("RGB")
    events = Image.new("RGB", (OUT_SIZE[0], 40))
    colors = swatch.getpalette()[: 3 * 200]
    for i in range(len(colors) // 3):
        events.paste(tuple(colors[3 * i: 3 * i + 3]), (i * 6, 0, i * 6 + 6, 40))
    board = Image.new("RGB", (OUT_SIZE[0], OUT_SIZE[1] + 40))
    board.paste(sample, (0, 0))
    board.paste(events, (0, OUT_SIZE[1]))
    return board.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def run(args):
    config = json.loads((ROOT / "configs/phase4_final_evaluation.json").read_bytes())
    rows, provenance = _manifest_split(ROOT / config["manifest"], "test", require_rgb=False)
    final_layout.SEQUENCE = args.sequence  # label drawn by the shared static layout
    sequence = sorted((r for r in rows if r["sequence"] == args.sequence), key=lambda r: r["t_end_us"])
    centred = (len(sequence) - args.frames) // 2  # same central-window rule as the earlier test replays
    start = max(0, min(len(sequence) - args.frames, centred if args.start is None else args.start))
    selected = sequence[start:start + args.frames]
    gaps = np.diff([r["t_end_us"] for r in selected]) / 1000
    if len(selected) != args.frames or gaps.min() < 45 or gaps.max() > 55:
        raise ValueError("Selected images are not consecutive 20 Hz annotations")
    keys = {identity(r) for r in selected}
    predictions, thresholds, member_hashes, archive_hash = load_predictions(config, keys)
    paths = {"global_metrics": ROOT / "results/metrics/phase5_detection_global.csv",
             "stereo_arrays": ROOT / "data/derived/zurich_city_04_e/phase3/preview_50ms.npz",
             "stereo_sequences": ROOT / "results/stereo_thun_00a_20261122/two_sequences/stereo_per_sequence.csv"}
    tests = [r for r in read_csv(paths["global_metrics"]) if r["split"] == "test"]
    layout = static_layout(paths, tests, read_csv(paths["stereo_sequences"]))
    palette = shared_palette(layout)
    representation = config["event_representation"]
    totals = {"ssdlite": 0, "fasterrcnn": 0, "gt": 0}
    frames, records, temporary = [], [], args.output.with_suffix(".frames")
    temporary.mkdir(exist_ok=True)
    for index, row in enumerate(selected):
        gt = make_target(load_mod_boxes(row["annotation_path"]))["boxes"].numpy()
        events, stats = _rectified_window(row, representation["window_us"])
        frame = event_frame(events, row["t_end_us"], c_max=representation["c_max"], tau_us=representation["tau_us"])
        boxes = {m: kept(predictions[m][identity(row)], thresholds[m]) for m in METHODS}
        record = {"frame": index + 1, "annotation_index": row["annotation_index"], "t_end_us": row["t_end_us"],
                  "gt_count": len(gt), "events_rectified": stats["kept_count"]}
        totals["gt"] += len(gt)
        for method in METHODS:
            match = match_boxes(boxes[method], gt, .5)
            prefix = PREFIX[method]
            totals[prefix] += match["TP"]
            totals[prefix + "_frame"] = match["TP"]
            record.update({f"{prefix}_{k}": match[k] for k in ("TP", "FP", "FN")})
        image = compose(layout, frame, gt, boxes, totals, row, selected[0]["t_end_us"])
        image.save(temporary / f"{index:04d}.png")
        frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
        records.append(record)
    gif = args.output.resolve()
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True, disposal=1)
    mp4 = gif.with_suffix(".mp4")
    subprocess.run([str(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-framerate", "20",
                    "-i", str(temporary / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", str(mp4)], check=True)
    shutil.rmtree(temporary)
    for path in (gif, mp4):
        shutil.copy2(path, FOLDER / "01_DEMONSTRATION" / path.name)
    evidence = {"status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_status": "REAL_OFFICIAL_TEST_ARCHIVED_PREDICTIONS_NO_INFERENCE",
                "sequence": args.sequence, "first_annotation_index": selected[0]["annotation_index"],
                "frames": len(frames), "frame_ms": 50, "playback": "real 20 Hz annotation cadence",
                "event_window_us": representation["window_us"], "score_thresholds": thresholds,
                "interpolation": False, "tracking": False, "palette": "single shared palette for all frames",
                "totals": {k: totals[k] for k in ("ssdlite", "fasterrcnn", "gt")},
                "prediction_archive_sha256": archive_hash, "prediction_member_sha256": member_hashes,
                "manifest_sha256": provenance["manifest_sha256"],
                "sources": {k: {"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p)} for k, p in paths.items()},
                "per_frame": records, "inference_calls": 0, "script_sha256": digest(__file__),
                "outputs": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in (gif, mp4)}}
    args.evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"gif_bytes": gif.stat().st_size, "mp4_bytes": mp4.stat().st_size, "frames": len(frames),
                      "first_index": selected[0]["annotation_index"], "totals": evidence["totals"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--sequence", default="zurich_city_14_b")
    parser.add_argument("--start", type=int, default=None,
                        help="position in the sorted sequence (default: centred window; 188 reproduces the zurich_city_14_b GIF)")
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/resultats_finaux_fluide.gif")
    parser.add_argument("--evidence", type=Path, default=ROOT / "results/reports/resultats_finaux_fluide.json")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / "data/derived/demo_encoding_tools/ffmpeg.exe")
    run(parser.parse_args())
