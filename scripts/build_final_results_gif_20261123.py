"""Single-scene GIF of the final results: detection duel and stereo depth; never runs a model.

One layout, animated over 30 consecutive archived test frames of one DSEC-MOD
sequence (GT / SSDLite / Faster R-CNN), with the official test metrics and a
real stereo depth example from DSEC. Detection and stereo remain two separate
experiments on different sequences, and the layout says so.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from build_soutenance_demo import (BG, BLUE, GREEN, LINE, MUTED, ORANGE, PANEL, WHITE, color_map, digest,
                                   number, panel, pct, read_csv, text)

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT.parent / "DOSSIER_SOUTENANCE_PFE"
SIZE, OUT_SIZE = (1920, 1080), (1280, 720)
SEQUENCE = "zurich_city_14_b"
FRAME_MS = 400
METHODS = (("ssdlite320", "SSDLite320", BLUE), ("fasterrcnn_mobilenet_v3_large_fpn", "Faster R-CNN", ORANGE))


def bar_card(image, tests, box):
    panel(image, box)
    x0, y0, x1, _ = box
    text(image, (x0 + 30, y0 + 22), "Test officiel complet", 30, WHITE, True)
    text(image, (x0 + 30, y0 + 66), "2 819 images · 10 802 objets · IoU ≥ 0,50", 22, MUTED)
    draw = ImageDraw.Draw(image)
    width = x1 - x0 - 300
    for block, key in enumerate(("AP50", "F1")):
        y = y0 + 130 + block * 150
        text(image, (x0 + 30, y), key, 26, MUTED, True)
        for i, (identifier, label, color) in enumerate(METHODS):
            value = float(next(r for r in tests if r["method"] == identifier)[key])
            yy = y + 40 + i * 48
            text(image, (x0 + 30, yy), label, 22, color, True)
            draw.rounded_rectangle((x0 + 200, yy + 6, x0 + 200 + width, yy + 34), radius=6, fill=BG)
            draw.rounded_rectangle((x0 + 200, yy + 6, x0 + 200 + width * value / .30, yy + 34), radius=6, fill=color)
            text(image, (x0 + 210 + width * value / .30, yy), pct(value) + " %", 24, color, True)


def static_layout(paths, tests, stereo_rows):
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 34, 94, 40), fill=BLUE)
    text(image, (110, 22), "PFE · RÉSULTATS FINAUX", 23, MUTED, True)
    text(image, (60, 62), "Détection SSDLite vs Faster R-CNN, et profondeur stéréo", 44, WHITE, True)

    text(image, (60, 140), f"01  DÉTECTION · DSEC-MOD · test officiel · {SEQUENCE}", 27, BLUE, True)
    bar_card(image, tests, (1390, 140, 1860, 560))

    text(image, (60, 600), "02  PROFONDEUR · DSEC · zurich_city_04_e · fenêtre 50 ms · SGBM", 27, GREEN, True)
    with np.load(paths["stereo_arrays"]) as stored:
        data = {key: stored[key] for key in stored.files}
    views = (("Événements gauches", Image.fromarray(data["left_u8"]).convert("RGB"), MUTED),
             ("Disparité SGBM · 0–128 px", color_map(data["pred"], data["pred_valid"], 128), BLUE),
             ("Profondeur SGBM · 0–100 m", color_map(data["depth"], data["depth_valid"], 100, "turbo_r"), ORANGE))
    for i, (title, view, color) in enumerate(views):
        x = 60 + i * 440
        text(image, (x, 648), title, 22, color, True)
        image.paste(view.resize((400, 300), Image.Resampling.NEAREST), (x, 682))
    panel(image, (1390, 648, 1860, 982))
    text(image, (1420, 668), "Erreurs mesurées (50 ms)", 28, WHITE, True)
    for i, (sequence, color) in enumerate((("zurich_city_04_e", GREEN), ("thun_00_a", BLUE))):
        row = next(r for r in stereo_rows if r["sequence"] == sequence and int(r["window_ms"]) == 50)
        y = 728 + i * 125
        text(image, (1420, y), sequence, 24, color, True)
        text(image, (1420, y + 38), f"disparité {number(row['mae_px'])} px", 30, WHITE, True)
        text(image, (1680, y + 44), f"prof. {number(row['depth_mae_m'], 1)} m", 24, MUTED)
    draw.line((60, 1010, 1860, 1010), fill=LINE, width=2)
    text(image, (60, 1025), "Deux expériences séparées (séquences différentes) · prédictions archivées, aucune nouvelle inférence · "
         "noir = pixel invalide · une graine (42) pour le test officiel", 21, MUTED, max_width=1800)
    return image


def frame(layout, source, row, totals):
    image = layout.copy()
    for i, (label, color, x_source) in enumerate(zip(("Vérité terrain", "SSDLite · score ≥ 0,20", "Faster R-CNN · score ≥ 0,50"),
                                                     (GREEN, BLUE, ORANGE), (20, 680, 1340))):
        x = 60 + i * 440
        text(image, (x, 190), label, 23, color, True)
        image.paste(source.crop((x_source, 182, x_source + 640, 662)).resize((400, 300), Image.Resampling.LANCZOS), (x, 225))
        if i == 0:
            caption = f"{row['gt_count']} objets annotés"
        else:
            prefix = ("ssdlite", "fasterrcnn")[i - 1]
            caption = f"TP {row[prefix + '_TP']} · FP {row[prefix + '_FP']} · cumul TP {totals[prefix]}"
        text(image, (x, 534), caption, 22, color, True)
    return image.resize(OUT_SIZE, Image.Resampling.LANCZOS).quantize(
        colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def run(args):
    paths = {"global_metrics": ROOT / "results/metrics/phase5_detection_global.csv",
             "replay_gif": ROOT / "results/figures/demo_ssdlite_vs_fasterrcnn_test.gif",
             "replay_frames": ROOT / "results/reports/demo_ssdlite_vs_fasterrcnn_test_frames.csv",
             "stereo_arrays": ROOT / "data/derived/zurich_city_04_e/phase3/preview_50ms.npz",
             "stereo_sequences": ROOT / "results/stereo_thun_00a_20261122/two_sequences/stereo_per_sequence.csv"}
    tests = [r for r in read_csv(paths["global_metrics"]) if r["split"] == "test"]
    records = read_csv(paths["replay_frames"])
    chosen = [i for i, r in enumerate(records) if r["sequence"] == SEQUENCE]
    if len(tests) != 3 or len(chosen) != 30:
        raise ValueError("Unexpected archived test metrics or replay frames")
    layout = static_layout(paths, tests, read_csv(paths["stereo_sequences"]))
    totals, frames = {"ssdlite": 0, "fasterrcnn": 0}, []
    with Image.open(paths["replay_gif"]) as source:
        for index in chosen:
            row = records[index]
            for prefix in totals:
                totals[prefix] += int(row[prefix + "_TP"])
            source.seek(index)
            frames.append(frame(layout, source.convert("RGB"), row, totals))
    output = args.output.resolve()
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, optimize=False, disposal=2)
    copy = FOLDER / "01_DEMONSTRATION" / output.name
    shutil.copy2(output, copy)
    evidence = {"status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_status": "REAL_RESULTS_TECHNICAL_REPLAY_NO_INFERENCE",
                "sources": {k: {"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p)} for k, p in paths.items()},
                "detection_sequence": SEQUENCE, "frames": len(frames), "frame_ms": FRAME_MS, "size": list(OUT_SIZE),
                "cumulative_TP_over_frames": totals, "inference_calls": 0, "script_sha256": digest(__file__),
                "outputs": {output.name: {"sha256": digest(output), "bytes": output.stat().st_size}}}
    args.evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"gif": str(output), "frames": len(frames), "bytes": output.stat().st_size, "TP": totals}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/resultats_finaux_detection_profondeur.gif")
    parser.add_argument("--evidence", type=Path, default=ROOT / "results/reports/resultats_finaux_detection_profondeur.json")
    run(parser.parse_args())
