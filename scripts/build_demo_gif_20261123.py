"""Build an up-to-date demonstration GIF from archived results; never run a model.

Reuses the drawing helpers of build_soutenance_demo.py and adds the results
received since: controlled trials (three seeds per detector, 320x320 control)
and the second stereo sequence. Writes the GIF, a JSON evidence file listing
every source with its SHA-256, and copies the GIF into the jury folder.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw

import build_soutenance_demo as demo
from build_soutenance_demo import (BG, BLUE, CYAN, GREEN, LINE, MUTED, ORANGE, PANEL, WHITE, SIZE,
                                   digest, number, panel, read_csv, text)

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT.parent / "DOSSIER_SOUTENANCE_PFE"
TOTAL = 10
STATIC_MS, REPLAY_MS, REPLAY_STEP = 3500, 500, 5
SLOT = [0]


def base(_index, title, subtitle, footer):
    """Same layout as the original demo, with a counter over the ten scenes of this GIF."""
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 34, 94, 40), fill=BLUE)
    text(image, (110, 22), "PFE · DÉMONSTRATION TECHNIQUE", 23, MUTED, True)
    text(image, (60, 75), title, 48, WHITE, True)
    text(image, (60, 145), subtitle, 27, MUTED, max_width=1780)
    panel(image, (1740, 20, 1860, 64))
    text(image, (1774, 23), f"{SLOT[0] + 1:02d}/{TOTAL:02d}", 24, BLUE, True)
    draw.line((60, 968, 1860, 968), fill=LINE, width=2)
    text(image, (60, 989), footer, 23, MUTED, max_width=1790)
    return image


demo.base = base  # the reused scene functions look this name up at call time


def intro():
    image = base(0, "Caméras événementielles", "Détection 2D d’objets mobiles et estimation de profondeur stéréo",
                 "Résultats réels enregistrés · lecture hors ligne · aucune nouvelle inférence ni entraînement")
    for box, color, heading, lines in (
        ((60, 265, 930, 820), BLUE, "01   DÉTECTION 2D",
         ["DSEC-MOD · événements gauches", "Régions actives · SSDLite · Faster R-CNN", "Test officiel + essais à 3 graines"]),
        ((990, 265, 1860, 820), GREEN, "02   STÉRÉO ET PROFONDEUR",
         ["DSEC original · événements gauche/droite", "Rectification · StereoSGBM · reprojection Q",
          "Deux études de cas : zurich_city_04_e, thun_00_a"]),
    ):
        panel(image, box)
        x, y = box[0] + 34, box[1] + 35
        text(image, (x, y), heading, 34, color, True)
        for i, line in enumerate(lines):
            text(image, (x, y + 118 + i * 92), line, 31, max_width=800)
    text(image, (60, 869), "Deux expériences évaluées séparément", 40, WHITE, True)
    return image


def paste_figure(image, path, box):
    with Image.open(path) as figure:
        figure = figure.convert("RGB")
        width, height = box[2] - box[0], box[3] - box[1]
        scale = min(width / figure.width, height / figure.height)
        figure = figure.resize((round(figure.width * scale), round(figure.height * scale)), Image.Resampling.LANCZOS)
    panel(image, (box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12), "#FFFFFF")
    image.paste(figure, (box[0] + (width - figure.width) // 2, box[1] + (height - figure.height) // 2))


def controlled(paths, faster, ssd):
    image = base(0, "Essais contrôlés : architecture ou résolution ?",
                 "VALIDATION · zurich_city_00_a · 937 images · 3 graines par détecteur (42, 7, 123)",
                 "Postérieurs au test officiel, qui reste figé · contrôle Faster R-CNN 320×320 : une seule graine")
    paste_figure(image, paths["duel_figure"], (72, 230, 930, 770))
    paste_figure(image, paths["dispersion_figure"], (1002, 230, 1848, 770))
    text(image, (60, 815), f"Faster R-CNN 480×640 : {number(faster['AP50_mean_pct'])} % ± {number(faster['AP50_std_pct'])}"
         f"   ·   SSDLite 320×320 : {number(ssd['AP50_mean_pct'])} % ± {number(ssd['AP50_std_pct'])} d’AP50", 33, WHITE, True)
    text(image, (60, 880), "À entrée égale (320×320), les deux architectures obtiennent des F1 équivalentes.", 29, MUTED)
    return image


def stereo_sequences(rows):
    image = base(0, "Stéréo : deux séquences, mêmes paramètres",
                 "DSEC · fenêtre 50 ms · aucun réglage sur thun_00_a · résultats rapportés par séquence",
                 "MAE sur GT valide ∩ prédiction valide · 3PE = pixels avec erreur > 3 px · couverture = intersection valide / image")
    columns = ((90, "Séquence"), (640, "Timestamps"), (930, "MAE disparité"), (1240, "3PE"),
               (1450, "MAE profondeur"))
    for x, heading in columns:
        text(image, (x, 300), heading, 29, MUTED, True)
    for i, (sequence, color) in enumerate((("zurich_city_04_e", BLUE), ("thun_00_a", GREEN))):
        row = next(r for r in rows if r["sequence"] == sequence and int(r["window_ms"]) == 50)
        y = 400 + i * 190
        panel(image, (60, y - 18, 1860, y + 130))
        text(image, (90, y + 20), sequence, 38, color, True)
        text(image, (90, y + 80), f"couverture {number(row['intersection_pct'])} %", 25, MUTED)
        for x, value in ((640, row["evaluated_frames"]), (930, number(row["mae_px"]) + " px"),
                         (1240, number(row["3pe_pct"], 1) + " %"), (1450, number(row["depth_mae_m"]) + " m")):
            text(image, (x, y + 25), value, 46, color, True)
    text(image, (60, 860), "Deux études de cas, pas une performance générale : la scène change l’erreur.", 31, WHITE, True)
    return image


def closing(tests_passed):
    image = base(0, "Protocole et traçabilité", "CSV, figures, paramètres et audits sont réunis dans le dossier de soutenance",
                 "Lecture hors ligne de résultats archivés · aucune intégration détection/profondeur ni mesure de vitesse 3D revendiquée")
    for i, (value, label, color) in enumerate(((f"{tests_passed:,}".replace(",", " "), "tests logiciels réussis", BLUE),
                                               ("2 819", "images du test détection", ORANGE),
                                               ("2", "séquences stéréo (253 timestamps)", GREEN))):
        x = 60 + 610 * i
        panel(image, (x, 265, x + 580, 565))
        text(image, (x + 32, 308), value, 88, color, True)
        text(image, (x + 32, 450), label, 30, MUTED, max_width=520)
    for y, line in ((635, "Détection DSEC-MOD et stéréo DSEC évaluées séparément"),
                    (720, "3 graines par détecteur · une séquence de validation · limites conservées"),
                    (805, "À résolution égale, l’écart entre architectures est faible")):
        text(image, (60, y), line, 35, WHITE, True)
    return image


def frame(image):
    thumbnail = image.resize((960, 540), Image.Resampling.LANCZOS)
    return thumbnail.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def run(args):
    project = args.project.resolve()
    figures = FOLDER / "08_ESSAIS_CONTROLES/figures"
    paths = {
        "global_metrics": project / "results/metrics/phase5_detection_global.csv",
        "duel": project / "results/metrics/phase5_detector_duel.csv",
        "rpn": project / "results/metrics/phase4_rpn_diagnostic/coverage.csv",
        "checkpoint_arrays": project / "data/derived/dsec_mod/checkpoint_examples.npz",
        "checkpoint_report": project / "results/reports/phase4_real_preparation.json",
        "stereo_arrays": project / "data/derived/zurich_city_04_e/phase3/preview_50ms.npz",
        "stereo_sequences": project / "results/stereo_thun_00a_20261122/two_sequences/stereo_per_sequence.csv",
        "replay_gif": project / "results/figures/demo_ssdlite_vs_fasterrcnn_test.gif",
        "replay_frames": project / "results/reports/demo_ssdlite_vs_fasterrcnn_test_frames.csv",
        "faster_dispersion": project / "results/metrics/resolution320_comparison_20261122/seed_dispersion.csv",
        "ssdlite_dispersion": project / "results/metrics/ssdlite_seed123_comparison_20261123/seed_dispersion.csv",
        "duel_figure": figures / "duel_resolution_ap50.png",
        "dispersion_figure": figures / "dispersion_graines_faster_ssdlite.png",
    }
    sources = {key: {"path": path.as_posix().split("PFE 7/", 1)[-1], "sha256": digest(path)} for key, path in paths.items()}
    tests = [row for row in read_csv(paths["global_metrics"]) if row["split"] == "test"]
    records = read_csv(paths["replay_frames"])
    if len(records) != 150 or len(tests) != 3 or any(int(r["image_count"]) != 2819 for r in tests):
        raise ValueError("Unexpected archived test or replay counts")

    scenes = [("Deux expériences indépendantes", intro),
              ("Représentation événementielle", lambda: demo.channels(project)),
              ("Comparaison sur le test officiel", None),
              ("Résultats de détection", lambda: demo.detection_table(tests)),
              ("Essais contrôlés", lambda: controlled(paths, read_csv(paths["faster_dispersion"])[0],
                                                        read_csv(paths["ssdlite_dispersion"])[0])),
              ("Latence mesurée sur Tesla T4", lambda: demo.latency(read_csv(paths["duel"]))),
              ("Exemple stéréo réel", lambda: demo.stereo_example(project)),
              ("Stéréo sur deux séquences", lambda: stereo_sequences(read_csv(paths["stereo_sequences"]))),
              ("Diagnostic des petits objets", lambda: demo.rpn(read_csv(paths["rpn"]))),
              ("Protocole et traçabilité", lambda: closing(args.tests_passed))]
    frames, durations, chapters = [], [], []
    with Image.open(paths["replay_gif"]) as source:
        for index, (title, build) in enumerate(scenes):
            SLOT[0] = index
            start = sum(durations)
            if build is None:
                for offset in range(0, len(records), REPLAY_STEP):
                    source.seek(offset)
                    frames.append(frame(demo.replay(source.convert("RGB"), records[offset])))
                    durations.append(REPLAY_MS)
            else:
                frames.append(frame(build()))
                durations.append(STATIC_MS)
            chapters.append({"chapter": index + 1, "title": title, "start_seconds": start / 1000,
                             "duration_seconds": (sum(durations) - start) / 1000})
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False, disposal=2)
    copy = FOLDER / "01_DEMONSTRATION" / args.folder_name
    shutil.copy2(output, copy)
    evidence = {"status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_status": "REAL_RESULTS_TECHNICAL_REPLAY_NO_INFERENCE", "sources": sources,
                "frames": len(frames), "size": [960, 540], "duration_seconds": sum(durations) / 1000,
                "chapters": chapters, "tests_passed_displayed": args.tests_passed,
                "inference_calls": 0, "optimizer_updates": 0, "new_threshold_selection": False,
                "script_sha256": digest(__file__),
                "outputs": {output.name: {"sha256": digest(output), "bytes": output.stat().st_size},
                            f"DOSSIER_SOUTENANCE_PFE/01_DEMONSTRATION/{copy.name}": {"sha256": digest(copy)}}}
    args.evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"gif": str(output), "frames": len(frames), "duration_seconds": sum(durations) / 1000,
                      "bytes": output.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/demo_resultats_pfe_20261123.gif")
    parser.add_argument("--evidence", type=Path, default=ROOT / "results/reports/demo_resultats_pfe_20261123.json")
    parser.add_argument("--folder-name", default="demo_resultats_actualises.gif")
    parser.add_argument("--tests-passed", type=int, required=True)
    run(parser.parse_args())
