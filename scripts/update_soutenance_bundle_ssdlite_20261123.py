"""Add the three SSDLite seeds to 08_ESSAIS_CONTROLES of the jury folder.

Copies the SSDLite comparison CSV/JSON, audits, training curves and results
document; regenerates the duel figure with SSDLite over three seeds; adds a
seed-dispersion figure and an SSDLite AP50-per-epoch figure; extends the
readable table, the inventory, the HTML catalogue and the reading guide.
No inference, training or test evaluation. Run once, then
verify_soutenance_bundle.py checks the whole folder.
"""

import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from update_soutenance_bundle_20261122 import COMPARISON as FASTER, FOLDER, NEW, ROOT, digest, rows

SCRIPT = "scripts/update_soutenance_bundle_ssdlite_20261123.py"
SSD = "results/metrics/ssdlite_seed123_comparison_20261123"
TRIALS = {"ssdlite_reference": ("42", "results/metrics/ssdlite_reference_training_20261122"),
          "ssdlite_seed7": ("7", "results/metrics/ssdlite_seed7_training_20261123"),
          "ssdlite_seed123": ("123", "results/metrics/ssdlite_seed123_training_20261123")}
FASTER_SEEDS = {"faster_reference": "42", "faster_seed7": "7", "faster_seed123": "123"}

COPIES = [
    (f"{SSD}/comparison.csv", "csv/comparaison_ssdlite_3_graines.csv", "table", "SSDLite : métriques de validation (3 graines)"),
    (f"{SSD}/seed_dispersion.csv", "csv/dispersion_ssdlite_3_graines.csv", "table", "SSDLite : dispersion sur trois graines"),
    (f"{SSD}/epochs_ap50.csv", "csv/historique_ap50_ssdlite.csv", "table", "SSDLite : AP50 de validation par époque"),
    (f"{SSD}/verification.json", "preuves/verification_comparaison_ssdlite.json", "proof", "Vérification de la comparaison SSDLite"),
    *[(f"{folder}/audit.json", f"preuves/audit_{trial}.json", "proof", f"Audit {trial}") for trial, (_, folder) in TRIALS.items()],
    *[(f"{folder}/training_curves.png", f"figures/courbes_{trial}.png", "figure", f"Courbes {trial}")
      for trial, (_, folder) in TRIALS.items()],
    ("docs/SSDLITE_REFERENCE_RESULTATS.md", "documentation/SSDLITE_REFERENCE_RESULTATS.md.txt", "documentation",
     "Essais SSDLite (référence et graines)"),
]

README_TEXT = """ESSAIS CONTRÔLÉS (validation, après le test officiel)

Essais reçus du 19 au 23 novembre, tous sur la même séquence de validation
(zurich_city_00_a, 937 images), avec les mêmes données, versions et GPU (Tesla T4).
Faster R-CNN : 3 graines à 480×640, contrôle 320×320, petites ancres.
SSDLite320 : 3 graines (42, 7, 123).

TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv : précision, rappel, F1, AP50 et AP50 par taille.
figures/duel_resolution_ap50.png : Faster R-CNN 480×640 (3 graines), Faster R-CNN 320×320, SSDLite320 (3 graines).
figures/dispersion_graines_faster_ssdlite.png : AP50 de chaque graine pour les deux modèles.
figures/ap50_par_epoque_essais.png : AP50 de validation à chaque époque (Faster R-CNN).
figures/ap50_par_epoque_ssdlite.png : AP50 de validation à chaque époque (SSDLite).
csv/ : CSV d'origine (comparaisons, dispersion des graines, époques, pertes).
preuves/ : audits des runs et vérification des comparaisons.
documentation/ : protocoles, résultats et audits (copies .md.txt).

Ces essais ne modifient ni le modèle officiel, ni ses seuils, ni les chiffres du test officiel.
Une seule séquence de validation ; une seule graine pour le contrôle Faster R-CNN 320×320.
"""


def pct(value):
    return 100 * float(value)


def ssd_rows():
    return {r["method"]: r for r in rows(ROOT / SSD / "comparison.csv")}


def extend_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    for trial, row in ssd_rows().items():
        table.append({"essai": trial, "description": f"SSDLite 320×320 · seed {TRIALS[trial][0]}",
                      "entree": "320x320", "seuil_score": row["score_threshold"],
                      "precision_pct": f"{pct(row['precision']):.2f}", "rappel_pct": f"{pct(row['recall']):.2f}",
                      "F1_pct": f"{pct(row['F1']):.2f}", "AP50_pct": f"{pct(row['AP50']):.2f}",
                      "AP50_petits_pct": f"{pct(row['small_AP50']):.2f}", "AP50_moyens_pct": f"{pct(row['medium_AP50']):.2f}",
                      "AP50_grands_pct": f"{pct(row['large_AP50']):.2f}",
                      "TP_petits_moyens_grands": f"{row['small_TP']}/{row['medium_TP']}/{row['large_TP']}",
                      "split": "validation (937 images)"})
    dispersion = rows(ROOT / SSD / "seed_dispersion.csv")[0]
    table.append({"essai": "ssdlite_moyenne_3_graines", "description": "SSDLite 320×320 · moyenne ± écart-type (seeds 7, 42, 123)",
                  "entree": "320x320", "seuil_score": "0.2",
                  **{f"{k}_pct": f"{float(dispersion[f'{v}_mean_pct']):.2f} ± {float(dispersion[f'{v}_std_pct']):.2f}"
                     for k, v in (("precision", "precision"), ("rappel", "recall"), ("F1", "F1"), ("AP50", "AP50"))},
                  "AP50_petits_pct": "", "AP50_moyens_pct": "", "AP50_grands_pct": "", "TP_petits_moyens_grands": "",
                  "split": "validation (937 images)"})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def style(ax, title, ylabel="AP50 validation (%)"):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)


def figures(folder):
    faster = {r["method"]: r for r in rows(ROOT / FASTER / "comparison.csv")}
    fdisp = rows(ROOT / FASTER / "seed_dispersion.csv")[0]
    ssd = ssd_rows()
    sdisp = rows(ROOT / SSD / "seed_dispersion.csv")[0]
    fseeds = [pct(faster[k]["AP50"]) for k in FASTER_SEEDS]
    sseeds = [pct(ssd[k]["AP50"]) for k in TRIALS]
    subtitle = "Validation zurich_city_00_a, 937 images, IoU ≥ 0,50"

    bars = [("Faster R-CNN\n480×640\n(3 graines)", float(fdisp["AP50_mean_pct"]), float(fdisp["AP50_std_pct"]), "#2f6fb0", fseeds),
            ("Faster R-CNN\n320×320\n(1 graine)", pct(faster["faster_resolution320"]["AP50"]), None, "#7aa7d6", None),
            ("SSDLite\n320×320\n(3 graines)", float(sdisp["AP50_mean_pct"]), float(sdisp["AP50_std_pct"]), "#c9772b", sseeds)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i, (label, value, error, color, seeds) in enumerate(bars):
        ax.bar(i, value, color=color, width=.62, yerr=error, capsize=6 if error else 0)
        text = f"{value:.2f} %".replace(".", ",") + (f"\n± {error:.2f} pt".replace(".", ",") if error else "")
        ax.text(i, max([value + (error or 0)] + (seeds or [])) + .5, text, ha="center", va="bottom", fontsize=11)
        if seeds:
            ax.scatter([i] * len(seeds), seeds, color="#0d2c4f", zorder=3, s=22,
                       label="Graines individuelles" if i == 0 else None)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars])
    ax.set_ylim(0, max(fseeds) + 6)
    style(ax, "Duel des détecteurs : effet de la résolution d'entrée\n" + subtitle)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(folder / "figures/duel_resolution_ap50.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    markers = {"42": "o", "7": "s", "123": "^"}
    for x, (name, values, seeds, color) in enumerate((
            ("Faster R-CNN 480×640", fseeds, list(FASTER_SEEDS.values()), "#2f6fb0"),
            ("SSDLite 320×320", sseeds, [s for s, _ in TRIALS.values()], "#c9772b"))):
        mean = sum(values) / len(values)
        ax.hlines(mean, x - .25, x + .25, color=color, linewidth=2.5)
        ax.text(x + .3, mean, f"moyenne {mean:.2f} %".replace(".", ","), va="center", fontsize=10, color=color)
        for value, seed in zip(values, seeds):
            ax.scatter(x, value, color=color, marker=markers[seed], s=70, zorder=3, edgecolor="#0d2c4f",
                       label=f"seed {seed}" if x == 0 else None)
        ax.text(x, max(values) + .9, f"étendue {max(values) - min(values):.2f} pt".replace(".", ","), ha="center", fontsize=10)
    ax.set_xticks([0, 1], ["Faster R-CNN\n480×640", "SSDLite\n320×320"])
    ax.set_xlim(-.6, 1.9)
    ax.set_ylim(0, max(fseeds) + 4)
    style(ax, "AP50 de validation par graine aléatoire\n" + subtitle)
    ax.legend(frameon=False, loc="upper right", title="Graine")
    fig.savefig(folder / "figures/dispersion_graines_faster_ssdlite.png", dpi=160)
    plt.close(fig)

    epochs = rows(ROOT / SSD / "epochs_ap50.csv")
    x = [int(float(r["epoch"])) for r in epochs]
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    for trial, line in zip(TRIALS, ("-", "--", ":")):
        ax.plot(x, [float(r[f"{trial}_AP50_pct"]) for r in epochs], color="#c9772b", linestyle=line, marker="o",
                label=f"SSDLite 320×320 · seed {TRIALS[trial][0]}")
    ax.plot(x, [float(r["historical_ssdlite_trial01_lr0p005_AP50_pct"]) for r in epochs], color="#888888",
            linestyle="-.", marker="o", label="SSDLite 320×320 · essai historique (seed 42)")
    ax.set_xticks(x)
    ax.set_xlabel("Époque")
    ax.set_ylim(0, 8)
    style(ax, "SSDLite : AP50 de validation enregistré à chaque époque (GPU T4)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    fig.savefig(folder / "figures/ap50_par_epoque_ssdlite.png", dpi=160)
    plt.close(fig)


def entry(source, destination, kind, title, identical):
    path = FOLDER / destination
    return {"source_relative": source, "destination_relative": destination, "bytes": path.stat().st_size,
            "sha256": digest(path), "category": NEW, "kind": kind, "title": title, "split": "validation",
            "byte_identical_copy": identical}


def update_html(new_rows):
    path = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = path.read_text(encoding="utf-8")
    if "dispersion_graines_faster_ssdlite.png" in text:
        raise ValueError("HTML already lists the SSDLite seeds")
    kinds = {".csv": "CSV", ".json": "JSON", ".png": "PNG", ".txt": "TXT"}
    items = "\n".join(
        f'<li><span class="file-kind">{kinds.get(Path(r["destination_relative"]).suffix, "FILE")}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(Path(r["destination_relative"]).name)}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in new_rows)
    text = text.replace("<!-- RESOURCE_CATALOG_END -->",
                        f'<details class="resource-group"><summary>Essais contrôlés : trois graines SSDLite <span class="count">'
                        f'({len(new_rows)})</span></summary><ul>\n{items}\n</ul></details>\n<!-- RESOURCE_CATALOG_END -->', 1)
    old = ("<p>À entrée égale (320×320), Faster R-CNN et SSDLite obtiennent des AP50 proches ; à 480×640, Faster R-CNN "
           "atteint 17,45 % ± 1,55 sur trois seeds. Le test officiel est inchangé.</p>")
    if text.count(old) != 1:
        raise ValueError("Unexpected duel card text")
    text = text.replace(old, "<p>À entrée égale (320×320), Faster R-CNN (7,67 %) et SSDLite (6,01 % ± 0,63 sur trois graines) "
                             "obtiennent des AP50 proches ; à 480×640, Faster R-CNN atteint 17,45 % ± 1,55 sur trois graines. "
                             "Le test officiel est inchangé.</p>")
    figure = f"{NEW}/figures/dispersion_graines_faster_ssdlite.png"
    card = (f'<article class="card"><a class="image" href="{figure}" target="_blank" rel="noopener"><img src="{figure}" '
            'alt="AP50 de validation de chaque graine pour Faster R-CNN et SSDLite" loading="lazy"></a>'
            '<div class="content"><span class="tag">Validation · essais contrôlés</span><h3>Variabilité entre graines</h3>'
            '<p>Trois entraînements par modèle (graines 42, 7, 123) : Faster R-CNN 15,80 à 18,88 %, '
            'SSDLite 5,50 à 6,72 % d\'AP50.</p><div class="links">'
            f'<a href="{NEW}/csv/dispersion_ssdlite_3_graines.csv">Dispersion SSDLite</a>'
            f'<a href="{NEW}/csv/dispersion_3_seeds.csv">Dispersion Faster R-CNN</a>'
            '</div></div></article>\n</div>\n</section>\n\n<section class="section" id="extraits">')
    marker = '</div>\n</section>\n\n<section class="section" id="extraits">'
    if text.count(marker) != 1:
        raise ValueError("Unexpected HTML results-section layout")
    path.write_text(text.replace(marker, card, 1), encoding="utf-8")


def update_guides():
    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    replacements = [
        ("même modèle à 320×320 = 7,67 % ; SSDLite320 = 6,31 %.",
         "même modèle à 320×320 = 7,67 % ; SSDLite320 = 6,01 % ± 0,63 sur 3 graines."),
        ("Essais contrôlés du 19 au 22 novembre : 3 seeds Faster R-CNN, contrôle 320×320, ",
         "Essais contrôlés du 19 au 23 novembre : 3 seeds Faster R-CNN, 3 graines SSDLite, contrôle 320×320, "),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError("Unexpected guide layout: " + old)
        text = text.replace(old, new)
    guide.write_text(text, encoding="utf-8")
    quick = FOLDER / "00_DEMARRAGE_RAPIDE.txt"
    quick.write_text(quick.read_text(encoding="utf-8").rstrip("\n") +
                     f"\nMise à jour du 23 novembre : trois graines SSDLite et nouvelles figures dans {NEW}/.\n",
                     encoding="utf-8")


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"].endswith("dispersion_graines_faster_ssdlite.png") for r in inventory["files"]):
        raise FileExistsError("The SSDLite update was already applied")
    refreshed = []
    for row in inventory["files"]:
        source = ROOT / row["source_relative"] if row.get("source_relative") else None
        if row["byte_identical_copy"] and source and source.is_file() and digest(source) != row["sha256"]:
            shutil.copy2(source, FOLDER / row["destination_relative"])
            row.update(bytes=source.stat().st_size, sha256=digest(source))
            refreshed.append(row["destination_relative"])
    target = FOLDER / NEW
    new_rows = []
    for source, destination, kind, title in COPIES:
        shutil.copy2(ROOT / source, target / destination)
        new_rows.append(entry(source, f"{NEW}/{destination}", kind, title, True))
    extend_table(target / "TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv")
    figures(target)
    (target / "LIRE_CE_DOSSIER.txt").write_text(README_TEXT, encoding="utf-8")
    regenerated = {f"{NEW}/{name}" for name in ("TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv", "figures/duel_resolution_ap50.png",
                                                "LIRE_CE_DOSSIER.txt")}
    for row in inventory["files"]:
        if row["destination_relative"] in regenerated:
            path = FOLDER / row["destination_relative"]
            row.update(bytes=path.stat().st_size, sha256=digest(path), source_relative=SCRIPT)
    for destination, title in (("figures/dispersion_graines_faster_ssdlite.png", "AP50 par graine : Faster R-CNN et SSDLite"),
                               ("figures/ap50_par_epoque_ssdlite.png", "SSDLite : AP50 par époque")):
        new_rows.append(entry(SCRIPT, f"{NEW}/{destination}", "figure", title, False))
    inventory["files"].extend(new_rows)
    inventory.update(copied_files=sum(r["byte_identical_copy"] for r in inventory["files"]),
                     total_files=len(inventory["files"]), total_bytes=sum(r["bytes"] for r in inventory["files"]),
                     updated_utc=datetime.now(timezone.utc).isoformat(),
                     update_ssdlite_20261123={"script": SCRIPT, "refreshed_copies": refreshed, "added": len(new_rows),
                                              "regenerated": sorted(regenerated),
                                              "scope": "Validation-only SSDLite seeds; official test unchanged"})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_html(new_rows)
    update_guides()
    print(json.dumps({"refreshed": refreshed, "added": len(new_rows), "regenerated": sorted(regenerated)},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
