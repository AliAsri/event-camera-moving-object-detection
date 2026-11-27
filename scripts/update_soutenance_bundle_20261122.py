"""Add the controlled trials (seeds, resolution control) to the jury folder.

Refreshes byte-identical copies whose project source changed, adds the folder
08_ESSAIS_CONTROLES (copied CSV/JSON/docs plus a readable table and two figures
generated from the archived CSVs), extends inventaire_copies.json, the HTML
catalogue and the reading guide. No inference, training or test evaluation.
Run once; verify_soutenance_bundle.py then checks the whole folder.
"""

import csv
from datetime import datetime, timezone
from hashlib import sha256
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT.parent / "DOSSIER_SOUTENANCE_PFE"
NEW = "08_ESSAIS_CONTROLES"
SCRIPT = "scripts/update_soutenance_bundle_20261122.py"
COMPARISON = "results/metrics/resolution320_comparison_20261122"
SSD_ROW_SOURCE = "results/metrics/extension15_comparison_20261116/comparison.csv"

COPIES = [  # (source in project, destination in folder, kind, title)
    (f"{COMPARISON}/comparison.csv", "csv/comparaison_essais_controles.csv", "table", "Essais contrôlés : métriques de validation"),
    (f"{COMPARISON}/seed_dispersion.csv", "csv/dispersion_3_seeds.csv", "table", "Dispersion sur trois seeds"),
    (f"{COMPARISON}/epochs_ap50.csv", "csv/historique_ap50_par_epoque.csv", "table", "AP50 de validation par époque"),
    (f"{COMPARISON}/verification.json", "preuves/verification_comparaison.json", "proof", "Vérification de la comparaison"),
    ("results/metrics/same_protocol_run_variation_20261119/same_protocol_ap50.csv", "csv/ecart_meme_protocole.csv", "table", "Écart entre deux runs au même protocole"),
    ("results/metrics/loss_components_diagnostic_20261119/train/loss_components.csv", "csv/diagnostic_pertes_train.csv", "table", "Composantes de perte (train)"),
    ("results/metrics/loss_components_diagnostic_20261119/validation/loss_components.csv", "csv/diagnostic_pertes_validation.csv", "table", "Composantes de perte (validation)"),
    ("results/metrics/reference_training_20261119/audit.json", "preuves/audit_faster_reference.json", "proof", "Audit faster_reference"),
    ("results/metrics/seed7_training_20261121/audit.json", "preuves/audit_faster_seed7.json", "proof", "Audit faster_seed7"),
    ("results/metrics/seed123_training_20261121/audit.json", "preuves/audit_faster_seed123.json", "proof", "Audit faster_seed123"),
    ("results/metrics/resolution320_training_20261122/audit.json", "preuves/audit_faster_resolution320.json", "proof", "Audit faster_resolution320"),
    ("results/metrics/reference_training_20261119/training_curves.png", "figures/courbes_faster_reference.png", "figure", "Courbes faster_reference"),
    ("results/metrics/seed7_training_20261121/training_curves.png", "figures/courbes_faster_seed7.png", "figure", "Courbes faster_seed7"),
    ("results/metrics/seed123_training_20261121/training_curves.png", "figures/courbes_faster_seed123.png", "figure", "Courbes faster_seed123"),
    ("results/metrics/resolution320_training_20261122/training_curves.png", "figures/courbes_faster_resolution320.png", "figure", "Courbes faster_resolution320"),
    ("docs/FASTER_RESOLUTION320_RESULTATS.md", "documentation/FASTER_RESOLUTION320_RESULTATS.md.txt", "documentation", "Contrôle architecture / résolution"),
    ("docs/FASTER_SEEDS_DISPERSION.md", "documentation/FASTER_SEEDS_DISPERSION.md.txt", "documentation", "Dispersion sur trois seeds"),
    ("docs/FASTER_SEED7_RESULTATS.md", "documentation/FASTER_SEED7_RESULTATS.md.txt", "documentation", "Essai seed 7"),
    ("docs/FASTER_REFERENCE_COMPLETE_RESULTATS.md", "documentation/FASTER_REFERENCE_COMPLETE_RESULTATS.md.txt", "documentation", "Référence fraîche complète"),
    ("docs/INSTRUMENTATION_PERTES.md", "documentation/INSTRUMENTATION_PERTES.md.txt", "documentation", "Instrumentation des pertes"),
    ("docs/AUDIT_APPROFONDI_2026-11-19.md", "documentation/AUDIT_APPROFONDI_2026-11-19.md.txt", "documentation", "Audit du 19 novembre"),
    ("docs/AUDIT_APPROFONDI_2026-11-21.md", "documentation/AUDIT_APPROFONDI_2026-11-21.md.txt", "documentation", "Audit du 21 novembre"),
]

LABELS = {"faster_reference": "Faster R-CNN 480×640 · seed 42", "faster_seed7": "Faster R-CNN 480×640 · seed 7",
          "faster_seed123": "Faster R-CNN 480×640 · seed 123", "faster_small_anchors": "Faster R-CNN 480×640 · petites ancres",
          "faster_resolution320": "Faster R-CNN 320×320", "ssdlite320_lr0p005": "SSDLite 320×320 (historique)"}

README_TEXT = """ESSAIS CONTRÔLÉS (validation, après le test officiel)

Essais Faster R-CNN reçus du 19 au 22 novembre, tous sur la même séquence de validation
(zurich_city_00_a, 937 images), avec les mêmes données, versions et GPU (Tesla T4).

TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv : précision, rappel, F1, AP50 et AP50 par taille.
figures/duel_resolution_ap50.png : 3 seeds à 480×640, contrôle 320×320 et SSDLite320.
figures/ap50_par_epoque_essais.png : AP50 de validation à chaque époque.
csv/ : CSV d'origine (comparaison, dispersion des seeds, époques, pertes).
preuves/ : audits des runs et vérification de la comparaison.
documentation/ : protocoles, résultats et audits (copies .md.txt).

Ces essais ne modifient ni le modèle officiel, ni ses seuils, ni les chiffres du test officiel.
Une seule séquence de validation ; une seule seed pour le contrôle 320×320 et pour SSDLite.
"""


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def readable_table(destination):
    controlled = rows(ROOT / COMPARISON / "comparison.csv")
    ssd = [r for r in rows(ROOT / SSD_ROW_SOURCE) if r["method"] == "ssdlite320_lr0p005"]
    resolution = {"faster_resolution320": "320x320", "ssdlite320_lr0p005": "320x320"}
    table = []
    for row in controlled + ssd:
        pct = lambda key: f"{100 * float(row[key]):.2f}" if row.get(key) not in (None, "") else ""
        table.append({"essai": row["method"], "description": LABELS[row["method"]],
                      "entree": resolution.get(row["method"], "480x640"), "seuil_score": row["score_threshold"],
                      "precision_pct": pct("precision"), "rappel_pct": pct("recall"), "F1_pct": pct("F1"),
                      "AP50_pct": pct("AP50"), "AP50_petits_pct": pct("small_AP50"),
                      "AP50_moyens_pct": pct("medium_AP50"), "AP50_grands_pct": pct("large_AP50"),
                      "TP_petits_moyens_grands": f"{row['small_TP']}/{row['medium_TP']}/{row['large_TP']}",
                      "split": "validation (937 images)"})
    dispersion = rows(ROOT / COMPARISON / "seed_dispersion.csv")[0]
    table.append({"essai": "moyenne_3_seeds", "description": "Faster R-CNN 480×640 · moyenne ± écart-type (seeds 7, 42, 123)",
                  "entree": "480x640", "seuil_score": "0.5",
                  **{f"{k}_pct": f"{float(dispersion[f'{v}_mean_pct']):.2f} ± {float(dispersion[f'{v}_std_pct']):.2f}"
                     for k, v in (("precision", "precision"), ("rappel", "recall"), ("F1", "F1"), ("AP50", "AP50"))},
                  "AP50_petits_pct": "", "AP50_moyens_pct": "", "AP50_grands_pct": "", "TP_petits_moyens_grands": "",
                  "split": "validation (937 images)"})
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def figures(folder):
    controlled = {r["method"]: r for r in rows(ROOT / COMPARISON / "comparison.csv")}
    ssd = next(r for r in rows(ROOT / SSD_ROW_SOURCE) if r["method"] == "ssdlite320_lr0p005")
    seeds = [100 * float(controlled[k]["AP50"]) for k in ("faster_reference", "faster_seed7", "faster_seed123")]
    dispersion = rows(ROOT / COMPARISON / "seed_dispersion.csv")[0]
    mean, std = float(dispersion["AP50_mean_pct"]), float(dispersion["AP50_std_pct"])
    bars = [("Faster R-CNN\n480×640\n(3 seeds)", mean, std, "#2f6fb0"),
            ("Faster R-CNN\n320×320", 100 * float(controlled["faster_resolution320"]["AP50"]), None, "#7aa7d6"),
            ("SSDLite\n320×320", 100 * float(ssd["AP50"]), None, "#c9772b")]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i, (label, value, error, color) in enumerate(bars):
        ax.bar(i, value, color=color, width=.62, yerr=error, capsize=6 if error else 0)
        label_text = f"{value:.2f} %".replace(".", ",") + (f"\n± {error:.2f} pt".replace(".", ",") if error else "")
        ax.text(i, value + (error or 0) + .5, label_text, ha="center", va="bottom", fontsize=11)
    ax.scatter([0] * 3, seeds, color="#0d2c4f", zorder=3, s=22, label="Seeds individuelles")
    ax.set_xticks(range(len(bars)), [b[0] for b in bars])
    ax.set_ylabel("AP50 validation (%)")
    ax.set_ylim(0, max(seeds) + 6)
    ax.set_title("Duel des détecteurs : effet de la résolution d'entrée\nValidation zurich_city_00_a, 937 images, IoU ≥ 0,50")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(folder / "figures/duel_resolution_ap50.png", dpi=160)
    plt.close(fig)

    epochs = rows(ROOT / COMPARISON / "epochs_ap50.csv")
    styles = {"faster_reference": ("#2f6fb0", "-"), "faster_seed7": ("#2f6fb0", "--"),
              "faster_seed123": ("#2f6fb0", ":"), "faster_small_anchors": ("#3c8d5a", "-"),
              "faster_resolution320": ("#7aa7d6", "-"), "historical_trial02_lr0p001": ("#888888", "-.")}
    names = {**LABELS, "historical_trial02_lr0p001": "Faster R-CNN 480×640 · essai historique (seed 42)"}
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    x = [int(float(r["epoch"])) for r in epochs]
    for key, (color, line) in styles.items():
        column = f"{key}_AP50_pct"
        if column in epochs[0]:
            ax.plot(x, [float(r[column]) for r in epochs], color=color, linestyle=line, marker="o", label=names[key])
    ax.set_xticks(x)
    ax.set_xlabel("Époque")
    ax.set_ylabel("AP50 validation (%)")
    ax.set_title("AP50 de validation enregistré à chaque époque (GPU T4)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    fig.savefig(folder / "figures/ap50_par_epoque_essais.png", dpi=160)
    plt.close(fig)


def entry(source, destination, kind, title, identical):
    path = FOLDER / destination
    return {"source_relative": source, "destination_relative": destination, "bytes": path.stat().st_size,
            "sha256": digest(path), "category": NEW if destination.startswith(NEW) else destination.split("/")[0],
            "kind": kind, "title": title, "split": "validation", "byte_identical_copy": identical}


def update_html(new_rows, card_figure):
    path = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = path.read_text(encoding="utf-8")
    if NEW in text:
        raise ValueError("HTML already lists the controlled trials")
    kinds = {".csv": "CSV", ".json": "JSON", ".png": "PNG", ".txt": "TXT"}
    items = "\n".join(
        f'<li><span class="file-kind">{kinds.get(Path(r["destination_relative"]).suffix, "FILE")}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(Path(r["destination_relative"]).name)}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in new_rows)
    group = (f'<details class="resource-group"><summary>Essais contrôlés : seeds et résolution <span class="count">'
             f'({len(new_rows)})</span></summary><ul>\n{items}\n</ul></details>\n<!-- RESOURCE_CATALOG_END -->')
    text = text.replace("<!-- RESOURCE_CATALOG_END -->", group, 1)
    card = (f'<article class="card"><a class="image" href="{card_figure}" target="_blank" rel="noopener"><img src="{card_figure}" '
            'alt="AP50 de validation : Faster R-CNN 480×640 sur trois seeds, Faster R-CNN 320×320 et SSDLite 320×320" loading="lazy"></a>'
            '<div class="content"><span class="tag">Validation · essais contrôlés</span><h3>Architecture ou résolution ?</h3>'
            '<p>À entrée égale (320×320), Faster R-CNN et SSDLite obtiennent des AP50 proches ; à 480×640, Faster R-CNN '
            'atteint 17,45 % ± 1,55 sur trois seeds. Le test officiel est inchangé.</p><div class="links">'
            f'<a href="{NEW}/TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv">Tableau des essais</a><a href="#fichiers">Sources et audits</a>'
            '</div></div></article>\n</div>\n</section>\n\n<section class="section" id="extraits">')
    marker = '</div>\n</section>\n\n<section class="section" id="extraits">'
    if text.count(marker) != 1:
        raise ValueError("Unexpected HTML results-section layout")
    path.write_text(text.replace(marker, card, 1), encoding="utf-8")


def update_guides():
    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    row = "| `07_PROTOCOLES_ET_REPRODUCTIBILITE` | Configurations, notebooks techniques, documentation, empreintes et limites. |\n"
    added = (row + f"| `{NEW}` | Essais contrôlés du 19 au 22 novembre : 3 seeds Faster R-CNN, contrôle 320×320, "
             "petites ancres, pertes, audits. Validation uniquement. |\n")
    if text.count(row) != 1:
        raise ValueError("Unexpected guide layout")
    text = text.replace(row, added)
    definition = "- **Vitesse 3D** : aucune mesure ni validation de vitesse 3D n'est présentée.\n"
    if text.count(definition) != 1:
        raise ValueError("Unexpected guide definitions")
    text = text.replace(definition, definition + (
        "- **Essais contrôlés (validation)** : Faster R-CNN 480×640 = AP50 17,45 % ± 1,55 sur 3 seeds ; "
        "même modèle à 320×320 = 7,67 % ; SSDLite320 = 6,31 %. Une séquence de validation, postérieurs au test "
        f"officiel, qui reste figé. Voir `{NEW}/TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv`.\n"))
    guide.write_text(text, encoding="utf-8")
    quick = FOLDER / "00_DEMARRAGE_RAPIDE.txt"
    quick.write_text(quick.read_text(encoding="utf-8").rstrip("\n") +
                     f"\n\nMise à jour du 22 novembre : essais contrôlés (seeds, résolution) dans {NEW}/.\n",
                     encoding="utf-8")


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"].startswith(NEW) for r in inventory["files"]):
        raise FileExistsError("The controlled-trial update was already applied")
    refreshed = []
    for row in inventory["files"]:
        if not row.get("source_relative"):
            continue
        source = ROOT / row["source_relative"]
        if row["byte_identical_copy"] and source.is_file() and digest(source) != row["sha256"]:
            shutil.copy2(source, FOLDER / row["destination_relative"])
            row.update(bytes=source.stat().st_size, sha256=digest(source))
            refreshed.append(row["destination_relative"])
    target = FOLDER / NEW
    for sub in ("csv", "preuves", "figures", "documentation"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    new_rows = []
    for source, destination, kind, title in COPIES:
        shutil.copy2(ROOT / source, target / destination)
        new_rows.append(entry(source, f"{NEW}/{destination}", kind, title, True))
    readable_table(target / "TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv")
    figures(target)
    (target / "LIRE_CE_DOSSIER.txt").write_text(README_TEXT, encoding="utf-8")
    for destination, kind, title in (("TABLEAU_ESSAIS_CONTROLES_LISIBLE.csv", "table", "Tableau lisible des essais contrôlés"),
                                     ("figures/duel_resolution_ap50.png", "figure", "Duel : effet de la résolution"),
                                     ("figures/ap50_par_epoque_essais.png", "figure", "AP50 par époque des essais"),
                                     ("LIRE_CE_DOSSIER.txt", "readme", "Guide du dossier 08")):
        new_rows.append(entry(SCRIPT, f"{NEW}/{destination}", kind, title, False))
    inventory["files"].extend(new_rows)
    inventory.update(copied_files=sum(r["byte_identical_copy"] for r in inventory["files"]),
                     total_files=len(inventory["files"]), total_bytes=sum(r["bytes"] for r in inventory["files"]),
                     updated_utc=datetime.now(timezone.utc).isoformat(),
                     update_20261122={"script": SCRIPT, "refreshed_copies": refreshed, "added": len(new_rows),
                                      "scope": "Validation-only controlled trials; official test unchanged"})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_html(new_rows, f"{NEW}/figures/duel_resolution_ap50.png")
    update_guides()
    print(json.dumps({"refreshed": refreshed, "added": len(new_rows)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
