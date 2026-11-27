"""Add the second stereo case study (thun_00_a) to the jury folder.

Byte-identical copies under 03_STEREO_PROFONDEUR/seconde_sequence_thun_00_a/,
inventory rows, one HTML catalogue group and one card, and a guide line.
No new computation. verify_soutenance_bundle.py then checks the folder.
"""

import html
import json
from pathlib import Path
import shutil

from update_soutenance_bundle_20261122 import FOLDER, ROOT, digest

SUB = "03_STEREO_PROFONDEUR/seconde_sequence_thun_00_a"
RUN = "results/stereo_thun_00a_20261122"
COPIES = [
    (f"{RUN}/two_sequences/stereo_per_sequence.csv", "stereo_par_sequence_zurich_thun.csv", "table", "Stéréo par séquence (zurich, thun)"),
    (f"{RUN}/metrics/phase3_sequence_metrics.csv", "csv/thun_00_a_sequence_metrics.csv", "table", "thun_00_a : métriques par fenêtre"),
    (f"{RUN}/metrics/phase3_per_timestamp.csv", "csv/thun_00_a_per_timestamp.csv", "table", "thun_00_a : métriques par timestamp"),
    (f"{RUN}/metrics/phase3_depth_bins.csv", "csv/thun_00_a_depth_bins.csv", "table", "thun_00_a : tranches de profondeur"),
    (f"{RUN}/figures/phase3_stereo_depth_real.png", "figures/thun_00_a_stereo_depth_real.png", "figure", "thun_00_a : SGBM, disparité et profondeur"),
    (f"{RUN}/figures/phase3_validity_masks_real.png", "figures/thun_00_a_validity_masks_real.png", "figure", "thun_00_a : masques de validité"),
    (f"{RUN}/reports/phase3_metadata.json", "preuves/thun_00_a_metadata.json", "proof", "thun_00_a : métadonnées du run"),
    (f"{RUN}/two_sequences/provenance.json", "preuves/provenance_deux_sequences.json", "proof", "Provenance du tableau par séquence"),
    ("results/reports/dsec_download_manifest_thun_00_a.json", "preuves/dsec_download_manifest_thun_00_a.json", "proof", "Manifeste du téléchargement officiel"),
    ("configs/phase3_stereo_thun_00_a.json", "preuves/phase3_stereo_thun_00_a.json", "proof", "Configuration (paramètres identiques)"),
    ("docs/STEREO_SECONDE_SEQUENCE.md", "documentation/STEREO_SECONDE_SEQUENCE.md.txt", "documentation", "Seconde séquence stéréo"),
]


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"].startswith(SUB) for r in inventory["files"]):
        raise FileExistsError("thun_00_a is already in the jury folder")
    rows = []
    for source, destination, kind, title in COPIES:
        target = FOLDER / SUB / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / source, target)
        rows.append({"source_relative": source, "destination_relative": f"{SUB}/{destination}",
                     "bytes": target.stat().st_size, "sha256": digest(target), "category": "03_STEREO_PROFONDEUR",
                     "kind": kind, "title": title, "split": "train_case_study", "byte_identical_copy": True})
    inventory["files"].extend(rows)
    inventory.update(copied_files=sum(r["byte_identical_copy"] for r in inventory["files"]),
                     total_files=len(inventory["files"]), total_bytes=sum(r["bytes"] for r in inventory["files"]),
                     update_stereo_20261122={"script": "scripts/update_soutenance_bundle_stereo_20261122.py",
                                             "added": len(rows)})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    page = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = page.read_text(encoding="utf-8")
    kinds = {".csv": "CSV", ".json": "JSON", ".png": "PNG", ".txt": "TXT"}
    items = "\n".join(
        f'<li><span class="file-kind">{kinds.get(Path(r["destination_relative"]).suffix, "FILE")}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(Path(r["destination_relative"]).name)}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in rows)
    text = text.replace("<!-- RESOURCE_CATALOG_END -->",
                        f'<details class="resource-group"><summary>Stéréo : seconde séquence thun_00_a <span class="count">'
                        f'({len(rows)})</span></summary><ul>\n{items}\n</ul></details>\n<!-- RESOURCE_CATALOG_END -->', 1)
    figure = f"{SUB}/figures/thun_00_a_stereo_depth_real.png"
    card = (f'<article class="card"><a class="image" href="{figure}" target="_blank" rel="noopener"><img src="{figure}" '
            'alt="Exemple réel thun_00_a : représentations stéréo, disparité SGBM, erreur et profondeur" loading="lazy"></a>'
            '<div class="content"><span class="tag">DSEC · seconde étude de cas</span><h3>Stéréo sur thun_00_a</h3>'
            '<p>Mêmes paramètres SGBM que <code>zurich_city_04_e</code>, aucun réglage sur cette séquence. '
            'Résultats rapportés par séquence, sans moyenne générale.</p><div class="links">'
            f'<a href="{SUB}/stereo_par_sequence_zurich_thun.csv">Tableau par séquence</a><a href="#fichiers">Sources</a>'
            '</div></div></article>\n</div>\n</section>\n\n<section class="section" id="extraits">')
    marker = '</div>\n</section>\n\n<section class="section" id="extraits">'
    if text.count(marker) != 1:
        raise ValueError("Unexpected HTML results-section layout")
    page.write_text(text.replace(marker, card, 1), encoding="utf-8")

    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    old = "- **Stéréo** : étude de cas `zurich_city_04_e`, 134 timestamps et fenêtres 25/50/100 ms."
    if text.count(old) != 1:
        raise ValueError("Unexpected guide stereo line")
    text = text.replace(old, "- **Stéréo** : deux études de cas aux paramètres identiques, `zurich_city_04_e` (134 timestamps) et "
                             "`thun_00_a` (119 timestamps, ajoutée le 22 novembre, dossier "
                             f"`{SUB}`), fenêtres 25/50/100 ms, rapportées par séquence.")
    guide.write_text(text, encoding="utf-8")
    print(json.dumps({"added": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
