"""List the single-scene final-results GIF (build_final_results_gif_20261123.py) in the jury folder.

Adds the GIF and its evidence JSON to inventaire_copies.json, one HTML catalogue
group and a line in each reading guide. Run once, after the GIF is built.
"""

import html
import json
import shutil

from update_soutenance_bundle_20261122 import FOLDER, ROOT, digest

COPIES = [
    ("results/figures/resultats_finaux_detection_profondeur.gif", "01_DEMONSTRATION/resultats_finaux_detection_profondeur.gif", "media",
     "Résultats finaux : détection et profondeur (GIF, une scène)"),
    ("results/reports/resultats_finaux_detection_profondeur.json", "01_DEMONSTRATION/resultats_finaux_detection_profondeur_sources.json", "proof",
     "Sources et empreintes du GIF des résultats finaux"),
]


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"] == COPIES[0][1] for r in inventory["files"]):
        raise FileExistsError("The final-results GIF is already listed")
    rows = []
    for source, destination, kind, title in COPIES:
        target = FOLDER / destination
        shutil.copy2(ROOT / source, target)
        rows.append({"source_relative": source, "destination_relative": destination, "bytes": target.stat().st_size,
                     "sha256": digest(target), "category": "01_DEMONSTRATION", "kind": kind, "title": title,
                     "split": "test_and_validation_replay", "byte_identical_copy": True})
    inventory["files"].extend(rows)
    inventory.update(copied_files=sum(r["byte_identical_copy"] for r in inventory["files"]),
                     total_files=len(inventory["files"]), total_bytes=sum(r["bytes"] for r in inventory["files"]),
                     update_final_results_gif_20261123={"script": "scripts/update_soutenance_bundle_final_gif_20261123.py",
                                               "added": len(rows)})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    page = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = page.read_text(encoding="utf-8")
    items = "\n".join(
        f'<li><span class="file-kind">{r["destination_relative"].rsplit(".", 1)[1].upper()}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(r["destination_relative"].split("/")[-1])}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in rows)
    text = text.replace("<!-- RESOURCE_CATALOG_END -->",
                        '<details class="resource-group"><summary>Résultats finaux en une scène (23 novembre) <span class="count">'
                        f'({len(rows)})</span></summary><ul>\n{items}\n</ul></details>\n<!-- RESOURCE_CATALOG_END -->', 1)
    page.write_text(text, encoding="utf-8")

    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    old = "ajoute les essais à trois graines et la seconde séquence stéréo."
    if text.count(old) != 1:
        raise ValueError("Unexpected guide layout")
    guide.write_text(text.replace(old, old + " `01_DEMONSTRATION/resultats_finaux_detection_profondeur.gif` montre en une seule scène "
                                            "le duel SSDLite / Faster R-CNN (test officiel) et la profondeur stéréo."),
                     encoding="utf-8")
    quick = FOLDER / "00_DEMARRAGE_RAPIDE.txt"
    quick.write_text(quick.read_text(encoding="utf-8").rstrip("\n") +
                     "\nGIF résultats finaux (une scène) : 01_DEMONSTRATION/resultats_finaux_detection_profondeur.gif\n",
                     encoding="utf-8")
    print(json.dumps({"added": [r["destination_relative"] for r in rows]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
