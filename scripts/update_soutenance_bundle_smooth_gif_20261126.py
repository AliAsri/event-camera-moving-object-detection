"""List the real-speed final-results GIF and MP4 (build_smooth_final_gif_20261126.py) in the jury folder."""

import html
import json
import shutil

from update_soutenance_bundle_20261122 import FOLDER, ROOT, digest

COPIES = [
    ("results/figures/resultats_finaux_fluide.gif", "01_DEMONSTRATION/resultats_finaux_fluide.gif", "media",
     "Résultats finaux à vitesse réelle (GIF, 200 images, 10 s)"),
    ("results/figures/resultats_finaux_fluide.mp4", "01_DEMONSTRATION/resultats_finaux_fluide.mp4", "media",
     "Résultats finaux à vitesse réelle (MP4, 20 im/s)"),
    ("results/reports/resultats_finaux_fluide.json", "01_DEMONSTRATION/resultats_finaux_fluide_sources.json", "proof",
     "Sources, comptes par image et empreintes de la version fluide"),
]


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"] == COPIES[0][1] for r in inventory["files"]):
        raise FileExistsError("The real-speed GIF is already listed")
    rows = []
    for source, destination, kind, title in COPIES:
        target = FOLDER / destination
        shutil.copy2(ROOT / source, target)
        rows.append({"source_relative": source, "destination_relative": destination, "bytes": target.stat().st_size,
                     "sha256": digest(target), "category": "01_DEMONSTRATION", "kind": kind, "title": title,
                     "split": "test", "byte_identical_copy": True})
    inventory["files"].extend(rows)
    inventory.update(copied_files=sum(r["byte_identical_copy"] for r in inventory["files"]),
                     total_files=len(inventory["files"]), total_bytes=sum(r["bytes"] for r in inventory["files"]),
                     update_smooth_gif_20261126={"script": "scripts/update_soutenance_bundle_smooth_gif_20261126.py",
                                                 "added": len(rows)})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    page = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = page.read_text(encoding="utf-8")
    items = "\n".join(
        f'<li><span class="file-kind">{r["destination_relative"].rsplit(".", 1)[1].upper()}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(r["destination_relative"].split("/")[-1])}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in rows)
    page.write_text(text.replace("<!-- RESOURCE_CATALOG_END -->",
                                 '<details class="resource-group"><summary>Résultats finaux à vitesse réelle (26 novembre) '
                                 f'<span class="count">({len(rows)})</span></summary><ul>\n{items}\n</ul></details>\n'
                                 "<!-- RESOURCE_CATALOG_END -->", 1), encoding="utf-8")
    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    old = "le duel SSDLite / Faster R-CNN (test officiel) et la profondeur stéréo."
    if text.count(old) != 1:
        raise ValueError("Unexpected guide layout")
    guide.write_text(text.replace(old, old + " Sa version fluide `01_DEMONSTRATION/resultats_finaux_fluide.gif` (et `.mp4`) "
                                            "rejoue 200 images consécutives à vitesse réelle (20 im/s, 10 s)."), encoding="utf-8")
    quick = FOLDER / "00_DEMARRAGE_RAPIDE.txt"
    quick.write_text(quick.read_text(encoding="utf-8").rstrip("\n") +
                     "\nRésultats finaux à vitesse réelle : 01_DEMONSTRATION/resultats_finaux_fluide.gif (ou .mp4)\n",
                     encoding="utf-8")
    print(json.dumps({"added": [r["destination_relative"] for r in rows]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
