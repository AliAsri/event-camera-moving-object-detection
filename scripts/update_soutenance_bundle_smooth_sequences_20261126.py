"""List the real-speed GIF/MP4 of two more test sequences (zurich_city_14_c, zurich_city_13_a) in the jury folder."""

import html
import json
import shutil

from update_soutenance_bundle_20261122 import FOLDER, ROOT, digest

SEQUENCES = ("zurich_city_14_c", "zurich_city_13_a")
COPIES = [item for s in SEQUENCES for item in (
    (f"results/figures/resultats_finaux_fluide_{s}.gif", f"01_DEMONSTRATION/resultats_finaux_fluide_{s}.gif", "media",
     f"Résultats finaux à vitesse réelle · {s} (GIF)"),
    (f"results/figures/resultats_finaux_fluide_{s}.mp4", f"01_DEMONSTRATION/resultats_finaux_fluide_{s}.mp4", "media",
     f"Résultats finaux à vitesse réelle · {s} (MP4)"),
    (f"results/reports/resultats_finaux_fluide_{s}.json", f"01_DEMONSTRATION/resultats_finaux_fluide_{s}_sources.json", "proof",
     f"Sources et comptes par image · {s}"))]


def main():
    inventory_path = FOLDER / "inventaire_copies.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if any(r["destination_relative"] == COPIES[0][1] for r in inventory["files"]):
        raise FileExistsError("These sequences are already listed")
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
                     update_smooth_sequences_20261126={"script": "scripts/update_soutenance_bundle_smooth_sequences_20261126.py",
                                                       "added": len(rows)})
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    page = FOLDER / "00_OUVRIR_DEMONSTRATION.html"
    text = page.read_text(encoding="utf-8")
    items = "\n".join(
        f'<li><span class="file-kind">{r["destination_relative"].rsplit(".", 1)[1].upper()}</span>'
        f'<a href="{html.escape(r["destination_relative"])}">{html.escape(r["destination_relative"].split("/")[-1])}</a>'
        f'<span class="path">{html.escape(r["destination_relative"])}</span></li>' for r in rows)
    page.write_text(text.replace("<!-- RESOURCE_CATALOG_END -->",
                                 '<details class="resource-group"><summary>Vitesse réelle : deux autres séquences de test '
                                 f'<span class="count">({len(rows)})</span></summary><ul>\n{items}\n</ul></details>\n'
                                 "<!-- RESOURCE_CATALOG_END -->", 1), encoding="utf-8")
    guide = FOLDER / "00_LIRE_EN_PREMIER.md"
    text = guide.read_text(encoding="utf-8")
    old = "rejoue 200 images consécutives à vitesse réelle (20 im/s, 10 s)."
    if text.count(old) != 1:
        raise ValueError("Unexpected guide layout")
    guide.write_text(text.replace(old, old + " Même format pour `zurich_city_14_c` et `zurich_city_13_a` "
                                            "(`resultats_finaux_fluide_<séquence>.gif` / `.mp4`, fenêtre centrale de chaque séquence)."),
                     encoding="utf-8")
    quick = FOLDER / "00_DEMARRAGE_RAPIDE.txt"
    quick.write_text(quick.read_text(encoding="utf-8").rstrip("\n") +
                     "\nAutres séquences à vitesse réelle : 01_DEMONSTRATION/resultats_finaux_fluide_zurich_city_14_c.gif et _zurich_city_13_a.gif\n",
                     encoding="utf-8")
    print(json.dumps({"added": len(rows)}))


if __name__ == "__main__":
    main()
