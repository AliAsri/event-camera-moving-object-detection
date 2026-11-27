"""Prepare a notebook-only output recovery update; historical code ZIP stays unchanged."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_colab_extension_notebook import make_notebook

NAME = "13_fasterrcnn_extension15_recovery.ipynb"
RECOVERY_CELL = '''from uuid import uuid4

last_checkpoint = RUN_DIR / 'last.pt'
if RESUME and not last_checkpoint.is_file():
    raise FileNotFoundError(f'Reprise demandée, mais checkpoint absent : {last_checkpoint}')
if last_checkpoint.is_file():
    RESUME = True
    print('Reprise du dossier existant ; le runner vérifiera le checkpoint.')
elif RUN_DIR.exists() and any(item.name != '.gitignore' for item in RUN_DIR.iterdir()):
    previous_run_dir = RUN_DIR
    while True:
        candidate = previous_run_dir.with_name(previous_run_dir.name + '_retry_' + uuid4().hex[:8])
        if not candidate.exists():
            break
    RUN_DIR = candidate
    RESUME = False
    print('Initialisation sans checkpoint conservée dans', previous_run_dir)
    print('Nouvelle extension depuis le parent, dans', RUN_DIR)
else:
    RESUME = False
    print('Dossier neuf ou vide : extension depuis le parent.')
RUN_NAME = RUN_DIR.name
print('RUN_NAME =', repr(RUN_NAME))
print('RESUME =', RESUME)
'''

GUIDE = """# Récupération du notebook d’extension Faster R-CNN

Cette mise à jour traite `FileExistsError: Output directory already contains a run`.
Elle réutilise `pfe_fasterrcnn_extension15_colab.zip` et le ZIP de données existants.
Il suffit d’ouvrir le nouveau notebook ; aucun nouveau ZIP de code à transférer.

Le notebook 13 conserve le protocole et les gardes du runner. Une cellule juste
avant l’entraînement prépare le mode de reprise, sans lancer d’apprentissage :

- `last.pt` présent : même dossier, `RESUME=True`. Le runner valide sa signature,
  son historique et son meilleur checkpoint ; un fichier invalide reste une erreur.
- Dossier non vide sans `last.pt` : fichiers conservés, nouveau dossier frère
  unique et `RESUME=False`, extension depuis le checkpoint parent à l’époque 5.
- Dossier absent, vide ou ne contenant que `.gitignore` : démarrage normal.
- `RESUME=True` demandé avec `last.pt` absent : erreur explicite, sans nouveau départ.

Pour récupérer dans la session Colab déjà préparée, exécuter le contenu de
`cellule_recuperation.py.txt`, puis uniquement la cellule d’entraînement existante.
La cellule de récupération ne supprime ni ne déplace rien et ne lit pas les poids.

La variable `RUN_NAME` est visible dans la première cellule du notebook 13. Si un
nouveau nom est choisi, reporter le nom affiché dans cette première cellule avant
de relancer toutes les cellules ou de reconnecter une nouvelle session. Dans
l’ancien notebook 11, la première cellule rétablit ses valeurs fixes : ne pas la
relancer entre la cellule de récupération et celle d’entraînement.

Le préflight déjà obtenu peut être réutilisé dans la même session, pour le même
modèle, LR et manifeste ; le runner vérifie toujours ces liaisons. Après perte de
session, reprendre les cellules de préparation et préflight du notebook.

Aucun entraînement ni accès au Drive de l’étudiant n’est exécuté lors de cette
préparation locale. Les notebooks 11/12, leurs ZIP et les résultats scientifiques
historiques sont conservés.
"""


def recovered_notebook():
    notebook = make_notebook()
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if "RUN_DIR = DRIVE_FOLDER / 'outputs' / 'fasterrcnn_seed42_lr0p001_extension15'" in text:
            text = text.replace("RUN_DIR = DRIVE_FOLDER / 'outputs' / 'fasterrcnn_seed42_lr0p001_extension15'",
                                "RUN_NAME = 'fasterrcnn_seed42_lr0p001_extension15'\nRUN_DIR = DRIVE_FOLDER / 'outputs' / RUN_NAME")
            cell["source"] = text.splitlines(keepends=True)
    index = next(i for i,c in enumerate(notebook["cells"])
                 if c["cell_type"] == "code" and "command = [sys.executable" in "".join(c["source"]))
    notebook["cells"][index:index] = [
        {"cell_type": "markdown", "id": "extension-output-recovery-info", "metadata": {},
         "source": ["## Récupération du dossier de sortie\n", "\n",
                    "Cette cellule prépare la reprise ou un nouveau dossier sans supprimer les fichiers.\n",
                    "Elle ne lance aucun entraînement. Conserver le `RUN_NAME` affiché pour les prochaines sessions.\n"]},
        {"cell_type": "code", "id": "extension-output-recovery", "metadata": {},
         "source": RECOVERY_CELL.splitlines(keepends=True), "execution_count": None, "outputs": []},
    ]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return notebook


def build():
    output = ROOT / "deliverables/colab_recovery_20261116"
    if output.exists():
        raise FileExistsError("This recovery release already exists.")
    output.mkdir(parents=True)
    raw = (json.dumps(recovered_notebook(), indent=1, ensure_ascii=False)+"\n").encode("utf-8")
    (ROOT / "notebooks" / NAME).write_bytes(raw)
    (output / NAME).write_bytes(raw)
    (output / "cellule_recuperation.py.txt").write_text(RECOVERY_CELL, encoding="utf-8")
    (output / "LIRE_RECUPERATION.md").write_text(GUIDE, encoding="utf-8")
    proof = {"status": "PREPARED_NOT_RUN", "prepared_date_local": "2026-11-16",
             "code_zip_reused": "pfe_fasterrcnn_extension15_colab.zip", "new_code_zip_required": False,
             "notebook_sha256": sha256(raw).hexdigest(),
             "recovery_cell_sha256": sha256(RECOVERY_CELL.encode()).hexdigest(),
             "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
             "training_executed": False, "remote_drive_inspected": False}
    (output / "preparation.json").write_text(json.dumps(proof, indent=2)+"\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    build()
