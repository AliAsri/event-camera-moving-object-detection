"""Build a Google Colab notebook that resumes the interrupted faster_reference run.

The notebook reuses the cells of the signed Colab notebook 12 unchanged, except
for the two settings TRIAL_ID/RESUME, so the runtime config, manifest and
Checkpoint 3 bytes stay identical to the signed run. Two guard cells are added
before any pip install or data copy: a check of the saved run on Drive and a
check that the Colab library versions equal the signed ones. A last cell zips
the run folder on Drive for import. Nothing is trained by this builder.
"""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deliverables/priority_corrections_20261115/controlled_detection/12_controlled_detection_trials.ipynb"
RUN = ROOT / "results/imported/reference_partial_20261117/controlled_faster_reference_v1"
OUTPUT = ROOT / "deliverables/colab_reference_resume_20261119"
NOTEBOOK = "16_colab_reprise_faster_reference.ipynb"
KNOWN_LAST_SHA = "62474f4288ceacf23c3a8eef64356e173587303c291a4e3884c79104895bdc29"

INTRO = """# Reprise Colab — `faster_reference` (époques 3 à 5)

Ce notebook reprend l'essai interrompu le 17 novembre depuis `last.pt` (2 époques
commises sur 5). Il réutilise **sans modification** les cellules du notebook 12
signé ; seuls `TRIAL_ID = 'faster_reference'` et `RESUME = True` sont fixés.

Avant toute installation ou copie de données, deux contrôles s'exécutent :
1. le dossier Drive du run contient bien `last.pt`, `best.pt`, les métadonnées et
   l'historique, et le run n'est pas déjà terminé ;
2. les versions torch / torchvision / numpy / h5py de Colab sont **identiques** à
   celles signées dans `run_metadata.json`. Sinon la reprise serait refusée par le
   runner : le notebook propose d'installer les versions signées puis demande de
   redémarrer la session.

Durée attendue sur Tesla T4 : environ 15 min par époque, soit ~50 min pour les
époques 3–5, plus la copie des données. Choisir *Exécution > Modifier le type
d'exécution > GPU T4*. Aucune cellule ne lit le test officiel.
"""

GUARD = '''# Contrôles avant installation : run sauvegardé, versions signées, GPU.
import csv
import importlib.metadata
import subprocess
import sys

INSTALL_SIGNED_VERSIONS = True  # False : arrêter seulement, sans installer
KNOWN_LAST_SHA = "__KNOWN_LAST_SHA__"

required = ['last.pt', 'best.pt', 'run_metadata.json', 'run_config.json', 'epochs.csv']
missing = [name for name in required if not (RUN_DIR / name).is_file()]
if missing:
    raise FileNotFoundError(f'Fichiers absents dans {RUN_DIR} : {missing}. '
                            'Remettre le dossier controlled_faster_reference_v1 complet dans Drive.')
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    committed = [int(row['epoch']) for row in csv.DictReader(stream)]
planned = 5
if committed != list(range(1, len(committed) + 1)):
    raise ValueError(f'Historique non consécutif : {committed}')
if len(committed) >= planned:
    raise RuntimeError('Le run est déjà terminé (5 époques) : passer directement à la cellule d\\'archivage.')
last_sha = hashlib.sha256((RUN_DIR / 'last.pt').read_bytes()).hexdigest()
state = 'état du 17/11 (2 époques)' if last_sha == KNOWN_LAST_SHA else 'état plus récent que le 17/11'
print(f'Run trouvé : {len(committed)} époque(s) commise(s), {state} ; reprise à l\\'époque {len(committed) + 1}.')

signed = json.loads((RUN_DIR / 'run_metadata.json').read_text(encoding='utf-8'))['versions']
def installed(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not_available'
checked = ('torch', 'torchvision', 'numpy', 'h5py')
differences = {name: (installed(name), signed[name]) for name in checked if installed(name) != signed[name]}
if differences:
    print('Versions différentes de la signature (installée, signée) :', differences)
    if not INSTALL_SIGNED_VERSIONS:
        raise RuntimeError('Versions non conformes : la reprise serait refusée.')
    cuda_tag = signed['torch'].split('+')[1] if '+' in signed['torch'] else None
    torch_pins = [f"torch=={signed['torch'].split('+')[0]}", f"torchvision=={signed['torchvision'].split('+')[0]}"]
    if any(name in differences for name in ('torch', 'torchvision')):
        command = [sys.executable, '-m', 'pip', 'install', *torch_pins]
        if cuda_tag:
            command += ['--index-url', f'https://download.pytorch.org/whl/{cuda_tag}']
        subprocess.run(command, check=True)
    other = [f'{name}=={signed[name]}' for name in ('numpy', 'h5py') if name in differences]
    if other:
        subprocess.run([sys.executable, '-m', 'pip', 'install', *other], check=True)
    raise SystemExit('Versions signées installées. Exécution > Redémarrer la session, '
                     'puis relancer le notebook depuis la première cellule.')
print('Versions conformes à la signature :', {name: signed[name] for name in checked})

gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                     capture_output=True, text=True)
names = [line.strip() for line in gpu.stdout.splitlines() if line.strip()]
if not names:
    raise RuntimeError('Aucun GPU : choisir un environnement GPU T4 avant de continuer.')
if len(names) != 1:
    raise RuntimeError(f'{len(names)} GPU visibles ; le RNG enregistré exige un seul dispositif.')
if names[0] != 'Tesla T4':
    print(f'ATTENTION : GPU {names[0]} au lieu de Tesla T4. La reprise reste possible mais '
          'le changement est enregistré et limite la comparabilité numérique.')
else:
    print('GPU :', names[0])
'''

ARCHIVE = '''# Après la fin des 5 époques : archiver le run complet dans Drive pour l'import.
import shutil
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    epochs = [int(row['epoch']) for row in csv.DictReader(stream)]
print('Époques commises :', epochs)
if epochs != [1, 2, 3, 4, 5]:
    print('Run incomplet : relancer le notebook (RESUME=True) quand un GPU est disponible.')
else:
    archive = shutil.make_archive(str(DRIVE_FOLDER / 'controlled_faster_reference_v1_complet'), 'zip',
                                  root_dir=RUN_DIR.parent, base_dir=RUN_DIR.name)
    print('Archive à télécharger depuis Drive et à transmettre :', archive)
'''


def _code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def _markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def build(source_notebook):
    """Return the resume notebook built from the signed notebook 12 cells."""
    cells = source_notebook["cells"]
    first = "".join(cells[1]["source"])
    for old, new in (("TRIAL_ID = 'faster_small_anchors'", "TRIAL_ID = 'faster_reference'"),
                     ("RESUME = False", "RESUME = True")):
        if first.count(old) != 1:
            raise ValueError(f"Signed notebook cell changed; expected one occurrence of {old!r}")
        first = first.replace(old, new)
    settings = dict(cells[1])
    settings["source"] = first.splitlines(keepends=True)
    guard = GUARD.replace("__KNOWN_LAST_SHA__", KNOWN_LAST_SHA)
    return {**source_notebook,
            "cells": [_markdown(INTRO), settings, _code(guard), *cells[2:], _code(ARCHIVE)]}


def main():
    raw = SOURCE.read_bytes()
    notebook = build(json.loads(raw.decode("utf-8")))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    (OUTPUT / NOTEBOOK).write_bytes(payload)
    run_metadata = json.loads((RUN / "run_metadata.json").read_text(encoding="utf-8"))
    preparation = {
        "status": "PREPARED_NOT_RUN",
        "purpose": "Resume faster_reference from last.pt (epochs 3-5) on Google Colab",
        "source_notebook": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_notebook_sha256": sha256(raw).hexdigest(),
        "output_notebook_sha256": sha256(payload).hexdigest(),
        "changed_settings": {"TRIAL_ID": "faster_reference", "RESUME": True},
        "unchanged_cells": "cells 2-8 of the signed notebook 12, byte-identical sources",
        "added_cells": ["intro", "pre-install guard (run files, signed versions, single GPU)", "final archive"],
        "expected_last_pt_sha256": KNOWN_LAST_SHA,
        "signed_versions": run_metadata["versions"],
        "code_zip": "deliverables/priority_corrections_20261115/controlled_detection/pfe_controlled_detection_colab.zip",
        "training_performed": False, "test_split_used": False,
    }
    (OUTPUT / "preparation.json").write_text(json.dumps(preparation, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    print(json.dumps(preparation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
