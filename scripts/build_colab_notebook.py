"""Create a standalone Colab notebook for an approved detector trial."""

import argparse
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trial2", action="store_true", help="Build the notebook for learning rate 0.001")
parser.add_argument("--fasterrcnn", action="store_true", help="Build a Faster R-CNN notebook")
args = parser.parse_args()
trial2 = args.trial2
learning_rate = 0.001 if trial2 else 0.005
if args.fasterrcnn:
    model = "fasterrcnn_mobilenet_v3_large_fpn"
    model_title = "Faster R-CNN MobileNetV3-FPN"
    notebook_prefix = "fasterrcnn"
    notebook_name = "08_fasterrcnn_colab_lr0p001.ipynb" if trial2 else "07_fasterrcnn_colab_lr0p005.ipynb"
    code_zip = "pfe_fasterrcnn_colab.zip"
    run_name = "fasterrcnn_seed42_lr0p001_trial02" if trial2 else "fasterrcnn_seed42_lr0p005_trial01"
    project = "/content/pfe_fasterrcnn_trial02" if trial2 else "/content/pfe_fasterrcnn_trial01"
    preflight_trial_args = f", '--model', {model!r}, '--lr', str(LEARNING_RATE)"
    trial_notes = (
        "Réutilise le ZIP de données déjà déposé pour SSDLite. Exécute les essais un par un.\n"
        "Chaque essai démarre du backbone ImageNet et enregistre ses propres checkpoints.\n"
        "Les Event Frames conservent la résolution événementielle de 480 × 640 (hauteur × largeur).\n"
    )
else:
    model = "ssdlite320"
    model_title = "SSDLite"
    notebook_prefix = "ssdlite"
    notebook_name = "06_ssdlite_colab_lr0p001.ipynb" if trial2 else "05_ssdlite_colab_train.ipynb"
    code_zip = "pfe_ssdlite_colab_trial02.zip" if trial2 else "pfe_ssdlite_colab.zip"
    run_name = "ssdlite_seed42_lr0p001_trial02" if trial2 else "ssdlite_seed42_lr0p005_trial01"
    project = "/content/pfe_ssdlite_trial02" if trial2 else "/content/pfe_ssdlite"
    preflight_trial_args = ", '--lr', str(LEARNING_RATE)" if trial2 else ""
    trial_notes = (
        "Réutilise le ZIP de données déjà déposé pour le premier essai.\n"
        "L’essai repart du backbone ImageNet et enregistre ses propres checkpoints.\n"
        if trial2 else ""
    )
trial_title = "Deuxième essai" if trial2 else "Premier essai"
launch_code = "subprocess.run(command, cwd=PROJECT, check=True)"
if args.fasterrcnn:
    launch_code = """
result = subprocess.run(command, cwd=PROJECT, text=True, stderr=subprocess.PIPE)
if result.stderr:
    print(result.stderr, flush=True)
if result.returncode:
    error_log = RUN_DIR.parent / f'{RUN_NAME}_stderr.log'
    error_log.parent.mkdir(parents=True, exist_ok=True)
    with error_log.open('a', encoding='utf-8') as stream:
        stream.write(result.stderr + '\\n')
    detail = result.stderr.strip() or f'Code de sortie {result.returncode}. Consulte progress.json.'
    raise RuntimeError(detail + f'\\n\\nErreur enregistrée dans {error_log}')
""".strip()
cells = []


def cell(kind, source):
    source = source.strip()
    value = {"cell_type": kind, "id": f"{notebook_prefix}-{len(cells):02}", "metadata": {},
             "source": source.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(source)
        value.update(execution_count=None, outputs=[])
    cells.append(value)


cell("markdown", f"""
# {trial_title} {model_title} sur DSEC-MOD

Place `{code_zip}` et `dsec_mod_trainval_inputs.zip` dans `Mon Drive/PFE`.
{trial_notes}Sélectionne un environnement GPU puis exécute les cellules dans l’ordre.
L’essai dure cinq époques avec un batch de deux, la seed 42 et un LR de {str(learning_rate).replace('.', ',')}.
Le checkpoint est choisi par AP50 validation. Le test officiel reste réservé à l’évaluation finale.
""")
cell("code", f"""
from pathlib import Path
import stat
import subprocess
import sys
import zipfile
from google.colab import drive

drive.mount('/content/drive')
DRIVE_FOLDER = Path('/content/drive/MyDrive/PFE')
RUN_NAME = {run_name!r}
LEARNING_RATE = {learning_rate!r}
RESUME = False
PROJECT = Path({project!r})
runtime = PROJECT / 'runtime'
for name in ('config.json', 'checkpoint3.json'):
    (runtime / name).unlink(missing_ok=True)
DATA_ROOT = Path('/content/dsec_mod')
RUN_DIR = DRIVE_FOLDER / 'outputs' / RUN_NAME
CODE_ZIP = DRIVE_FOLDER / {code_zip!r}
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_trainval_inputs.zip'
for archive_path in (CODE_ZIP, DATA_ZIP):
    if not archive_path.is_file():
        raise FileNotFoundError(f'Dépose le fichier dans Drive puis vérifie DRIVE_FOLDER : {{archive_path}}')
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    for member in archive.infolist():
        destination = (PROJECT / member.filename).resolve()
        if not destination.is_relative_to(PROJECT.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f'Membre ZIP invalide : {{member.filename}}')
    archive.extractall(PROJECT)
print('Dossier de sortie', RUN_DIR)
""")
cell("markdown", """
## Dépendances et vérification de la session

Cette cellule conserve les versions de PyTorch, torchvision et OpenCV fournies par Colab.
La préparation extrait les données dans `/content`, vérifie leur SHA256 et teste une fenêtre réelle.
Le relevé de mémoire porte sur le passage avant. Le script mesure aussi le pic pendant les époques.
""")
cell("code", f"""
for name in ('config.json', 'checkpoint3.json'):
    (runtime / name).unlink(missing_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT / 'requirements-colab.txt')],
               cwd=PROJECT, check=True)
subprocess.run([sys.executable, str(PROJECT / 'scripts/colab_setup.py'),
                '--data-zip', str(DATA_ZIP), '--data-root', str(DATA_ROOT), '--run-dir', str(RUN_DIR){preflight_trial_args}],
               cwd=PROJECT, check=True)
""")
cell("markdown", """
## Entraînement et validation

Exécute cette cellule après la préparation GPU. En cas d’interruption, règle `RESUME = True`
dans la première cellule si `last.pt` existe, puis relance les cellules. La reprise repart de
l’époque suivant le dernier checkpoint enregistré.
""")
cell("code", f"""
command = [sys.executable, '-u', str(PROJECT / 'scripts/train_detection.py'),
           '--model', {model!r}, '--epochs', '5', '--lr', str(LEARNING_RATE), '--device', 'cuda',
           '--config', str(runtime / 'config.json'), '--manifest', str(runtime / 'manifest.json'),
           '--checkpoint', str(runtime / 'checkpoint3.json'), '--output-dir', str(RUN_DIR)]
if RESUME:
    last_checkpoint = RUN_DIR / 'last.pt'
    if not last_checkpoint.is_file():
        raise FileNotFoundError(last_checkpoint)
    command.extend(['--resume', str(last_checkpoint)])
{launch_code}
""")
cell("code", """
import csv
import json

print(json.loads((RUN_DIR / 'progress.json').read_text(encoding='utf-8')))
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print({key: row[key] for key in ('epoch', 'train_mean_loss', 'validation_AP50', 'epoch_seconds')})
print('Meilleur checkpoint', RUN_DIR / 'best.pt')
""")

notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"}}
(ROOT / "notebooks" / notebook_name).write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
