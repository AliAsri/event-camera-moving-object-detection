"""Generate the unexecuted Colab entry point for the frozen final evaluation."""

import ast
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "09_final_detection_evaluation.ipynb"
OUTPUT = ROOT / "deliverables/final_evaluation_colab"
cells = []


def cell(kind, source):
    source = source.strip()
    item = {"cell_type": kind, "id": f"final-evaluation-{len(cells):02}", "metadata": {},
            "source": source.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(source)
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell("markdown", """
# Évaluation finale de détection sur le test officiel DSEC-MOD

Les paramètres et les checkpoints ont été sélectionnés sur validation, puis figés.
Le notebook évalue la baseline, SSDLite et Faster R-CNN sur les 2 819 exemples du test officiel.
Place les quatre ZIP indiqués dans la cellule suivante dans `Mon Drive/PFE`.
Sélectionne un environnement GPU, puis exécute les cellules dans l’ordre.
""")
cell("code", r"""
from pathlib import Path
import csv
import hashlib
import json
import stat
import subprocess
import sys
import zipfile
from google.colab import drive

drive.mount('/content/drive')
DRIVE_FOLDER = Path('/content/drive/MyDrive/PFE')
PROJECT = Path('/content/pfe_final_evaluation')
DATA_ROOT = Path('/content/dsec_mod_test')
OUTPUT_DIR = DRIVE_FOLDER / 'outputs/final_detection_evaluation'
LOG_DIR = DRIVE_FOLDER / 'outputs/final_evaluation_logs'
CODE_ZIP = DRIVE_FOLDER / 'pfe_final_evaluation_colab.zip'
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_test_inputs.zip'
SELECTED_RUN_ZIPS = [
    DRIVE_FOLDER / 'outputs-20261110T162440Z-1-001.zip',
    DRIVE_FOLDER / 'fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip',
]
for path in (CODE_ZIP, DATA_ZIP, *SELECTED_RUN_ZIPS):
    if not path.is_file():
        raise FileNotFoundError(f'Dépose ce ZIP dans DRIVE_FOLDER : {path}')
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    for member in archive.infolist():
        destination = (PROJECT / member.filename).resolve()
        if not destination.is_relative_to(PROJECT.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f'Membre ZIP invalide : {member.filename}')
    archive.extractall(PROJECT)
print('Sorties', OUTPUT_DIR)
""")
cell("markdown", """
## Installation et journal de session

La sortie standard et les erreurs des commandes s’affichent ici et sont conservées dans Drive.
Si une commande échoue, sa dernière exception se trouve juste avant `CalledProcessError`
et dans le fichier de journal correspondant.
""")
cell("code", r"""
def run_logged(command, log_name):
    from collections import deque

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log_name
    tail = deque(maxlen=40)
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write('\n' + json.dumps(command, ensure_ascii=False) + '\n')
        stream.flush()
        with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    stream.write(line)
                    stream.flush()
                    tail.append(line)
                returncode = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    if returncode:
        raise RuntimeError(f'La commande a échoué. Journal {log_path}\n' + ''.join(tail))
    print('Journal', log_path)

run_logged([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT / 'requirements-colab.txt')],
           'installation.log')
try:
    import cv2
except ImportError:
    run_logged([sys.executable, '-m', 'pip', 'install', 'opencv-python-headless'], 'opencv_installation.log')
    import cv2
print('OpenCV', cv2.__version__)
""")
cell("markdown", """
## Copie locale et vérification des fichiers du test

Les HDF5, cartes de rectification et annotations sont extraits dans `/content/dsec_mod_test`.
Chaque fichier est contrôlé par SHA-256. La configuration figée est transmise directement
au script d’évaluation.
""")
cell("code", r"""
sys.path.insert(0, str(PROJECT / 'scripts'))
from colab_setup import rebase_manifest, stage_data
import torch
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError('Sélectionne un environnement GPU Colab puis relance les cellules.')
probe_boxes = torch.tensor([[0., 0., 10., 10.]], device='cuda')
if nms(probe_boxes, torch.tensor([.5], device='cuda'), .5).tolist() != [0]:
    raise RuntimeError('La paire torch/torchvision ne fournit pas de NMS CUDA fonctionnel.')
del probe_boxes

portable = json.loads((PROJECT / 'portable_test_manifest.json').read_text(encoding='utf-8'))
inventory_path = PROJECT / 'test_files_manifest.json'
inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
config_path = PROJECT / 'configs/phase4_final_evaluation.json'
config = json.loads(config_path.read_text(encoding='utf-8'))
release = json.loads((PROJECT / 'release_info.json').read_text(encoding='utf-8'))
if hashlib.sha256(config_path.read_bytes()).hexdigest() != release['frozen_config_sha256']:
    raise ValueError('La configuration a changé depuis la préparation du kit.')
if config['status'] != 'FROZEN_ON_VALIDATION':
    raise ValueError('Les paramètres doivent être figés sur validation avant cette évaluation.')
if portable['upstream_manifest_sha256'] != inventory['source_manifest_sha256']:
    raise ValueError('Les manifestes de données ne proviennent pas de la même source.')
inventory_sha256 = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
if inventory_sha256 != config['test_file_manifest_sha256']:
    raise ValueError('Le manifeste des fichiers diffère de la configuration figée.')
staging = stage_data(DATA_ZIP, DATA_ROOT, inventory)
runtime = PROJECT / 'runtime'
manifest_path = runtime / 'test_manifest.json'
manifest = rebase_manifest(portable, DATA_ROOT, manifest_path, allowed_splits=('test',))
print('GPU', torch.cuda.get_device_name())
print('Exemples test', len(manifest['rows']))
print('Configuration SHA256', hashlib.sha256(config_path.read_bytes()).hexdigest())
print('Copie vérifiée', staging)
LOG_DIR.mkdir(parents=True, exist_ok=True)
(LOG_DIR / 'test_staging.json').write_text(
    json.dumps(staging, indent=2) + '\n', encoding='utf-8')
""")
cell("markdown", """
## Évaluation avec les paramètres figés

Le script charge le `best.pt` sélectionné dans chaque archive d’essai et applique les seuils
retenus sur validation. Il conserve les métriques globales, par séquence et par taille de boîte
dans le dossier de sortie sur Drive.
""")
cell("code", r"""
command = [
    sys.executable, '-u', str(PROJECT / 'scripts/evaluate_mod_test.py'),
    '--root', str(PROJECT),
    '--config', str(config_path),
    '--manifest', str(manifest_path),
    '--data-root', str(DATA_ROOT),
    '--data-inventory', str(inventory_path),
    '--checkpoint-dir', str(DRIVE_FOLDER),
    '--output-dir', str(OUTPUT_DIR),
    '--device', 'cuda',
]
run_logged(command, 'evaluation.log')
""")
cell("code", r"""
for path in sorted(OUTPUT_DIR.glob('*.csv')):
    print('\nCSV', path)
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows[:6]:
        print(row)
    print('Nombre de lignes', len(rows))
print('Dossier à exporter depuis Drive', OUTPUT_DIR)
print('Journaux', LOG_DIR)
""")

notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"}}
source = ROOT / "notebooks" / NOTEBOOK
source.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
OUTPUT.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, OUTPUT / NOTEBOOK)
shutil.copy2(ROOT / "docs/COLAB_FINAL_EVALUATION.md", OUTPUT / "LIRE_EVALUATION_FINALE.md")
