"""Build an unexecuted Colab notebook for one explicitly selected trial."""

import argparse
import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_NAME = "12_controlled_detection_trials.ipynb"
ARCHIVE_NAME = "pfe_controlled_detection_colab.zip"
REGISTRY_NAME = "configs/controlled_detection_trials.json"
GUIDE_NAME = "COLAB_ESSAIS_CONTROLES.md"


def extract_code(archive_path, destination):
    """Validate every code member before extracting into the project root."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate code ZIP members")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if (not target.is_relative_to(destination)
                    or "\\" in member.orig_filename or ":" in member.orig_filename
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Invalid code ZIP member: {member.filename}")
        if archive.testzip() is not None:
            raise ValueError("Code ZIP CRC failure")
        destination.mkdir(parents=True, exist_ok=True)
        archive.extractall(destination)


def make_notebook():
    cells = []

    def cell(kind, source):
        source = source.strip() + "\n"
        result = {"cell_type": kind, "id": f"controlled-{len(cells):02d}", "metadata": {},
                  "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            result.update(execution_count=None, outputs=[])
        cells.append(result)

    cell("markdown", """
# Essais contrôlés de détection — un essai par exécution

Notebook préparé, non exécuté. Choisir **un seul** `TRIAL_ID` ; la priorité est
`faster_small_anchors`. Pour isoler l'effet, exécuter également son contrôle
`faster_reference` avec les mêmes versions, seed et budget. Ce notebook ne lance
aucune grille. Les essais repartent du backbone ImageNet et de nouvelles têtes ;
aucun poids du détecteur historique n'est repris. Seuls train et validation sont
chargés ; le test officiel historique reste figé.

Les références et variantes sont préparées, sans résultat nouveau. Un préflight
du modèle et du batch réellement choisis précède la cellule d'entraînement.
""")
    cell("code", """
from pathlib import Path
import hashlib
import json
import stat
import subprocess
import sys
import zipfile
from google.colab import drive

drive.mount('/content/drive')
DRIVE_FOLDER = Path('/content/drive/MyDrive/PFE')
TRIAL_ID = 'faster_small_anchors'
RESUME = False
# IDs possibles : faster_reference, faster_small_anchors, faster_resolution320,
# faster_seed7, faster_seed123, ssdlite_reference, ssdlite_seed7,
# ssdlite_seed123, ssdlite_batch8.
if not TRIAL_ID or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in TRIAL_ID):
    raise ValueError('TRIAL_ID doit être un identifiant du registre.')
PROJECT = Path('/content/pfe_controlled_detection') / TRIAL_ID
runtime = PROJECT / 'runtime'
PREFLIGHT = runtime / ('preflight_' + TRIAL_ID + '.json')
RUN_DIR = DRIVE_FOLDER / 'outputs' / ('controlled_' + TRIAL_ID + '_v1')
DATA_ROOT = Path('/content/dsec_mod')
CODE_ZIP = DRIVE_FOLDER / 'pfe_controlled_detection_colab.zip'
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_trainval_inputs.zip'
for path in (runtime / 'config.json', runtime / 'checkpoint3.json', PREFLIGHT):
    path.unlink(missing_ok=True)
for path in (CODE_ZIP, DATA_ZIP):
    if not path.is_file():
        raise FileNotFoundError(f'Vérifie DRIVE_FOLDER et ce fichier : {path}')
""" + "\n" + inspect.getsource(extract_code) + """
extract_code(CODE_ZIP, PROJECT)
REGISTRY = PROJECT / 'configs/controlled_detection_trials.json'
registry = json.loads(REGISTRY.read_text(encoding='utf-8'))
if registry.get('status') != 'PREPARED_NOT_RUN' or TRIAL_ID not in registry['trials']:
    raise ValueError('Essai absent du registre préparé : ' + TRIAL_ID)
trial = registry['trials'][TRIAL_ID]
print('Essai choisi', TRIAL_ID, trial)
print('Sorties', RUN_DIR)
""")
    cell("markdown", """
## Dépendances et données locales

Réutiliser le ZIP de données déjà présent dans Drive. Les fichiers sont vérifiés
puis placés sur le disque local `/content`. Cette étape ne fabrique aucune preuve
GPU du modèle : celle-ci est produite par le préflight contrôlé suivant.
""")
    cell("code", """
for path in (runtime / 'config.json', runtime / 'checkpoint3.json', PREFLIGHT):
    path.unlink(missing_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT / 'requirements-colab.txt')],
               cwd=PROJECT, check=True)
import torch
from torchvision.ops import nms
if not torch.cuda.is_available():
    raise RuntimeError('Sélectionne un environnement GPU Colab avant de copier les données.')
if nms(torch.tensor([[0., 0., 10., 10.]], device='cuda'),
       torch.tensor([.5], device='cuda'), .5).tolist() != [0]:
    raise RuntimeError('La paire torch/torchvision ne fournit pas une NMS CUDA fonctionnelle.')
sys.path.insert(0, str(PROJECT / 'scripts'))
from colab_setup import rebase_manifest, sha256_file, stage_data
from train_detection import atomic_json

portable = json.loads((PROJECT / 'portable_manifest.json').read_text(encoding='utf-8'))
inventory = json.loads((PROJECT / 'data_files_manifest.json').read_text(encoding='utf-8'))
if inventory['source_manifest_sha256'] != portable['upstream_manifest_sha256']:
    raise ValueError('Les inventaires de données ne correspondent pas.')
if any(row['split'] not in ('train', 'validation') for row in portable['rows']):
    raise ValueError('Ce notebook accepte seulement train et validation.')
staging = stage_data(DATA_ZIP, DATA_ROOT, inventory)
runtime.mkdir(parents=True, exist_ok=True)
rebase_manifest(portable, DATA_ROOT, runtime / 'manifest.json')
weights = json.loads((PROJECT / 'weights_info.json').read_text(encoding='utf-8'))
if sha256_file(PROJECT / weights['cache_file']) != weights['sha256']:
    raise ValueError('Le backbone ImageNet ne correspond pas à son empreinte.')
config = json.loads((PROJECT / 'configs/phase4_detection.json').read_text(encoding='utf-8'))
approval = json.loads((PROJECT / 'docs/CHECKPOINT_3.json').read_text(encoding='utf-8'))
if approval.get('status') != 'APPROVED' or approval.get('approved_by') != 'student':
    raise RuntimeError('Le Checkpoint 3 approuvé est requis.')
config.update(dataset_root=str(DATA_ROOT), manifest=str(runtime / 'manifest.json'),
              backbone_cache=str(PROJECT / 'model_cache'),
              training_enabled=True, gpu_resources_verified=False)
approval.update(training_enabled=True, gpu_resources_verified=False)
for key in ('gpu_evidence_ref', 'gpu_manifest_sha256', 'gpu_model', 'gpu_learning_rate'):
    approval.pop(key, None)
approval.setdefault('training_authorization', {})['controlled_detection'] = {
    'trial': TRIAL_ID, 'registry_sha256': sha256_file(REGISTRY),
    'manifest_sha256': sha256_file(runtime / 'manifest.json'),
    'prepared_by': 'student', 'prepared_at': '2026-11-15'}
atomic_json(runtime / 'checkpoint3.json', approval)
atomic_json(runtime / 'config.json', config)
atomic_json(runtime / 'staging.json', staging)
print('Données prêtes ; aucun entraînement lancé.')
""")
    cell("markdown", """
## Préflight du modèle et du batch choisis

Le runner construit la variante exacte et vérifie un forward de perte sans
gradients, puis un forward d'évaluation. Aucun backward ni optimiseur. Ce pic
forward ne garantit pas le pic complet d'entraînement ; en cas d'échec mémoire,
conserver l'essai déclaré sans réduire silencieusement son batch.
""")
    cell("code", """
base_command = [sys.executable, '-u', str(PROJECT / 'scripts/train_controlled_detection.py'),
                '--trial', TRIAL_ID, '--registry', str(REGISTRY),
                '--config', str(runtime / 'config.json'), '--manifest', str(runtime / 'manifest.json'),
                '--checkpoint', str(runtime / 'checkpoint3.json'), '--output-dir', str(RUN_DIR),
                '--preflight-file', str(PREFLIGHT)]
subprocess.run(base_command + ['--preflight-only'], cwd=PROJECT, check=True)
print(json.loads(PREFLIGHT.read_text(encoding='utf-8')))
""")
    cell("markdown", """
## Lancement de l'essai sélectionné

L'exécution de cette cellule démarre l'apprentissage sur Colab. Premier lancement :
`RESUME=False`, dossier neuf. Après interruption : `RESUME=True`, même `TRIAL_ID`
et même dossier. Un changement d'essai utilise un autre dossier et ne reprend pas
ses poids. Aucune évaluation du test officiel n'est prévue dans ce notebook.
""")
    cell("code", """
command = base_command + ['--train']
if RESUME:
    last_checkpoint = RUN_DIR / 'last.pt'
    if not last_checkpoint.is_file():
        raise FileNotFoundError(last_checkpoint)
    command += ['--resume', str(last_checkpoint)]
result = subprocess.run(command, cwd=PROJECT, text=True, stderr=subprocess.PIPE)
if result.stderr:
    print(result.stderr, flush=True)
if result.returncode:
    error_log = RUN_DIR.parent / (RUN_DIR.name + '_stderr.log')
    try:
        with error_log.open('a', encoding='utf-8') as stream:
            stream.write(result.stderr + '\\n')
    except OSError as log_error:
        print('Journal stderr indisponible :', log_error)
    raise RuntimeError(result.stderr.strip() or f'Code de sortie {result.returncode}. Consulte progress.json.')
""")
    cell("code", """
import csv
print(json.loads((RUN_DIR / 'progress.json').read_text(encoding='utf-8')))
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print(row)
print('Meilleur checkpoint de validation', RUN_DIR / 'best.pt')
print('Métadonnées', RUN_DIR / 'run_metadata.json')
""")
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"}}


def build(output):
    output = Path(output).resolve()
    if not output.is_relative_to((ROOT / "deliverables").resolve()):
        raise ValueError("The new code kit must remain inside project deliverables")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty output directory; previous kits are preserved")
    registry_path = ROOT / REGISTRY_NAME
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") != "PREPARED_NOT_RUN" or "faster_small_anchors" not in registry["trials"]:
        raise ValueError("Expected the explicit prepared trial registry")
    from build_colab_bundle import build_code, reuse_trainval_inputs

    output.mkdir(parents=True, exist_ok=True)
    notebook = make_notebook()
    notebook_raw = (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    notebook_path = ROOT / "notebooks" / NOTEBOOK_NAME
    if notebook_path.exists() and notebook_path.read_bytes() != notebook_raw:
        raise FileExistsError("The notebook already differs; inspect before replacing it")
    notebook_path.write_bytes(notebook_raw)
    destination = output / ARCHIVE_NAME
    extra = ("scripts/train_controlled_detection.py", REGISTRY_NAME)
    with tempfile.TemporaryDirectory(prefix=".build-controlled-", dir=output) as folder:
        temporary = Path(folder).resolve()
        if not temporary.is_relative_to(output):
            raise ValueError("Temporary code build must remain within this output directory")
        base = build_code(*reuse_trainval_inputs(), fasterrcnn=True, output=temporary)
        with zipfile.ZipFile(base) as source, zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED,
                                                               compresslevel=3) as archive:
            for member in source.infolist():
                if member.filename != "README.md":
                    archive.writestr(member, source.read(member.filename))
            archive.writestr("README.md", (ROOT / "docs" / GUIDE_NAME).read_bytes())
            for name in extra:
                archive.write(ROOT / name, name)
    source_hashes = {}
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Invalid code kit CRC or duplicate archive members")
        for name in archive.namelist():
            if name.endswith(".py") or name == REGISTRY_NAME:
                raw = archive.read(name)
                if raw != (ROOT / name).read_bytes():
                    raise ValueError(f"Source changed during export: {name}")
                source_hashes[name] = sha256(raw).hexdigest()
    shutil.copy2(notebook_path, output / NOTEBOOK_NAME)
    shutil.copy2(ROOT / "docs" / GUIDE_NAME, output / "LIRE_COLAB_ESSAIS_CONTROLES.md")
    shutil.copy2(registry_path, output / "controlled_detection_trials.json")
    report = {"status": "PREPARED_NOT_RUN", "code_archive_sha256": sha256(destination.read_bytes()).hexdigest(),
              "notebook_sha256": sha256(notebook_raw).hexdigest(),
              "registry_sha256": sha256(registry_path.read_bytes()).hexdigest(),
              "source_file_sha256": source_hashes, "trial_ids": list(registry["trials"]),
              "default_trial": "faster_small_anchors", "automatic_multi_trial_run": False,
              "data_archive_reused": "dsec_mod_trainval_inputs.zip", "new_training": False,
              "GPU_notebook_execution": "NOT_RUN", "official_test_loaded": False}
    (output / "preparation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "deliverables/priority_corrections_20261115/controlled_detection")
    build(parser.parse_args().output_dir)
