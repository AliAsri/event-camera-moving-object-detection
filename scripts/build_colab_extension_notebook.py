"""Prepare the validation-only Faster R-CNN epoch-extension notebook and code kit."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_NAME = "11_fasterrcnn_colab_extension15.ipynb"
ARCHIVE_NAME = "pfe_fasterrcnn_extension15_colab.zip"
SOURCE_RUN = "fasterrcnn_seed42_lr0p001_trial02"
SOURCE_ZIP = "fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip"
SOURCE_ZIP_SHA256 = "f7d499e56e258e19fb29958d0d21eecd270434df61dd6c2715d216a1a19a9f0f"
PLAN = {
    "authorized_by": "student", "client_date": "2026-11-14",
    "request": "Correction des points prioritaires; notebook exécuté par l’étudiant sur Colab",
    "status": "PREPARED_NOT_RUN", "source_run": SOURCE_RUN,
    "source_last_sha256": "3487ae66541cafb36c3c3f483a4320f60c33670ef9305a2a553f1bebe2567186",
    "source_best_sha256": "95dc439c2bdd5698d2f4408b766bea43195d282e122cf1b68ba0a405950256f7",
    "source_epochs": 5, "total_epochs": 15,
    "model": "fasterrcnn_mobilenet_v3_large_fpn", "learning_rate": .001,
    "scope": "POSTHOC_VALIDATION_ONLY_AFTER_FROZEN_OFFICIAL_TEST",
    "changed_factor": "epoch budget only; all other scientific settings fixed",
    "official_test": "NOT_LOADED_NOT_REEVALUATED",
}
GUIDE = """# Extension contrôlée Faster R-CNN — 5 vers 15 époques

Cette expérience supplémentaire est préparée, non exécutée. Elle reprend l’état de
la fin de l’époque 5 du Faster R-CNN à LR 0,001 et calcule les époques 6 à 15.
Le protocole scientifique, le batch 2, la seed 42, les ancres natives et la fenêtre
10 ms restent identiques. L’optimiseur, les RNG et l’historique sont restaurés.
Le meilleur checkpoint est sélectionné sur validation, y compris parmi les cinq
époques héritées. Le test officiel reste figé et n’est jamais chargé.

Les résultats de cette extension sont un diagnostic postérieur à l’évaluation
officielle historique. Aucun gain ni convergence n’est garanti.

## Fichiers à déposer

- `pfe_fasterrcnn_extension15_colab.zip` dans `Mon Drive/PFE`.
- Réutiliser `dsec_mod_trainval_inputs.zip` déjà présent ; ne pas le recopier.
- Garder les cinq fichiers de l’essai d’origine dans
  `Mon Drive/PFE/outputs/fasterrcnn_seed42_lr0p001_trial02` :
  `last.pt`, `best.pt`, `run_metadata.json`, `run_config.json`, `epochs.csv`.
  Sinon, déposer son ZIP d’origine dans `Mon Drive/PFE` et configurer `SOURCE_ZIP`.

Ouvrir `11_fasterrcnn_colab_extension15.ipynb`, sélectionner un GPU puis exécuter
les cellules dans l’ordre. La préparation vérifie les données, le GPU et la
compatibilité exacte des versions enregistrées dans l’essai source. Elle ne force
pas une réinstallation de torch/torchvision. En cas d’écart de version, elle
s’arrête et donne les versions attendues/observées avant de copier les données.

Les sorties vont dans `outputs/fasterrcnn_seed42_lr0p001_extension15`.
Ce dossier doit être neuf au premier lancement. En cas de coupure, passer
`RESUME=True` puis relancer les cellules : le runner utilise le `last.pt` du
nouveau dossier et ne répète pas les époques déjà terminées. Ne pas renommer le
dossier d’origine ni le remplacer par le nouveau.

## Sorties

`run_metadata.json` et les checkpoints contiennent la filiation et les empreintes
des cinq fichiers source. Les cinq lignes héritées restent dans `epochs.csv`.
Les compteurs CPU/RAM sont relevés pour la nouvelle session ou marqués absents.
Les `event_counts_session_*.csv` enregistrent uniquement les échantillons observés
pendant la nouvelle session ; aucun compte historique n’est estimé. Chaque reprise
conserve le journal de la session précédente. Les pics GPU par époque sont distincts
de la consommation totale de la carte.

Le kit contient du code et le backbone ImageNet officiel en cache, aucun événement,
annotation MOD ni poids de détecteur entraîné. Le dataset et les checkpoints source
restent dans leur propre emplacement.
"""


def make_notebook():
    cells = []

    def cell(kind, source):
        source = source.strip() + "\n"
        value = {"cell_type": kind, "id": f"extension15-{len(cells):02d}", "metadata": {},
                 "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            value.update(execution_count=None, outputs=[])
        cells.append(value)

    cell("markdown", """
# Faster R-CNN : extension contrôlée de 5 à 15 époques

Préparé, non exécuté. Reprise du modèle retenu à LR 0,001, batch 2, seed 42,
résolution 480 × 640, fenêtre 10 ms et ancres natives inchangées.
Seul le budget d’époques change. L’optimiseur et les RNG sont restaurés.
Le meilleur modèle est choisi sur validation ; l’ancien test officiel reste figé.
Cette extension est un diagnostic postérieur à ce test. Aucun gain n’est présumé.
""")
    cell("code", f"""
from pathlib import Path
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from google.colab import drive

drive.mount('/content/drive')
DRIVE_FOLDER = Path('/content/drive/MyDrive/PFE')
PROJECT = Path('/content/pfe_fasterrcnn_extension15')
runtime = PROJECT / 'runtime'
RESUME = False
RUN_DIR = DRIVE_FOLDER / 'outputs' / 'fasterrcnn_seed42_lr0p001_extension15'
SOURCE_RUN_DIR = DRIVE_FOLDER / 'outputs' / {SOURCE_RUN!r}
SOURCE_ZIP = DRIVE_FOLDER / {SOURCE_ZIP!r}
CODE_ZIP = DRIVE_FOLDER / {ARCHIVE_NAME!r}
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_trainval_inputs.zip'
for name in ('config.json', 'checkpoint3.json'):
    (runtime / name).unlink(missing_ok=True)
for path in (CODE_ZIP, DATA_ZIP):
    if not path.is_file():
        raise FileNotFoundError(f'Vérifie DRIVE_FOLDER et ce fichier : {{path}}')
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    for member in archive.infolist():
        destination = (PROJECT / member.filename).resolve()
        if not destination.is_relative_to(PROJECT.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f'Membre ZIP invalide : {{member.filename}}')
    archive.extractall(PROJECT)

required = ('last.pt', 'best.pt', 'run_metadata.json', 'run_config.json', 'epochs.csv')
if not all((SOURCE_RUN_DIR / name).is_file() for name in required):
    if not SOURCE_ZIP.is_file():
        raise FileNotFoundError(f'Complète le dossier source {{SOURCE_RUN_DIR}} ou indique son ZIP : {{SOURCE_ZIP}}')
    def file_hash(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                h.update(block)
        return h.hexdigest()
    if file_hash(SOURCE_ZIP) != {SOURCE_ZIP_SHA256!r}:
        raise ValueError('Le ZIP source ne correspond pas à l’archive d’origine vérifiée.')
    SOURCE_RUN_DIR = PROJECT / 'parent_run' / {SOURCE_RUN!r}
    SOURCE_RUN_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE_ZIP) as archive:
        for name in required:
            member = archive.getinfo({SOURCE_RUN!r} + '/' + name)
            if member.file_size > 1024**3 or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError('Fichier source inattendu')
            destination = SOURCE_RUN_DIR / name
            if not destination.exists():
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=SOURCE_RUN_DIR, prefix='.parent-', delete=False) as output:
                        temporary = Path(output.name)
                        with archive.open(member) as source:
                            import shutil
                            shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    if temporary.stat().st_size != member.file_size:
                        raise ValueError('Copie du parent incomplète')
                    os.replace(temporary, destination)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
print('Source conservée', SOURCE_RUN_DIR)
print('Nouvelles sorties', RUN_DIR)
""")
    cell("markdown", """
## Dépendances, compatibilité et préparation GPU

La reprise exacte exige les mêmes versions que l’essai source. Une différence
arrête cette cellule avant l’extraction des données. Le préflight ne fait aucune
rétropropagation et ne met à jour aucun optimiseur.
""")
    cell("code", """
for name in ('config.json', 'checkpoint3.json'):
    (runtime / name).unlink(missing_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT / 'requirements-colab.txt')],
               cwd=PROJECT, check=True)
import importlib.metadata
parent_metadata = json.loads((SOURCE_RUN_DIR / 'run_metadata.json').read_text(encoding='utf-8'))
expected = parent_metadata['versions']
observed = {name: importlib.metadata.version(name) for name in expected}
if observed != expected:
    raise RuntimeError('Versions incompatibles avec la reprise. Attendu : ' + str(expected) + '\\nObservé : ' + str(observed))
subprocess.run([sys.executable, str(PROJECT / 'scripts/colab_setup.py'),
                '--data-zip', str(DATA_ZIP), '--data-root', '/content/dsec_mod', '--run-dir', str(RUN_DIR),
                '--model', 'fasterrcnn_mobilenet_v3_large_fpn', '--lr', '0.001'], cwd=PROJECT, check=True)
sys.path.insert(0, str(PROJECT / 'scripts'))
from train_detection import atomic_json
plan = json.loads((PROJECT / 'extension_plan.json').read_text(encoding='utf-8'))
config = json.loads((runtime / 'config.json').read_text(encoding='utf-8'))
approval = json.loads((runtime / 'checkpoint3.json').read_text(encoding='utf-8'))
config['training_extension'] = plan
approval['training_authorization']['extension'] = plan
atomic_json(runtime / 'checkpoint3.json', approval)
atomic_json(runtime / 'config.json', config)
print('Plan préparé', plan)
""")
    cell("markdown", """
## Extension ou reprise du nouveau dossier

Premier lancement : `RESUME=False`, source = ancien `last.pt` (époque 5).
Après interruption : `RESUME=True`, source = nouveau `last.pt`.
Le dossier d’origine est lu uniquement. Les erreurs détaillées restent visibles.
""")
    cell("code", """
command = [sys.executable, '-u', str(PROJECT / 'scripts/train_detection.py'),
           '--model', 'fasterrcnn_mobilenet_v3_large_fpn', '--epochs', '15', '--lr', '0.001', '--device', 'cuda',
           '--config', str(runtime / 'config.json'), '--manifest', str(runtime / 'manifest.json'),
           '--checkpoint', str(runtime / 'checkpoint3.json'), '--output-dir', str(RUN_DIR)]
if RESUME:
    source = RUN_DIR / 'last.pt'
    flag = '--resume'
else:
    source = SOURCE_RUN_DIR / 'last.pt'
    flag = '--extend-from'
if not source.is_file():
    raise FileNotFoundError(source)
command.extend([flag, str(source)])
result = subprocess.run(command, cwd=PROJECT, text=True, stderr=subprocess.PIPE)
if result.stderr:
    print(result.stderr, flush=True)
if result.returncode:
    error_log = RUN_DIR.parent / (RUN_DIR.name + '_stderr.log')
    with error_log.open('a', encoding='utf-8') as stream:
        stream.write(result.stderr + '\\n')
    raise RuntimeError(result.stderr.strip() or f'Code de sortie {result.returncode}. Consulte progress.json.')
""")
    cell("code", """
import csv
print(json.loads((RUN_DIR / 'progress.json').read_text(encoding='utf-8')))
metadata = json.loads((RUN_DIR / 'run_metadata.json').read_text(encoding='utf-8'))
print('Filiation', metadata['extension_lineage'])
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print({key: row[key] for key in ('epoch', 'train_mean_loss', 'validation_AP50', 'selected_as_best')})
print('Meilleur checkpoint de validation', RUN_DIR / 'best.pt')
print('Journaux de comptes observés', list(RUN_DIR.glob('event_counts_session_*.csv')))
""")
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "accelerator": "GPU", "language_info": {"name": "python"}}}


def build(output):
    from build_colab_bundle import build_code, reuse_trainval_inputs

    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "deliverables"):
        raise ValueError("The prepared code kit must stay inside project deliverables")
    output.mkdir(parents=True, exist_ok=True)
    notebook = make_notebook()
    notebook_path = ROOT / "notebooks" / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    guide = output / "LIRE_COLAB_EXTENSION.md"
    guide.write_text(GUIDE, encoding="utf-8")
    (output / "extension_plan.json").write_text(json.dumps(PLAN, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix=".build-extension-", dir=output) as temporary:
        temporary = Path(temporary).resolve()
        assert temporary.is_relative_to(output)
        base = build_code(*reuse_trainval_inputs(), fasterrcnn=True, output=temporary)
        destination = output / ARCHIVE_NAME
        with ZipFile(base) as source, ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=3) as target:
            for item in source.infolist():
                if item.filename != "README.md":
                    target.writestr(item, source.read(item.filename))
            target.writestr("README.md", GUIDE)
            target.writestr("extension_plan.json", json.dumps(PLAN, indent=2, ensure_ascii=False))
        with ZipFile(destination) as archive:
            if archive.testzip() is not None:
                raise ValueError("Extension archive CRC failure")
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate extension archive members")
            source_hashes = {}
            for name in names:
                if name.endswith(".py"):
                    if archive.read(name) != (ROOT / name).read_bytes():
                        raise ValueError(f"Source changed while exporting: {name}")
                    source_hashes[name] = sha256(archive.read(name)).hexdigest()
    shutil.copy2(notebook_path, output / NOTEBOOK_NAME)
    inventory = {"status": "PREPARED_NOT_RUN", "source_run": SOURCE_RUN,
                 "source_archive_sha256": SOURCE_ZIP_SHA256, "plan": PLAN,
                 "code_archive_sha256": sha256(destination.read_bytes()).hexdigest(),
                 "notebook_sha256": sha256(notebook_path.read_bytes()).hexdigest(),
                 "source_file_sha256": source_hashes, "data_archive_reused": "dsec_mod_trainval_inputs.zip",
                 "training_executed": False, "official_test_loaded": False}
    (output / "preparation.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "deliverables/priority_corrections_20261114/fasterrcnn_extension")
    build(parser.parse_args().output_dir)
