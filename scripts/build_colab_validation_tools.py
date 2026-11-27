"""Package isolated validation tools without changing an active training project."""

import ast
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "deliverables/priority_corrections_20261115/controlled_detection/pfe_controlled_detection_colab.zip"
BASE_SHA256 = "dcdab0c6f940142c24badacfc6fff1889cb8590f50f2749afe2620f0bb3dd018"
OUTPUT = ROOT / "deliverables/validation_tools_20261116"
NOTEBOOK = "15_detection_validation_colab.ipynb"
ARCHIVE = "pfe_detection_validation_colab.zip"
ADDED = ("scripts/evaluate_controlled_validation.py", "scripts/summarize_controlled_trials.py",
         "scripts/predict_mod_detector.py", "scripts/build_latency_colab_bundle.py")

GUIDE = """# Évaluation de validation après Colab

Kit isolé, préparé sans entraînement. Attendre la fin de l'essai en cours.
Ne pas modifier son projet /content/pfe_fasterrcnn_extension15 ni ses fichiers.
Ce kit utilise /content/pfe_detection_evaluation et un nouveau dossier de sortie.

1. Déposer pfe_detection_validation_colab.zip dans Mon Drive/PFE.
2. Conserver dsec_mod_trainval_inputs.zip déjà présent dans Drive.
3. Ouvrir 15_detection_validation_colab.ipynb et choisir un GPU.
4. Régler RUN_NAME sur le dossier réel du run terminé dans PFE/outputs.
   Si la récupération a créé un nom finissant par _retry_XXXXXXXX, recopier
   exactement ce nom. Aucun dossier de run n'est sélectionné automatiquement.
5. Exécuter les cellules dans l'ordre après la fin de l'entraînement.

Les 939 fichiers de validation (environ 1,05 Go) sont réutilisés ou extraits
depuis l'archive existante ; aucun nouveau ZIP de données n'est nécessaire.
Le manifeste d'origine peut être reconstruit seulement si ses octets exacts
retrouvent l'empreinte enregistrée. L'outil vérifie le budget terminé, les
checkpoints, l'historique, les sources disponibles et l'identité des données.

Le notebook évalue les essais contrôlés du notebook 12 et l'extension Faster
5→15 des notebooks 11/13. Les signatures historiques ne comportant pas les
empreintes de code ne deviennent pas rétroactivement liées à ces sources.
L'évaluation conserve les seuils, les tailles et la variante du run.
Aucun entraînement, sélection sur test ou évaluation du test officiel.

Sorties : predictions.json, metrics.csv, report.json et journaux dans le nouveau
dossier RUN_NAME_validation_v1. Télécharger le dossier complet pour l'analyse.
Changer EVAL_NAME pour une autre évaluation ; un dossier existant est refusé.
La cellule d'évaluation sauvegarde stdout/stderr même en cas d'échec.
Les répétitions indépendantes du notebook 12 peuvent ensuite être agrégées
avec summarize_controlled_trials.py ; l'extension n'est pas une nouvelle seed.
"""


def make_notebook(archive_sha):
    cells = []

    def cell(kind, source):
        source = source.strip() + "\n"
        item = {"cell_type": kind, "id": f"validation-{len(cells):02}",
                "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", """# Validation du run terminé — aucun entraînement

Attendre la fin de l'apprentissage. Ce projet d'évaluation reste séparé du
projet d'apprentissage. Valider le nom du run réel dans la première cellule,
notamment après une récupération avec suffixe `_retry_...`.
Validation seulement : 937 images, seuils et protocole conservés.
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
RUN_NAME = 'fasterrcnn_seed42_lr0p001_extension15'
EVAL_NAME = RUN_NAME + '_validation_v1'
PROJECT = Path('/content/pfe_detection_evaluation')
DATA_ROOT = Path('/content/dsec_mod')
CODE_ZIP = DRIVE_FOLDER / 'pfe_detection_validation_colab.zip'
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_trainval_inputs.zip'
RUN_DIR = DRIVE_FOLDER / 'outputs' / RUN_NAME
EVAL_DIR = DRIVE_FOLDER / 'outputs' / EVAL_NAME
for name in (RUN_NAME, EVAL_NAME):
    if not name or Path(name).name != name or '/' in name or '\\' in name or name in ('.', '..'):
        raise ValueError('Les noms de dossiers doivent être de simples noms.')
if EVAL_DIR == RUN_DIR or EVAL_DIR.exists():
    raise FileExistsError(f'Choisis un nouveau EVAL_NAME : {EVAL_DIR}')
for path in (CODE_ZIP, DATA_ZIP):
    if not path.is_file():
        raise FileNotFoundError(f'Dépose le ZIP dans DRIVE_FOLDER : {path}')
for name in ('run_metadata.json', 'run_config.json', 'last.pt', 'best.pt', 'epochs.csv'):
    if not (RUN_DIR / name).is_file():
        raise FileNotFoundError(f'Vérifie RUN_NAME et attends la fin du run : {RUN_DIR / name}')
print('Run choisi :', RUN_DIR)
print('Nouvelle évaluation :', EVAL_DIR)
""")
    cell("code", r"""
def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

if file_sha(CODE_ZIP) != '__ARCHIVE_SHA__':
    raise ValueError('Le ZIP de code diffère du kit vérifié.')
PROJECT.mkdir(parents=True, exist_ok=True)
project_root = PROJECT.resolve()
with zipfile.ZipFile(CODE_ZIP) as archive:
    if len(archive.namelist()) != len(set(archive.namelist())) or archive.testzip() is not None:
        raise ValueError('ZIP de code invalide.')
    members = []
    for info in archive.infolist():
        target = (PROJECT / info.filename).resolve()
        if (not target.is_relative_to(project_root) or '\\' in info.orig_filename
                or ':' in info.orig_filename or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)):
            raise ValueError(f'Chemin ZIP invalide : {info.filename}')
        raw = archive.read(info)
        if target.exists() and (not target.is_file() or target.read_bytes() != raw):
            raise FileExistsError(f'Projet local différent : {target}. Choisis un nouveau PROJECT.')
        members.append((target, raw))
    for target, raw in members:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT / 'requirements-colab.txt')],
               cwd=PROJECT, check=True)
""".replace("__ARCHIVE_SHA__", archive_sha))
    cell("markdown", """## Préparer uniquement les entrées de validation

Les fichiers déjà extraits sont vérifiés et réutilisés. Le manifeste complet
canonique sert à vérifier l'ascendance du run ; seules les données de validation
sont chargées pour l'inférence. Le test officiel est exclu.
""")
    cell("code", r"""
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
from build_latency_colab_bundle import stage_validation_data
from train_controlled_detection import approved_asset

portable = approved_asset('portable_manifest.json')
inventory = approved_asset('data_files_manifest.json')
rows = [row for row in portable['rows'] if row['split'] == 'validation']
if len(rows) != 937 or {row['sequence'] for row in rows} != {'zurich_city_00_a'}:
    raise ValueError('Population de validation inattendue.')
wanted = {row[key] for row in rows for key in ('annotation_path', 'event_path', 'rectify_map_path')}
entries = [item for item in inventory['files'] if item['path'] in wanted]
if len(entries) != len(wanted) or len(entries) != 939:
    raise ValueError('Inventaire de validation incomplet.')
selected = {'source_archive_bytes': inventory['archive_bytes'],
            'source_archive_members': len(inventory['files']), 'files': entries}
staging = stage_validation_data(DATA_ZIP, DATA_ROOT, selected)
print(staging)
""")
    cell("markdown", """## Évaluer le meilleur checkpoint du run

Le script refuse un budget incomplet ou une provenance incohérente. Le dossier
de résultat est neuf ; le dossier d'apprentissage n'est jamais modifié.
Les journaux sont disponibles dans Drive si une erreur survient.
""")
    cell("code", r"""
LOG_DIR = EVAL_DIR.parent / (EVAL_NAME + '_logs')
LOG_DIR.mkdir(parents=True, exist_ok=True)
command = [sys.executable, '-u', str(PROJECT / 'scripts/evaluate_controlled_validation.py'),
           '--run-dir', str(RUN_DIR), '--data-root', str(DATA_ROOT),
           '--backbone-cache', str(PROJECT / 'model_cache'),
           '--device', 'cuda', '--output-dir', str(EVAL_DIR)]
print('Évaluation de validation en cours ; consulte les journaux dans', LOG_DIR)
with (LOG_DIR / 'stdout.log').open('x', encoding='utf-8') as stdout, \
     (LOG_DIR / 'stderr.log').open('x', encoding='utf-8') as stderr:
    result = subprocess.run(command, cwd=PROJECT, stdout=stdout, stderr=stderr, text=True)
print((LOG_DIR / 'stdout.log').read_text(encoding='utf-8')[-12000:])
error = (LOG_DIR / 'stderr.log').read_text(encoding='utf-8')
if result.returncode:
    print(error[-12000:])
    raise RuntimeError(f'Évaluation arrêtée (code {result.returncode}). Consulte {LOG_DIR}.')
report = json.loads((EVAL_DIR / 'report.json').read_text(encoding='utf-8'))
print(json.dumps({'status': report['status'], 'metrics': report['metrics']}, indent=2))
with (EVAL_DIR / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print(row)
print('Télécharge le dossier complet :', EVAL_DIR)
""")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def build():
    if OUTPUT.exists():
        raise FileExistsError("Existing delivery is preserved; choose another release directory.")
    if sha256(BASE.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("The preserved controlled-training code kit differs.")
    OUTPUT.mkdir(parents=True)
    destination = OUTPUT / ARCHIVE
    with ZipFile(BASE) as source, ZipFile(destination, "w", ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item, GUIDE.encode("utf-8") if item.filename == "README.md" else source.read(item.filename))
        for name in ADDED:
            if name in source.namelist():
                raise ValueError(f"Duplicate member: {name}")
            target.write(ROOT / name, name)
    with ZipFile(destination) as archive:
        if archive.testzip() or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Packaged ZIP is invalid.")
        sources = {}
        for name in archive.namelist():
            if name.endswith(".py"):
                raw = archive.read(name)
                if raw != (ROOT / name).read_bytes():
                    raise ValueError(f"Current source differs from the pinned code: {name}")
                sources[name] = sha256(raw).hexdigest()
    archive_sha = sha256(destination.read_bytes()).hexdigest()
    raw_notebook = (json.dumps(make_notebook(archive_sha), ensure_ascii=False, indent=1) + "\n").encode()
    (ROOT / "notebooks" / NOTEBOOK).write_bytes(raw_notebook)
    (OUTPUT / NOTEBOOK).write_bytes(raw_notebook)
    (OUTPUT / "LIRE_VALIDATION_COLAB.md").write_text(GUIDE, encoding="utf-8")
    proof = {"status": "PREPARED_NOT_RUN", "prepared_date_local": "2026-11-16",
             "base_archive_sha256": BASE_SHA256, "archive_sha256": archive_sha,
             "notebook_sha256": sha256(raw_notebook).hexdigest(), "source_file_sha256": sources,
             "training_executed": False, "new_real_checkpoint_evaluated": False,
             "official_test_evaluated": False, "active_training_project_modified": False}
    (OUTPUT / "preparation.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    build()
