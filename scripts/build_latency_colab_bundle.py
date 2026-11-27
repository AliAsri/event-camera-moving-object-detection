"""Build an unexecuted Colab latency kit using validation inputs only."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import stat
import zipfile

from colab_setup import _check_cached_input, _extract_input, safe_destination, sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables/latency_colab"
NOTEBOOK = "10_detection_latency_colab.ipynb"
GUIDE = """# Mesure de latence de détection dans Colab

Ce kit mesure les trois méthodes sur 30 exemples de la **validation**
`zurich_city_00_a`, avec trois répétitions et dix passages de warm-up par
méthode, puis mesure aussi les deux détecteurs sur CPU. Les 90 mesures par
méthode et appareil emploient les mêmes exemples et une permutation par cycle
à seed 42. Aucun entraînement ni nouvel ajustement de seuil n'est lancé.
Le test officiel n'est pas utilisé pour ce benchmark.

## Fichiers dans Drive

Dans `Mon Drive/PFE`, placer `pfe_latency_colab.zip` fourni avec ce guide et
conserver les trois archives déjà utilisées :

- `dsec_mod_trainval_inputs.zip` ;
- `outputs-20261110T162440Z-1-001.zip` (SSDLite retenu) ;
- `fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip` (Faster R-CNN retenu).

Il n'est pas nécessaire de téléverser une nouvelle archive de données. Le
notebook lit l'archive train/validation existante dans Drive et en extrait
uniquement les 939 fichiers de validation : 937 annotations, un HDF5 et une
carte de rectification, soit 1 050 800 584 octets. Les données traitées sont
dans `/content/dsec_mod`, chaque fichier étant vérifié par SHA-256.

Ouvrir `10_detection_latency_colab.ipynb`, sélectionner un environnement GPU
(T4 si disponible), puis exécuter les cellules dans l'ordre. Si les fichiers
sont dans un autre dossier Drive, modifier `DRIVE_FOLDER` dans la première
cellule. La paire torch/torchvision de Colab est conservée ; aucune installation
de torch n'est demandée. Les archives de checkpoints et le backbone embarqué
sont vérifiés avant la mesure.

## Périmètre chronométré

La baseline s'exécute sur CPU ; les deux détecteurs utilisent d'abord le GPU
de la session. `RUN_CPU_MODELS=True` active ensuite un second passage des
deux détecteurs sur le CPU Colab. Ce CPU est distinct du CPU de la machine
locale ; ses mesures conservent leurs propres métadonnées. Batch 1, deux
threads CPU et dix passages de warm-up précèdent les mesures. La
synchronisation CUDA encadre les étapes GPU. Le CSV conserve les étapes
mesurées et le résumé fournit la médiane et le p95.

La lecture HDF5 et la sélection temporelle restent couplées dans `read_slice`.
L'étape modèle inclut les transformations et la NMS natives de torchvision.
Le cache du système d'exploitation n'est pas contrôlé : ces mesures ne
représentent pas une lecture à froid. Les chargements de checkpoints, les
vérifications SHA-256 et la copie depuis Drive précèdent le benchmark.
La fenêtre d'observation reste 10 ms ; elle est distinguée du temps de calcul.

## Sorties à transmettre

Les dossiers `Mon Drive/PFE/outputs/detection_latency_t4_gpu` et
`Mon Drive/PFE/outputs/detection_latency_colab_cpu` contiennent chacun :

- `latency_samples.csv` : mesures individuelles ;
- `latency_summary.csv` : médiane et p95 par méthode et étape ;
- `latency_metadata.json` : matériel, versions, paramètres, provenance et portée ;
- `progress.json` : état d'exécution.

Les journaux sont séparés dans `outputs/detection_latency_logs`. Télécharger
les trois dossiers après la fin. Les sorties constituent des mesures de
latence ; les durées d'installation et les lignes du journal ne les remplacent
pas. Pour une nouvelle session de mesure, changer `RUN_NAME`, `CPU_RUN_NAME`
et `LOG_NAME` avant de relancer et conserver les résultats précédents. Une interruption ne produit pas un
benchmark complet ; se fier à `progress.json` et au journal d'erreur.
"""


def validation_inputs(root=ROOT):
    """Select the verified validation subset of the first Colab data export."""
    root = Path(root)
    config = json.loads((root / "configs/phase4_final_evaluation.json").read_bytes())
    source = root / "deliverables/ssdlite_colab"
    with zipfile.ZipFile(source / "pfe_ssdlite_colab.zip") as archive:
        portable = json.loads(archive.read("portable_manifest.json"))
        inventory = json.loads(archive.read("data_files_manifest.json"))
    if (config["status"] != "FROZEN_ON_VALIDATION"
            or inventory["source_manifest_sha256"] != config["source_manifest_sha256"]
            or portable["upstream_manifest_sha256"] != config["source_manifest_sha256"]
            or json.loads((source / "data_files_manifest.json").read_bytes()) != inventory):
        raise ValueError("The validation source differs from the frozen dataset provenance")
    if (source / "dsec_mod_trainval_inputs.zip").stat().st_size != inventory["archive_bytes"]:
        raise ValueError("The existing train/validation archive has a different size")
    rows = [row for row in portable["rows"] if row["split"] == "validation"]
    if len(rows) != 937 or {row["sequence"] for row in rows} != {"zurich_city_00_a"}:
        raise ValueError("Expected all 937 validation samples of zurich_city_00_a")
    wanted = {row[key] for row in rows
              for key in ("annotation_path", "event_path", "rectify_map_path")}
    entries = [item for item in inventory["files"] if item["path"] in wanted]
    if len(entries) != len(wanted) or len(entries) != 939:
        raise ValueError("Validation must select exactly 937 annotations, one HDF5 and one map")
    for row in rows:
        for key in ("annotation_path", "event_path", "rectify_map_path", "rgb_path"):
            safe_destination(root, row[key])
    selected_portable = {**portable, "partition_counts": {"validation": len(rows)}, "rows": rows}
    selected_inventory = {
        "source_manifest_sha256": inventory["source_manifest_sha256"],
        "source_file_manifest_sha256": sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
        "source_archive_filename": "dsec_mod_trainval_inputs.zip",
        "source_archive_bytes": inventory["archive_bytes"],
        "source_archive_members": len(inventory["files"]),
        "partition_counts": {"validation": len(rows)},
        "total_input_bytes": sum(item["bytes"] for item in entries),
        "files": entries,
    }
    return selected_portable, selected_inventory


def stage_validation_data(archive_path, data_root, inventory, *, reserve_bytes=2 * 1024**3):
    """Stage only listed validation members from the larger existing data ZIP."""
    archive_path, data_root = Path(archive_path), Path(data_root).resolve()
    if archive_path.stat().st_size != inventory["source_archive_bytes"]:
        raise ValueError("The source data archive has a different size")
    entries = inventory["files"]
    destinations = {item["path"]: safe_destination(data_root, item["path"]) for item in entries}
    if len(destinations) != len(entries) or len(set(destinations.values())) != len(entries):
        raise ValueError("Duplicate validation staging destinations")
    data_root.mkdir(parents=True, exist_ok=True)
    pending = []
    for item in entries:
        destination = destinations[item["path"]]
        if destination.exists():
            _check_cached_input(destination, item)
        else:
            pending.append(item)
    if shutil.disk_usage(data_root).free < sum(item["bytes"] for item in pending) + reserve_bytes:
        raise RuntimeError("Insufficient local disk for validation files and workspace reserve")
    with zipfile.ZipFile(archive_path) as archive:
        counts = Counter(archive.namelist())
        if sum(counts.values()) != inventory["source_archive_members"]:
            raise ValueError("The source data archive has a different member count")
        for item in entries:
            if counts[item["path"]] != 1:
                raise ValueError("Each selected validation input must occur exactly once")
            info = archive.getinfo(item["path"])
            if (info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)
                    or info.file_size != item["bytes"]):
                raise ValueError("Invalid validation input member")
        for number, item in enumerate(pending, 1):
            _extract_input(archive, archive.getinfo(item["path"]), destinations[item["path"]], item)
            if number % 250 == 0 or item["bytes"] > 100 * 1024**2:
                print(f"Staged {number}/{len(pending)} validation files: {item['path']}", flush=True)
    return {
        "split": "validation", "files": len(entries),
        "verified_bytes": sum(item["bytes"] for item in entries),
        "archive_path": str(archive_path.resolve()), "data_root": str(data_root),
        "file_manifest_sha256": sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
        "scope": "Validation subset only; source archive also contains unextracted train files",
    }


def build_notebook():
    cells = []

    def cell(kind, source):
        source = source.strip()
        item = {"cell_type": kind, "id": f"detection-latency-{len(cells):02}",
                "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", """
# Latence de détection — validation DSEC-MOD

Baseline CPU, SSDLite et Faster R-CNN GPU, puis les deux détecteurs sur CPU
Colab, batch 1. La configuration et les checkpoints retenus restent figés.
Aucun entraînement ni évaluation du test officiel.
Sélectionne un GPU Colab et exécute les cellules dans l'ordre.
Les trois archives existantes et `pfe_latency_colab.zip` doivent être dans Drive.
""")
    cell("code", r"""
from pathlib import Path
import csv
import hashlib
import json
import os
import stat
import subprocess
import sys
import zipfile
from google.colab import drive

drive.mount('/content/drive')
DRIVE_FOLDER = Path('/content/drive/MyDrive/PFE')
PROJECT = Path('/content/pfe_detection_latency')
DATA_ROOT = Path('/content/dsec_mod')
RUN_NAME = 'detection_latency_t4_gpu'
CPU_RUN_NAME = 'detection_latency_colab_cpu'
LOG_NAME = 'detection_latency_logs'
RUN_CPU_MODELS = True
OUTPUT_DIR = DRIVE_FOLDER / 'outputs' / RUN_NAME
CPU_OUTPUT_DIR = DRIVE_FOLDER / 'outputs' / CPU_RUN_NAME
LOG_DIR = DRIVE_FOLDER / 'outputs' / LOG_NAME
CODE_ZIP = DRIVE_FOLDER / 'pfe_latency_colab.zip'
DATA_ZIP = DRIVE_FOLDER / 'dsec_mod_trainval_inputs.zip'
SELECTED_RUN_ZIPS = [
    DRIVE_FOLDER / 'outputs-20261110T162440Z-1-001.zip',
    DRIVE_FOLDER / 'fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip',
]
for path in (CODE_ZIP, DATA_ZIP, *SELECTED_RUN_ZIPS):
    if not path.is_file():
        raise FileNotFoundError(f'Dépose ce ZIP dans DRIVE_FOLDER : {path}')
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    if len(archive.namelist()) != len(set(archive.namelist())):
        raise ValueError('Le ZIP de code contient des noms de membres répétés.')
    for member in archive.infolist():
        destination = (PROJECT / member.filename).resolve()
        if not destination.is_relative_to(PROJECT.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f'Membre ZIP invalide : {member.filename}')
    archive.extractall(PROJECT)
runtime = PROJECT / 'runtime'
runtime.mkdir(parents=True, exist_ok=True)
print('Sorties', OUTPUT_DIR)
print('Sorties détecteurs sur CPU Colab', CPU_OUTPUT_DIR)
print('Journaux', LOG_DIR)
""")
    cell("markdown", """
## Installation et journaux

La paire torch/torchvision de Colab est conservée. Les commandes affichent
leurs sorties et leurs erreurs et les enregistrent aussi dans Drive.
""")
    cell("code", r"""
def run_logged(command, log_name):
    from collections import deque

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log_name
    tail = deque(maxlen=40)
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(PROJECT / 'src') + os.pathsep + environment.get('PYTHONPATH', '')
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write('\n' + json.dumps(command, ensure_ascii=False) + '\n')
        stream.flush()
        with subprocess.Popen(command, cwd=PROJECT, env=environment, stdout=subprocess.PIPE,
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
## Vérification GPU et copie locale de la validation

Seuls 937 TXT, un HDF5 et une carte sont extraits depuis l'archive train/validation
existante, soit environ 1,05 Go. Les 11 Go complets ne sont pas copiés dans `/content`.
Ces copies, leurs empreintes et le chargement des checkpoints précèdent les mesures.
""")
    cell("code", r"""
sys.path.insert(0, str(PROJECT / 'scripts'))
from colab_setup import rebase_manifest, sha256_file
from build_latency_colab_bundle import stage_validation_data
import torch
import torchvision
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError('Sélectionne un environnement GPU Colab puis relance les cellules.')
probe_boxes = torch.tensor([[0., 0., 10., 10.]], device='cuda')
if nms(probe_boxes, torch.tensor([.5], device='cuda'), .5).tolist() != [0]:
    raise RuntimeError('La paire torch/torchvision ne fournit pas de NMS CUDA fonctionnel.')
torch.cuda.synchronize()
del probe_boxes

release = json.loads((PROJECT / 'release_info.json').read_bytes())
config_path = PROJECT / 'configs/phase4_final_evaluation.json'
portable_path = PROJECT / 'portable_validation_manifest.json'
inventory_path = PROJECT / 'data_files_manifest.json'
for path, key in ((config_path, 'frozen_config_sha256'),
                  (portable_path, 'portable_manifest_sha256'),
                  (inventory_path, 'file_inventory_sha256')):
    if sha256_file(path) != release[key]:
        raise ValueError(f'Le fichier diffère du kit préparé : {path}')
config = json.loads(config_path.read_bytes())
portable = json.loads(portable_path.read_bytes())
inventory = json.loads(inventory_path.read_bytes())
if (config['status'] != 'FROZEN_ON_VALIDATION'
        or portable['upstream_manifest_sha256'] != config['source_manifest_sha256']
        or inventory['source_manifest_sha256'] != config['source_manifest_sha256']
        or inventory['partition_counts'] != {'validation': 937}
        or len(portable['rows']) != 937
        or any(row['split'] != 'validation' for row in portable['rows'])):
    raise ValueError('La portée doit rester la validation originale de 937 exemples.')
for descriptor in config['detectors']:
    archive_path = DRIVE_FOLDER / descriptor['archive_file']
    if sha256_file(archive_path) != descriptor['archive_sha256']:
        raise ValueError(f'Archive de checkpoint différente : {archive_path}')
weights = json.loads((PROJECT / 'weights_info.json').read_bytes())
if sha256_file(PROJECT / weights['cache_file']) != weights['sha256']:
    raise ValueError('Le backbone ImageNet embarqué a changé.')
staging = stage_validation_data(DATA_ZIP, DATA_ROOT, inventory)
manifest_path = runtime / 'validation_manifest.json'
manifest = rebase_manifest(portable, DATA_ROOT, manifest_path, allowed_splits=('validation',))
LOG_DIR.mkdir(parents=True, exist_ok=True)
(LOG_DIR / 'validation_staging.json').write_text(json.dumps(staging, indent=2) + '\n', encoding='utf-8')
print('GPU', torch.cuda.get_device_name())
print('PyTorch', torch.__version__, 'torchvision', torchvision.__version__)
print('Exemples validation', len(manifest['rows']))
print('Copie vérifiée', staging)
""")
    cell("markdown", """
## Mesure de latence

30 exemples, trois répétitions et dix passages de warm-up par méthode.
Même sélection pour les trois méthodes, permutation par cycle à seed 42.
Batch 1, deux threads CPU ; synchronisation CUDA pour les étapes GPU.

La lecture et la sélection temporelle restent couplées dans `read_slice`.
L'étape modèle inclut les transformations et la NMS natives de torchvision.
Le cache du système d'exploitation n'est pas contrôlé ; ce ne sont pas des mesures à froid.
La fenêtre d'observation de 10 ms est distincte du temps de calcul.
""")
    cell("code", r"""
common_command = [
    sys.executable, '-u', str(PROJECT / 'scripts/benchmark_detection_latency.py'),
    '--root', str(PROJECT),
    '--config', str(config_path),
    '--manifest', str(manifest_path),
    '--data-inventory', str(inventory_path),
    '--data-root', str(DATA_ROOT),
    '--checkpoint-dir', str(DRIVE_FOLDER),
    '--sample-count', '30', '--repeats', '3', '--warmup', '10', '--threads', '2',
]
gpu_command = common_command + [
    '--output-dir', str(OUTPUT_DIR), '--device', 'cuda',
    '--methods', 'baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn',
]
run_logged(gpu_command, 'latency_gpu.log')
""")
    cell("markdown", """
## Détecteurs sur le CPU Colab

Le second passage utilise les mêmes 30 exemples, les mêmes trois répétitions
et dix passages de warm-up. Ses métadonnées décrivent le CPU Colab, distinct
de la machine locale. `RUN_CPU_MODELS=True` active ces mesures.
""")
    cell("code", r"""
if RUN_CPU_MODELS:
    cpu_command = common_command + [
        '--output-dir', str(CPU_OUTPUT_DIR), '--device', 'cpu',
        '--methods', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn',
    ]
    run_logged(cpu_command, 'latency_colab_cpu.log')
""")
    cell("code", r"""
result_directories = [OUTPUT_DIR] + ([CPU_OUTPUT_DIR] if RUN_CPU_MODELS else [])
for result_directory in result_directories:
    print(json.loads((result_directory / 'progress.json').read_text(encoding='utf-8')))
    with (result_directory / 'latency_summary.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            print(row)
    print('Dossier de résultats à exporter depuis Drive', result_directory)
print('Dossier des journaux à exporter', LOG_DIR)
""")
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}, "accelerator": "GPU"}}
    import nbformat

    nbformat.validate(nbformat.from_dict(notebook))
    return notebook


def main(notebook_only=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "notebooks" / NOTEBOOK
    source.write_text(json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(source, OUTPUT / NOTEBOOK)
    (OUTPUT / "LIRE_LATENCE.md").write_bytes(GUIDE.encode("utf-8"))
    if notebook_only:
        print(f"Unexecuted latency notebook and guide prepared: {OUTPUT}")
        return

    portable, inventory = validation_inputs()
    config_path = ROOT / "configs/phase4_final_evaluation.json"
    config = json.loads(config_path.read_bytes())
    evidence = ROOT / config["selection"]["validation_evidence"]
    if sha256_file(evidence) != config["selection"]["validation_evidence_sha256"]:
        raise ValueError("The frozen validation selection evidence has changed")
    profile = json.loads((ROOT / "results/reports/phase4_pretrained_model_checks.json").read_bytes())
    weights = profile["backbone"]
    weights_source = ROOT / weights["cache_file"]
    if sha256_file(weights_source) != weights["sha256"]:
        raise ValueError("The ImageNet backbone cache has changed")
    weight_name = f"model_cache/checkpoints/{weights_source.name}"
    modules = ("__init__", "detection_baseline", "detection_data", "detection_metrics", "detection_models",
               "detection_training", "mod_data", "io", "rectification", "representations")
    files = {f"src/pfe_events/{name}.py": ROOT / f"src/pfe_events/{name}.py" for name in modules}
    files.update({name: ROOT / name for name in (
        "scripts/benchmark_detection_latency.py", "scripts/predict_mod_detector.py",
        "scripts/train_detection.py", "scripts/colab_setup.py", "scripts/build_latency_colab_bundle.py",
        "configs/phase4_final_evaluation.json",
    )})
    files.update({weight_name: weights_source, "requirements-colab.txt": ROOT / "requirements-colab-ssdlite.txt"})
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Complete the latency implementation before packaging: {path}")
    encoded = {
        "portable_validation_manifest.json": json.dumps(portable, indent=1).encode(),
        "data_files_manifest.json": json.dumps(inventory, indent=1).encode(),
    }
    release = {
        "frozen_config_sha256": sha256_file(config_path),
        "portable_manifest_sha256": sha256(encoded["portable_validation_manifest.json"]).hexdigest(),
        "file_inventory_sha256": sha256(encoded["data_files_manifest.json"]).hexdigest(),
        "benchmark_script_sha256": sha256_file(ROOT / "scripts/benchmark_detection_latency.py"),
        "split": "validation", "examples": 937, "staged_files": len(inventory["files"]),
        "staged_bytes": inventory["total_input_bytes"],
        "sample_count": 30, "repeats": 3, "warmup": 10, "threads": 2,
        "selected_run_archives": [item["archive_file"] for item in config["detectors"]],
    }
    destination = OUTPUT / "pfe_latency_colab.zip"
    partial = destination.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in files.items():
            archive.write(path, name)
        for name, value in encoded.items():
            archive.writestr(name, value)
        archive.writestr("weights_info.json", json.dumps({**weights, "cache_file": weight_name}, indent=2))
        archive.writestr("release_info.json", json.dumps(release, indent=2))
        archive.writestr("README.md", GUIDE)
    partial.replace(destination)
    print(f"Latency code ZIP: {destination.stat().st_size:,} bytes; validation payload: {inventory['total_input_bytes']:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-only", action="store_true", help="Prepare notebook and guide before the benchmark is ready")
    main(parser.parse_args().notebook_only)
