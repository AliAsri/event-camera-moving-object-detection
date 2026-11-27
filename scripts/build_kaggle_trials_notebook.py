"""Build a Kaggle notebook for NEW controlled trials with the instrumented 2026-11-19 kit.

Kaggle notebooks cannot read Google Drive: the code kit, the data archive and,
for a later session, the previous Kaggle export are attached as private Kaggle
inputs. The notebook reuses the staging/verification approach of the Kaggle
notebook that completed faster_reference (verified inputs, exact library
versions, one visible T4, signed runtime documents, ZIP export after every
committed epoch). Nothing is trained by this builder.
"""

import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_kaggle_controlled_notebook import build_runtime_documents  # noqa: E402

KIT = ROOT / "deliverables/controlled_detection_20261119/pfe_controlled_detection_colab.zip"
KIT_NAME = "pfe_controlled_detection_kaggle_20261119.zip"
REFERENCE_RUN = ROOT / "results/imported/reference_complete_20261119/controlled_faster_reference_v1"
OUTPUT = ROOT / "deliverables/kaggle_trials_20261121"
NOTEBOOK = "17_kaggle_essais_controles.ipynb"
FINISHED = ("faster_reference", "faster_small_anchors")
DEFAULT_TRIAL = "faster_seed7"

INTRO = """# Essais contrôlés sur Kaggle — kit instrumenté du 19 novembre

Kaggle ne lit pas Google Drive : ajouter les fichiers comme **inputs privés**
(*Add Input > Your Datasets*). Il faut :

1. le dataset qui contient déjà `dsec_mod_trainval_inputs.zip` (celui utilisé pour la référence) ;
2. un dataset contenant `pfe_controlled_detection_kaggle_20261119.zip` (nouveau code) ;
3. seulement pour reprendre un essai coupé : le dernier `controlled_<TRIAL_ID>_v1_kaggle.zip` exporté.

Réglages de la session : **Accelerator = GPU T4 x2**, **Internet = On**.
Choisir `TRIAL_ID` dans la cellule suivante, puis *Save Version > Save & Run All*
(ou *Run All* en gardant l'onglet ouvert). Le ZIP du run est actualisé après chaque
époque dans `/kaggle/working`. Aucune cellule ne lit le test officiel.
"""

SETTINGS = """
from pathlib import Path, PurePosixPath
from hashlib import sha256
import csv, json, os, shutil, subprocess, sys, time, uuid, zipfile

TRIAL_ID = '__DEFAULT_TRIAL__'
RESUME = False
# Essais possibles : __TRIALS__
AUTO_INSTALL_VERSIONS = True
ALLOW_OTHER_GPU = False  # True seulement si aucune T4 n'est disponible (comparabilité réduite)
# Facultatif : chemins explicites (sous /kaggle/input) vers un ZIP ou son dossier décompressé.
CODE_INPUT = None
DATA_INPUT = None
RESUME_INPUT = None
INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working')
if TRIAL_ID not in AVAILABLE_TRIALS:
    raise ValueError('TRIAL_ID inconnu : ' + TRIAL_ID)
if TRIAL_ID in FINISHED_TRIALS:
    raise ValueError(TRIAL_ID + ' est déjà terminé et vérifié ; choisir un autre essai.')
PROJECT = Path('/content/pfe_controlled_detection') / TRIAL_ID
DATA_ROOT = Path('/content/dsec_mod')
TRIAL_RUN = 'controlled_' + TRIAL_ID + '_v1'
RUN_DIR = OUTPUT_ROOT / 'outputs' / TRIAL_RUN
LOG_DIR = OUTPUT_ROOT / 'pfe_kaggle_logs'
ENV = os.environ.copy()
ENV['CUDA_VISIBLE_DEVICES'] = '0'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
SESSION_ID = uuid.uuid4().hex[:8]
PREFLIGHT = LOG_DIR / ('preflight_' + TRIAL_ID + '_' + SESSION_ID + '.json')
print('Essai :', TRIAL_ID, '| reprise :', RESUME, '| sorties :', RUN_DIR)
"""

INPUTS = """
RUNNER = 'scripts/train_controlled_detection.py'
RUNNER_SHA = next(item['sha256'] for item in CODE_ENTRIES if item['path'] == RUNNER)

def find_code_source():
    '''Pick the attached kit whose runner matches the instrumented kit (ZIP or extracted folder).'''
    if CODE_INPUT is not None:
        return discover_source(INPUT_ROOT, KIT_NAME, 'portable_manifest.json', CODE_INPUT)
    found = []
    for marker in INPUT_ROOT.rglob('portable_manifest.json'):
        runner = marker.parent / RUNNER
        if runner.is_file() and sha256_file(runner) == RUNNER_SHA:
            found.append(marker.parent.resolve())
    for archive_path in INPUT_ROOT.rglob('*.zip'):
        try:
            with zipfile.ZipFile(archive_path) as archive:
                if RUNNER in archive.namelist() and sha256(archive.read(RUNNER)).hexdigest() == RUNNER_SHA:
                    found.append(archive_path.resolve())
        except zipfile.BadZipFile:
            continue
    if not found:
        raise FileNotFoundError('Kit du 19/11 introuvable dans /kaggle/input : ajouter ' + KIT_NAME + ' comme input.')
    return sorted(set(found))[0]  # identical copies are all verified file by file below

def find_resume_source():
    '''Latest attached export of THIS trial (ZIP or extracted folder), by committed epochs.'''
    if RESUME_INPUT is not None:
        chosen = Path(RESUME_INPUT)
        return chosen if chosen.is_absolute() else INPUT_ROOT / chosen
    candidates = []
    for metadata in INPUT_ROOT.rglob('run_metadata.json'):
        if metadata.parent.name == TRIAL_RUN and json.loads(metadata.read_bytes()).get('trial_id') == TRIAL_ID:
            progress = metadata.parent / 'progress.json'
            epochs = json.loads(progress.read_bytes()).get('completed_epochs', 0) if progress.is_file() else 0
            candidates.append((epochs, str(metadata.parent)))
    for archive_path in INPUT_ROOT.rglob('*.zip'):
        try:
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
                if TRIAL_RUN + '/run_metadata.json' in names and TRIAL_RUN + '/progress.json' in names:
                    epochs = json.loads(archive.read(TRIAL_RUN + '/progress.json')).get('completed_epochs', 0)
                    candidates.append((epochs, str(archive_path)))
        except zipfile.BadZipFile:
            continue
    if not candidates:
        raise FileNotFoundError('RESUME=True mais aucun export ' + TRIAL_RUN + ' trouvé dans les inputs.')
    best = max(candidates)
    if sum(1 for c in candidates if c[0] == best[0]) > 1:
        print('Plusieurs exports au même nombre d’époques ; utilisation de', best[1])
    return Path(best[1])

def import_trial_run(source):
    '''Copy the allowed run files of one export into an empty RUN_DIR; the runner re-checks the signature.'''
    if RUN_DIR.exists() and any(RUN_DIR.iterdir()):
        print('Run déjà présent dans /kaggle/working, conservé :', RUN_DIR)
        return {'reused_existing_run': True}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    copied = {}
    if source.is_dir():
        for path in source.iterdir():
            if path.is_file() and _allowed_run_file(path.name):
                shutil.copy2(path, RUN_DIR / path.name)
                copied[path.name] = sha256_file(RUN_DIR / path.name)
    else:
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                parts = PurePosixPath(name).parts
                if len(parts) == 2 and parts[0] == TRIAL_RUN and _allowed_run_file(parts[1]):
                    with archive.open(name) as stream, (RUN_DIR / parts[1]).open('xb') as target:
                        shutil.copyfileobj(stream, target, 8 * 1024**2)
                    copied[parts[1]] = sha256_file(RUN_DIR / parts[1])
    if not RUN_REQUIRED <= set(copied):
        raise ValueError('Export incomplet : fichiers manquants ' + repr(sorted(RUN_REQUIRED - set(copied))))
    metadata = json.loads((RUN_DIR / 'run_metadata.json').read_bytes())
    if metadata.get('trial_id') != TRIAL_ID:
        raise ValueError('Cet export appartient à un autre essai : ' + str(metadata.get('trial_id')))
    return {'source': str(source), 'file_sha256': copied}

ensure_real_directory(PROJECT)
ensure_real_directory(DATA_ROOT)
code_source = find_code_source()
code_staging = stage_files(code_source, PROJECT, CODE_ENTRIES)
resume_staging = import_trial_run(find_resume_source()) if RESUME else None
if not RESUME and RUN_DIR.exists() and any(RUN_DIR.iterdir()):
    raise FileExistsError('Un run existe déjà dans ' + str(RUN_DIR) + ' : mettre RESUME=True ou repartir d’une session neuve.')
print('Code vérifié :', code_source)
(LOG_DIR / ('input_staging_' + SESSION_ID + '.json')).write_text(
    json.dumps({'code': code_staging, 'resume': resume_staging}, indent=2, default=str), encoding='utf-8')
"""

ENVIRONMENT = r"""
version_probe = r'''
import importlib.metadata as m, json
versions = {}
for name in ('torch','torchvision','numpy','h5py','hdf5plugin','pycocotools'):
    try:
        versions[name] = m.version(name)
    except m.PackageNotFoundError:
        versions[name] = 'not_available'
print(json.dumps(versions))
'''
def installed_versions():
    result = subprocess.run([sys.executable, '-c', version_probe], env=ENV, text=True, capture_output=True, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])

actual = installed_versions()
different = {k: (actual.get(k), v) for k, v in EXPECTED_VERSIONS.items() if actual.get(k) != v}
if different and not AUTO_INSTALL_VERSIONS:
    raise RuntimeError('Versions différentes de la référence : ' + repr(different))
if any(k in different for k in ('torch', 'torchvision')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
                    'torch==' + EXPECTED_VERSIONS['torch'], 'torchvision==' + EXPECTED_VERSIONS['torchvision'],
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], env=ENV, check=True)
if any(k in different for k in ('numpy', 'h5py', 'hdf5plugin', 'pycocotools')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
                    *[k + '==' + v for k, v in EXPECTED_VERSIONS.items() if k not in ('torch', 'torchvision')]],
                   env=ENV, check=True)
actual = installed_versions()
if actual != EXPECTED_VERSIONS:
    raise RuntimeError('Les versions de la référence n’ont pas été rétablies : ' + repr(actual))
gpu_probe = r'''
import json, sys, torch
from torchvision.ops import nms
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError('Sélectionner GPU T4 x2 ; un seul GPU doit être visible dans ce processus.')
name = torch.cuda.get_device_name(0)
if name != 'Tesla T4' and sys.argv[1] != 'allow':
    raise RuntimeError('Les essais comparables attendent une Tesla T4, trouvé : ' + name)
assert nms(torch.tensor([[0.,0.,10.,10.]],device='cuda'), torch.tensor([.5],device='cuda'),.5).tolist()==[0]
print(json.dumps({'gpu':name,'cuda_devices':torch.cuda.device_count(),'cuda':torch.version.cuda,'nms':'PASS'}))
'''
gpu_result = subprocess.run([sys.executable, '-c', gpu_probe, 'allow' if ALLOW_OTHER_GPU else 'strict'],
                            env=ENV, text=True, capture_output=True)
if gpu_result.returncode:
    print(gpu_result.stderr)
    raise RuntimeError('Préparation GPU arrêtée ; consulter le message ci-dessus.')
print(gpu_result.stdout)
(LOG_DIR / ('environment_' + SESSION_ID + '.json')).write_text(
    json.dumps({'versions': actual, 'gpu': json.loads(gpu_result.stdout), 'CUDA_VISIBLE_DEVICES': '0'}, indent=2),
    encoding='utf-8')
"""

DOCUMENTS = """
portable = json.loads((PROJECT / 'portable_manifest.json').read_bytes())
inventory = json.loads((PROJECT / 'data_files_manifest.json').read_bytes())
def show_inputs(depth=4):
    '''Print the attached input tree (folders only, a few levels) to locate the data.'''
    for path in sorted(INPUT_ROOT.rglob('*')):
        relative = path.relative_to(INPUT_ROOT)
        if path.is_dir() and len(relative.parts) <= depth:
            print('  ' * (len(relative.parts) - 1) + relative.parts[-1] + '/')

def find_data_source():
    '''One data ZIP or extracted folder; with several identical copies take the first (every file is hash-checked).'''
    marker = PurePosixPath(inventory['files'][0]['path'])
    if DATA_INPUT is not None:
        return [discover_source(INPUT_ROOT, 'dsec_mod_trainval_inputs.zip', marker.as_posix(), DATA_INPUT)]
    archives = sorted({p.resolve() for p in INPUT_ROOT.rglob('dsec_mod_trainval_inputs.zip') if p.is_file()})
    folders = set()
    for path in INPUT_ROOT.rglob(marker.name):
        if path.is_file() and tuple(path.parts[-len(marker.parts):]) == marker.parts:
            base = path
            for _ in marker.parts:
                base = base.parent
            folders.add(base.resolve())
    candidates = archives + sorted(folders)
    if not candidates:
        print('Contenu de /kaggle/input :')
        show_inputs()
        raise FileNotFoundError('Données introuvables : attacher le dataset contenant dsec_mod_trainval_inputs.zip '
                                '(ou son dossier décompressé DSEC_MOD_training/...).')
    if len(candidates) > 1:
        print('Plusieurs copies des données trouvées ; essai dans l’ordre (chaque fichier est vérifié) :')
        for candidate in candidates:
            print('  ', candidate)
    return candidates

data_staging, failures = None, []
for data_source in find_data_source():
    try:
        data_staging = stage_files(data_source, DATA_ROOT, inventory['files'])
        print('Source des données :', data_source)
        break
    except (FileNotFoundError, ValueError) as error:
        failures.append((str(data_source), str(error)))
        print('Copie incomplète ou différente, suivante :', data_source, '->', error)
if data_staging is None:
    raise RuntimeError('Aucune copie des données ne correspond à l’inventaire : ' + repr(failures))
print('Données vérifiées :', data_staging['files'], 'fichiers,', data_staging['verified_bytes'], 'octets')
base_config = json.loads((PROJECT / 'configs/phase4_detection.json').read_bytes())
base_approval = json.loads((PROJECT / 'docs/CHECKPOINT_3.json').read_bytes())
REGISTRY = PROJECT / 'configs/controlled_detection_trials.json'
config, manifest, approval = build_runtime_documents(base_config, base_approval, portable,
    sha256_file(REGISTRY), str(PROJECT), str(DATA_ROOT), TRIAL_ID)
runtime = PROJECT / 'runtime'
runtime.mkdir(parents=True, exist_ok=True)
documents = {
    'config.json': (json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + '\\n').encode(),
    'manifest.json': (json.dumps(manifest, indent=1) + '\\n').encode(),
    'checkpoint3.json': (json.dumps(approval, indent=2, ensure_ascii=False, allow_nan=False) + '\\n').encode(),
}
if RESUME:
    signed = json.loads((RUN_DIR / 'run_metadata.json').read_bytes())
    for name, key in (('config.json', 'config_sha256'), ('manifest.json', 'manifest_sha256'),
                      ('checkpoint3.json', 'checkpoint3_sha256')):
        if sha256(documents[name]).hexdigest() != signed[key]:
            raise ValueError('Reconstruction différente du document signé de cet essai : ' + name)
for name, raw in documents.items():
    destination = runtime / name
    if destination.exists() and destination.read_bytes() != raw:
        raise FileExistsError('Document local différent : ' + str(destination))
    destination.write_bytes(raw)
(LOG_DIR / ('data_staging_' + SESSION_ID + '.json')).write_text(json.dumps(data_staging, indent=2), encoding='utf-8')
print('Documents d’exécution prêts.')
"""

PREFLIGHT = """
base_command = [sys.executable, '-u', str(PROJECT / 'scripts/train_controlled_detection.py'),
    '--trial', TRIAL_ID, '--registry', str(REGISTRY), '--config', str(runtime / 'config.json'),
    '--manifest', str(runtime / 'manifest.json'), '--checkpoint', str(runtime / 'checkpoint3.json'),
    '--output-dir', str(RUN_DIR), '--preflight-file', str(PREFLIGHT)]
subprocess.run(base_command + ['--preflight-only'], cwd=PROJECT, env=ENV, check=True)
proof = json.loads(PREFLIGHT.read_bytes())
if proof['payload']['versions'] != EXPECTED_VERSIONS or proof['hardware']['cuda_device_count'] != 1:
    raise RuntimeError('Préflight incompatible avec le protocole de référence.')
print('Préflight prêt. La cellule suivante lance l’entraînement.')
"""

TRAIN = r"""
def export_run():
    destination = OUTPUT_ROOT / (TRIAL_RUN + '_kaggle.zip')
    temporary = OUTPUT_ROOT / ('.' + TRIAL_RUN + '_' + uuid.uuid4().hex + '.partial')
    if not RUN_DIR.is_dir():
        return None  # the runner stopped before creating its output folder; keep its own error visible
    files = sorted(p for p in RUN_DIR.iterdir() if p.is_file() and _allowed_run_file(p.name))
    if not RUN_REQUIRED <= {p.name for p in files}:
        return None  # nothing committed yet
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, TRIAL_RUN + '/' + path.name)
        if any((p.stat().st_size, p.stat().st_mtime_ns) != before[p.name] for p in files):
            raise RuntimeError('Le run change pendant la copie ; prochain instantané requis.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination

command = base_command + ['--train']
if RESUME:
    command += ['--resume', str(RUN_DIR / 'last.pt')]
log_path = LOG_DIR / ('training_' + TRIAL_ID + '_' + SESSION_ID + '.log')
process, last_displayed, last_saved_epoch = None, None, -1
try:
    with log_path.open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=PROJECT, env=ENV, stdout=log, stderr=subprocess.STDOUT, text=True)
        while process.poll() is None:
            try:
                progress = json.loads((RUN_DIR / 'progress.json').read_bytes())
                display = {k: progress.get(k) for k in ('status', 'epoch', 'stage', 'completed_batches',
                                                       'total_batches', 'completed_epochs', 'best_AP50')}
                if display != last_displayed:
                    print(display, flush=True)
                    last_displayed = display
                if progress.get('completed_epochs', 0) > last_saved_epoch:
                    try:
                        if export_run() is not None:
                            last_saved_epoch = progress.get('completed_epochs', 0)
                    except RuntimeError:
                        pass
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(10)
    if process.returncode:
        print(log_path.read_text(encoding='utf-8')[-16000:])
        raise RuntimeError(f'Processus arrêté (code {process.returncode}). Journal : {log_path}')
finally:
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=60)
    print('Archive sauvegardée :', export_run())
"""

SUMMARY = """
print(json.loads((RUN_DIR / 'progress.json').read_bytes()))
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print({k: row.get(k) for k in ('epoch', 'train_mean_loss', 'validation_mean_loss', 'validation_AP50')})
print('À télécharger (onglet Output) :', OUTPUT_ROOT / (TRIAL_RUN + '_kaggle.zip'))
"""


def _cell(cells, kind, source):
    source = source.strip() + "\n"
    item = {"cell_type": kind, "id": f"kaggle-trials-{len(cells):02d}", "metadata": {},
            "source": source.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(source)
        item.update(execution_count=None, outputs=[])
    cells.append(item)


def make_notebook():
    with ZipFile(KIT) as archive:
        entries = [{"path": n, "bytes": archive.getinfo(n).file_size, "sha256": sha256(archive.read(n)).hexdigest()}
                   for n in archive.namelist()]
        registry = json.loads(archive.read("configs/controlled_detection_trials.json"))
    trials = list(registry["trials"])
    if DEFAULT_TRIAL not in trials or any(t not in trials for t in FINISHED):
        raise ValueError("Registry does not contain the expected trials")
    versions = json.loads((REFERENCE_RUN / "run_metadata.json").read_text(encoding="utf-8"))["versions"]
    settings = (SETTINGS.replace("__DEFAULT_TRIAL__", DEFAULT_TRIAL)
                .replace("__TRIALS__", ", ".join(t for t in trials if t not in FINISHED)))
    constants = ("AVAILABLE_TRIALS = " + repr(trials) + "\nFINISHED_TRIALS = " + repr(list(FINISHED))
                 + "\nEXPECTED_VERSIONS = " + repr(versions) + "\nKIT_NAME = " + repr(KIT_NAME)
                 + "\nCODE_ENTRIES = " + repr(entries) + "\n")
    cells = []
    _cell(cells, "markdown", INTRO)
    _cell(cells, "code", constants + settings)
    _cell(cells, "code", (ROOT / "scripts/kaggle_input_staging.py").read_text(encoding="utf-8"))
    _cell(cells, "code", INPUTS)
    _cell(cells, "markdown", "## Versions et GPU\n\nMêmes versions que la référence ; un seul GPU visible (T4).")
    _cell(cells, "code", ENVIRONMENT)
    _cell(cells, "markdown", "## Données et documents d'exécution\n\nCopie vérifiée des seules entrées train/validation.")
    _cell(cells, "code", inspect.getsource(build_runtime_documents) + "\n" + DOCUMENTS)
    _cell(cells, "markdown", "## Préflight\n\nForward CUDA sans backward ni mise à jour.")
    _cell(cells, "code", PREFLIGHT)
    _cell(cells, "markdown", "## Entraînement (5 époques, ~15 min chacune sur T4)\n\n"
                             "Le ZIP du run est actualisé après chaque époque terminée.")
    _cell(cells, "code", TRAIN)
    _cell(cells, "code", SUMMARY)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                         "name": "python3"},
                                          "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def build():
    notebook = make_notebook()
    raw = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / NOTEBOOK).write_bytes(raw)
    shutil.copy2(KIT, OUTPUT / KIT_NAME)
    proof = {"status": "PREPARED_NOT_RUN_ON_KAGGLE", "notebook_sha256": sha256(raw).hexdigest(),
             "code_kit": KIT_NAME, "code_kit_sha256": sha256((OUTPUT / KIT_NAME).read_bytes()).hexdigest(),
             "code_kit_identical_to": str(KIT.relative_to(ROOT)).replace("\\", "/"),
             "default_trial": DEFAULT_TRIAL, "finished_trials_refused": list(FINISHED),
             "expected_versions_from": str(REFERENCE_RUN.relative_to(ROOT)).replace("\\", "/"),
             "builder_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
             "training_executed": False, "Kaggle_GPU_executed": False, "official_test_evaluated": False}
    (OUTPUT / "preparation.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    build()
