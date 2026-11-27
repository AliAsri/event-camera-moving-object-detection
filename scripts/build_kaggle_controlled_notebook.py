"""Build Kaggle notebook 12 for strict continuation of the interrupted reference."""

import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "deliverables/priority_corrections_20261115/controlled_detection/pfe_controlled_detection_colab.zip"
BASE_SHA = "dcdab0c6f940142c24badacfc6fff1889cb8590f50f2749afe2620f0bb3dd018"
ORIGINAL_RUN = ROOT / "results/imported/reference_partial_20261117/controlled_faster_reference_v1"
NOTEBOOK = "12_controlled_detection_kaggle.ipynb"
OUTPUT = ROOT / "deliverables/kaggle_reference_20261117"


def build_runtime_documents(base_config, base_approval, portable, registry_sha, project_path, data_root, trial_id):
    """Reproduce the original Colab bytes without machine-dependent path resolution."""
    project, data = PurePosixPath(project_path), PurePosixPath(data_root)
    rows = []
    for original in portable["rows"]:
        row = dict(original)
        for key in ("annotation_path", "event_path", "rectify_map_path", "rgb_path"):
            row[key] = str(data / PurePosixPath(row[key]))
        rows.append(row)
    manifest = {**portable, "path_style": "absolute_runtime_paths", "rows": rows}
    manifest_raw = (json.dumps(manifest, indent=1) + "\n").encode()
    config = json.loads(json.dumps(base_config))
    approval = json.loads(json.dumps(base_approval))
    config.update(dataset_root=str(data), manifest=str(project / "runtime/manifest.json"),
                  backbone_cache=str(project / "model_cache"), training_enabled=True, gpu_resources_verified=False)
    approval.update(training_enabled=True, gpu_resources_verified=False)
    for key in ("gpu_evidence_ref", "gpu_manifest_sha256", "gpu_model", "gpu_learning_rate"):
        approval.pop(key, None)
    approval.setdefault("training_authorization", {})["controlled_detection"] = {
        "trial": trial_id, "registry_sha256": registry_sha,
        "manifest_sha256": sha256(manifest_raw).hexdigest(),
        "prepared_by": "student", "prepared_at": "2026-11-15"}
    return config, manifest, approval


def make_notebook():
    if sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("The signed original code kit differs.")
    with ZipFile(BASE) as archive:
        entries = [{"path": n, "bytes": archive.getinfo(n).file_size, "sha256": sha256(archive.read(n)).hexdigest()}
                   for n in archive.namelist()]
    expected = json.loads((ORIGINAL_RUN / "run_metadata.json").read_bytes())
    cells = []

    def cell(kind, source):
        source = source.strip() + "\n"
        item = {"cell_type": kind, "id": f"kaggle-control-{len(cells):02d}", "metadata": {},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", """# Notebook 12 — reprise de la référence sur Kaggle

Importer ce notebook, sélectionner **GPU T4 x2** et activer **Internet**.
Ajouter comme inputs privés les fichiers existants :

1. `pfe_controlled_detection_colab.zip` ;
2. `dsec_mod_trainval_inputs.zip` ;
3. `controlled_faster_reference_v1-20261117T202833Z-1-001.zip`.

Kaggle peut décompresser les archives : les deux formats sont acceptés.
La référence reprend à l’époque **3**, depuis les deux époques sauvegardées.
Un seul GPU est visible pour conserver le protocole et les états RNG.
Le test officiel est exclu. Les cellules de préparation ne lancent pas l’apprentissage.

Les chemins signés `/content` sont recréés comme vrais dossiers temporaires.
Les sorties vont dans `/kaggle/working/outputs`. Si l’environnement ne permet
pas la reprise signée, une erreur explicite arrête la préparation.
""")
    cell("code", """
from pathlib import Path, PurePosixPath
from hashlib import sha256
import csv, json, os, subprocess, sys, time, uuid, zipfile

TRIAL_ID = 'faster_reference'
RESUME = True
AUTO_INSTALL_RESUME_VERSIONS = True
# Facultatif : chemins explicites vers un ZIP ou son dossier décompressé.
CODE_INPUT = None
DATA_INPUT = None
RESUME_INPUT = None
INPUT_ROOT = Path('/kaggle/input')
OUTPUT_ROOT = Path('/kaggle/working')
PROJECT = Path('/content/pfe_controlled_detection/faster_reference')
DATA_ROOT = Path('/content/dsec_mod')
RUN_DIR = OUTPUT_ROOT / 'outputs/controlled_faster_reference_v1'
LOG_DIR = OUTPUT_ROOT / 'pfe_kaggle_logs'
if TRIAL_ID != 'faster_reference' or RESUME is not True:
    raise ValueError('Cette version reprend la référence interrompue ; conserver TRIAL_ID et RESUME=True.')
ENV = os.environ.copy()
ENV['CUDA_VISIBLE_DEVICES'] = '0'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
SESSION_ID = uuid.uuid4().hex[:8]
PREFLIGHT = LOG_DIR / ('preflight_' + SESSION_ID + '.json')
""" + "\nEXPECTED = " + repr(expected) + "\nCODE_ENTRIES = " + repr(entries)
         + "\nCODE_ARCHIVE_SHA256 = " + repr(BASE_SHA))
    cell("code", (ROOT / "scripts/kaggle_input_staging.py").read_text(encoding="utf-8"))
    cell("code", """
ensure_real_directory(PROJECT)
ensure_real_directory(DATA_ROOT)
code_source = discover_source(INPUT_ROOT, 'pfe_controlled_detection_colab.zip', 'portable_manifest.json', CODE_INPUT)
if code_source.is_file() and sha256_file(code_source) != CODE_ARCHIVE_SHA256:
    raise ValueError('Le ZIP de code diffère du kit signé.')
code_staging = stage_files(code_source, PROJECT, CODE_ENTRIES)
resume_source = discover_source(INPUT_ROOT, 'controlled_faster_reference_v1-20261117T202833Z-1-001.zip',
                                'run_metadata.json', RESUME_INPUT) if not (RUN_DIR / 'last.pt').is_file() else None
resume_staging = import_resume(resume_source, RUN_DIR, EXPECTED['run_signature'], EXPECTED['config_sha256'])
print('Code :', code_source)
print('Run :', RUN_DIR, resume_staging)
(LOG_DIR / ('input_staging_' + SESSION_ID + '.json')).write_text(
    json.dumps({'code': code_staging, 'resume': resume_staging}, indent=2), encoding='utf-8')
""")
    cell("markdown", """## Versions et GPU avant de copier les données

La reprise exige les six versions enregistrées dans le checkpoint. Les paquets
manquants ou différents sont installés si `AUTO_INSTALL_RESUME_VERSIONS=True`.
PyTorch/torchvision utilisent l’index CUDA officiel ; aucun poids de backbone
n’est téléchargé. Tous les calculs utilisent des sous-processus propres afin
d’éviter des bibliothèques déjà importées dans le kernel Kaggle.
""")
    cell("code", r"""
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
different = {k: (actual.get(k), v) for k, v in EXPECTED['versions'].items() if actual.get(k) != v}
if different and not AUTO_INSTALL_RESUME_VERSIONS:
    raise RuntimeError('Versions incompatibles avec la reprise : ' + repr(different))
if any(k in different for k in ('torch', 'torchvision')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
                    'torch==' + EXPECTED['versions']['torch'], 'torchvision==' + EXPECTED['versions']['torchvision'],
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], env=ENV, check=True)
other = [k + '==' + v for k, v in EXPECTED['versions'].items() if k not in ('torch', 'torchvision')]
if any(k in different for k in ('numpy', 'h5py', 'hdf5plugin', 'pycocotools')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', *other], env=ENV, check=True)
actual = installed_versions()
if actual != EXPECTED['versions']:
    raise RuntimeError('Les versions exactes n’ont pas été rétablies : ' + repr(actual))
gpu_probe = r'''
import json, torch
from torchvision.ops import nms
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError('Sélectionner GPU T4 x2 ; un seul GPU doit être visible dans ce processus.')
name = torch.cuda.get_device_name(0)
if name != 'Tesla T4':
    raise RuntimeError('La reprise contrôlée attend le GPU original Tesla T4, trouvé : ' + name)
if str(torch.version.cuda) != '13.0':
    raise RuntimeError('Build CUDA différent de la session originale.')
assert nms(torch.tensor([[0.,0.,10.,10.]],device='cuda'), torch.tensor([.5],device='cuda'),.5).tolist()==[0]
print(json.dumps({'gpu':name,'cuda_devices':torch.cuda.device_count(),'cuda':torch.version.cuda,'nms':'PASS'}))
'''
gpu_result = subprocess.run([sys.executable, '-c', gpu_probe], env=ENV, text=True, capture_output=True)
if gpu_result.returncode:
    print(gpu_result.stderr)
    raise RuntimeError('Préparation GPU arrêtée ; consulter le message ci-dessus.')
print(gpu_result.stdout)
(LOG_DIR / ('environment_' + SESSION_ID + '.json')).write_text(
    json.dumps({'versions': actual, 'gpu': json.loads(gpu_result.stdout), 'CUDA_VISIBLE_DEVICES': '0'}, indent=2), encoding='utf-8')
""")
    cell("markdown", """## Données et documents signés

Réutilisation des fichiers présents ou copie vérifiée des seules entrées
train/validation. Les dossiers temporaires `/content` ne sont pas des sorties
à télécharger. Les trois documents doivent retrouver exactement leurs SHA
Colab avant le préflight : aucun changement de signature n’est autorisé.
""")
    cell("code", inspect.getsource(build_runtime_documents) + "\n" + """
portable = json.loads((PROJECT / 'portable_manifest.json').read_bytes())
inventory = json.loads((PROJECT / 'data_files_manifest.json').read_bytes())
data_source = discover_source(INPUT_ROOT, 'dsec_mod_trainval_inputs.zip', inventory['files'][0]['path'], DATA_INPUT)
data_staging = stage_files(data_source, DATA_ROOT, inventory['files'])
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
expected_hashes = {'config.json': EXPECTED['config_sha256'], 'manifest.json': EXPECTED['manifest_sha256'],
                   'checkpoint3.json': EXPECTED['checkpoint3_sha256']}
for name, raw in documents.items():
    if sha256(raw).hexdigest() != expected_hashes[name]:
        raise ValueError('Reconstruction différente du document signé : ' + name)
    destination = runtime / name
    if destination.exists() and destination.read_bytes() != raw:
        raise FileExistsError('Document local différent : ' + str(destination))
    destination.write_bytes(raw)
for name, expected_sha in EXPECTED['code_sha256'].items():
    if sha256_file(PROJECT / name) != expected_sha:
        raise ValueError('Source d’apprentissage modifiée : ' + name)
(LOG_DIR / ('data_staging_' + SESSION_ID + '.json')).write_text(json.dumps(data_staging, indent=2), encoding='utf-8')
print('Config, manifeste, Checkpoint 3 et six sources : SHA identiques à Colab.')
""")
    cell("markdown", """## Nouveau préflight de la même référence

Forward CUDA sur de vraies fenêtres, sans backward ni mise à jour. Le runner
conserve ses gardes de signature, d’optimiseur et de RNG pour la reprise.
""")
    cell("code", """
base_command = [sys.executable, '-u', str(PROJECT / 'scripts/train_controlled_detection.py'),
    '--trial', TRIAL_ID, '--registry', str(REGISTRY), '--config', str(runtime / 'config.json'),
    '--manifest', str(runtime / 'manifest.json'), '--checkpoint', str(runtime / 'checkpoint3.json'),
    '--output-dir', str(RUN_DIR), '--preflight-file', str(PREFLIGHT)]
subprocess.run(base_command + ['--preflight-only'], cwd=PROJECT, env=ENV, check=True)
proof = json.loads(PREFLIGHT.read_bytes())
if proof['payload']['versions'] != EXPECTED['versions'] or proof['hardware']['cuda_device_count'] != 1:
    raise RuntimeError('Préflight incompatible avec le checkpoint d’origine.')
print('Préflight prêt. La prochaine cellule lance la reprise.')
""")
    cell("markdown", """## Reprendre l’entraînement — exécuter quand prêt

Cette cellule reprend `last.pt` et les états d’optimiseur/RNG. Pour l’archive
fournie, elle refait l’époque 3 puis termine 4 et 5. Le dossier existant est
conservé. Progression et journaux sont visibles ; un ZIP est actualisé après
chaque époque commise et à la sortie du processus.

Les résultats sont dans `/kaggle/working/outputs` et le ZIP dans
`/kaggle/working`. Sauvegarder une version avec les outputs et télécharger les
résultats ; l’espace de travail ne remplace pas une sauvegarde après une coupure.
""")
    cell("code", r"""
def export_run():
    destination = OUTPUT_ROOT / (RUN_DIR.name + '_kaggle.zip')
    temporary = OUTPUT_ROOT / ('.' + RUN_DIR.name + '_' + uuid.uuid4().hex + '.partial')
    files = sorted(p for p in RUN_DIR.iterdir() if p.is_file() and _allowed_run_file(p.name))
    if not RUN_REQUIRED <= {p.name for p in files}:
        raise RuntimeError('Le run ne contient pas encore tous les fichiers de reprise requis.')
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, RUN_DIR.name + '/' + path.name)
        after_names = {p.name for p in RUN_DIR.iterdir() if p.is_file() and _allowed_run_file(p.name)}
        if after_names != set(before) or any(not p.is_file() or (p.stat().st_size, p.stat().st_mtime_ns) != before[p.name] for p in files):
            raise RuntimeError('Le run change pendant la copie ; prochain instantané requis.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination

export_run()
log_path = LOG_DIR / ('training_' + SESSION_ID + '.log')
process = None
last_displayed = None
last_saved_epoch = json.loads((RUN_DIR / 'progress.json').read_bytes()).get('completed_epochs', 0)
try:
    with log_path.open('x', encoding='utf-8') as log:
        process = subprocess.Popen(base_command + ['--train', '--resume', str(RUN_DIR / 'last.pt')],
                                   cwd=PROJECT, env=ENV, stdout=log, stderr=subprocess.STDOUT, text=True)
        while process.poll() is None:
            try:
                progress = json.loads((RUN_DIR / 'progress.json').read_bytes())
                display = {k: progress.get(k) for k in ('status', 'epoch', 'stage', 'completed_batches', 'total_batches', 'completed_epochs', 'best_AP50')}
                if display != last_displayed:
                    print(display, flush=True)
                    last_displayed = display
                if progress.get('completed_epochs', 0) > last_saved_epoch:
                    try:
                        export_run()
                        last_saved_epoch = progress.get('completed_epochs', 0)
                    except RuntimeError:
                        pass
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(10)
    if process.returncode:
        print(log_path.read_text(encoding='utf-8')[-16000:])
        raise RuntimeError(f'Processus arrêté (code {process.returncode}). Journal : {log_path}')
except KeyboardInterrupt:
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=60)
    raise
finally:
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=60)
    print('Archive sauvegardée :', export_run())
""")
    cell("code", """
print(json.loads((RUN_DIR / 'progress.json').read_bytes()))
with (RUN_DIR / 'epochs.csv').open(encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
        print({k: row[k] for k in ('epoch', 'train_mean_loss', 'validation_AP50')})
print('Résultats à télécharger :', OUTPUT_ROOT / (RUN_DIR.name + '_kaggle.zip'))
print('Journaux :', LOG_DIR)
""")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def build():
    if OUTPUT.exists():
        raise FileExistsError("Existing delivery is preserved.")
    notebook = make_notebook()
    raw = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    OUTPUT.mkdir(parents=True)
    (ROOT / "notebooks" / NOTEBOOK).write_bytes(raw)
    (OUTPUT / NOTEBOOK).write_bytes(raw)
    proof = {"status": "PREPARED_NOT_RUN_ON_KAGGLE", "prepared_date_local": "2026-11-17",
             "notebook_sha256": sha256(raw).hexdigest(), "original_code_archive_sha256": BASE_SHA,
             "resume_run": "controlled_faster_reference_v1", "resume_committed_epoch": 2,
             "source_sha256": {"scripts/build_kaggle_controlled_notebook.py": sha256(Path(__file__).read_bytes()).hexdigest(),
                               "scripts/kaggle_input_staging.py": sha256((ROOT / "scripts/kaggle_input_staging.py").read_bytes()).hexdigest()},
             "signed_training_sources_modified": False, "training_executed": False, "Kaggle_GPU_executed": False,
             "official_test_evaluated": False}
    (OUTPUT / "preparation.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    build()
