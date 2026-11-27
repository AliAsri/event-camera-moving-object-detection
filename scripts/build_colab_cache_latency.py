"""Package a validation-only paired cache latency notebook, without execution."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import build_latency_colab_bundle as base

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "14_detection_cache_latency_colab.ipynb"
ARCHIVE = "pfe_cache_latency_colab.zip"
BASE_FACTORY = base.build_notebook
GUIDE = """# Latence complète avec/sans cache — Colab

Kit préparé, non exécuté. Aucun entraînement ni évaluation du test officiel.
Le benchmark conserve les deux détecteurs sélectionnés et compare les mêmes
30 images de validation, trois répétitions et dix warm-ups par mode et modèle.
Les 180 paires mesurées sont vérifiées exactement, hors chronométrage.
Faire ces mesures après la fin de l’entraînement, dans une session sans autre
calcul lourd ; aucun benchmark ne doit chevaucher l’apprentissage sur le GPU.

## Fichiers

Dans Mon Drive/PFE, déposer pfe_cache_latency_colab.zip et conserver les archives :

- dsec_mod_trainval_inputs.zip ;
- outputs-20261110T162440Z-1-001.zip ;
- fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip.

Ouvrir 14_detection_cache_latency_colab.ipynb, vérifier DRIVE_FOLDER, sélectionner
un GPU puis exécuter dans l’ordre. Seuls les939 fichiers de validation sont
copiés vers /content, environ1,05Go. Aucun nouveau ZIP de données.

Les sorties vont dans outputs/cache_pipeline_t4_gpu_v1, avec journaux dans
outputs/cache_pipeline_logs_v1. Choisir de nouveaux noms pour une autre mesure ;
un dossier existant est refusé. Ce benchmark ne se reprend pas à mi-course.
RUN_CPU_MODELS=False conserve uniquement le passage GPU ; True ajoute un relevé
distinct sur le CPU Colab, sans le confondre avec les mesures locales.

## Portée

Calcul complet : lecture/sélection, carte, rectification, représentation,
transfert, modèle natif (redimensionnement/NMS inclus), copie/filtre de sortie.
La construction des GT, les métriques, la parité et les empreintes sont exclues.
Le lecteur/cache conserve au plus deux HDF5 et deux cartes par processus,
sans cache de frames ou prédictions. Les ordres de modes sont alternés.
Le cache OS n’est ni vidé ni contrôlé ; aucune lecture disque à froid affirmée.

Les sorties requests.csv, summary.csv, metadata.json et progress.json distinguent
les modes reopened/cached. Télécharger le dossier complet et les journaux après
la fin. Les nouveaux temps ne remplacent pas les latences historiques.
Une différence de médianes n’établit pas à elle seule un gain stable ou temps réel.
"""


def build_notebook():
    notebook = BASE_FACTORY()
    replacement = {
        "pfe_latency_colab.zip": ARCHIVE,
        "/content/pfe_detection_latency": "/content/pfe_detection_cache_latency",
        "'detection_latency_t4_gpu'": "'cache_pipeline_t4_gpu_v1'",
        "'detection_latency_colab_cpu'": "'cache_pipeline_colab_cpu_v1'",
        "'detection_latency_logs'": "'cache_pipeline_logs_v1'",
        "RUN_CPU_MODELS = True": "RUN_CPU_MODELS = False",
        "scripts/benchmark_detection_latency.py": "scripts/benchmark_detection_cache_ablation.py",
        "'baseline_active_regions', 'ssdlite320'": "'ssdlite320'",
        "latency_summary.csv": "summary.csv",
    }
    for index, cell in enumerate(notebook["cells"]):
        text = "".join(cell["source"])
        for left, right in replacement.items():
            text = text.replace(left, right)
        if cell["cell_type"] == "markdown" and text.startswith("# Latence de détection"):
            text = "# Latence complète avec et sans cache\n\nDeux détecteurs sélectionnés, validation uniquement. Aucun entraînement ni nouvelle sélection sur test. Comparaison appariée des modes reopened/cached ; un cache borné conserve les fichiers/cartes, sans conserver les frames ou prédictions.\n"
        elif cell["cell_type"] == "markdown" and "## Mesure de latence" in text:
            text = "## Mesure appariée de latence\n\nTrente exemples, trois permutations identiques, dix warm-ups par mode et modèle. Chaque paire compare exactement événements, représentation et prédictions hors chronométrage. Les modes sont alternés ; le cache OS reste non contrôlé. Le calcul complet inclut lecture, carte, rectification, représentation, transfert, modèle natif et sortie filtrée ; GT et métriques exclus.\n"
        cell["id"] = f"cache-latency-{index:02d}"
        cell["source"] = text.splitlines(keepends=True)
        if cell["cell_type"] == "code": ast.parse(text)
    return notebook


def build():
    output = ROOT / "deliverables/cache_latency_colab_20261116"
    if output.exists():
        raise FileExistsError("Choose a separate release; existing kits are preserved.")
    output.mkdir(parents=True)
    original = (base.OUTPUT, base.NOTEBOOK, base.GUIDE, base.build_notebook)
    with tempfile.TemporaryDirectory(prefix=".cache-kit-", dir=output) as temporary:
        temporary = Path(temporary).resolve()
        assert temporary.is_relative_to(output.resolve())
        try:
            base.OUTPUT, base.NOTEBOOK, base.GUIDE, base.build_notebook = temporary, NOTEBOOK, GUIDE, build_notebook
            base.main()
        finally:
            base.OUTPUT, base.NOTEBOOK, base.GUIDE, base.build_notebook = original
        destination = output / ARCHIVE
        with ZipFile(temporary/"pfe_latency_colab.zip") as source, ZipFile(destination, "w", ZIP_DEFLATED) as target:
            for item in source.infolist():
                target.writestr(item, source.read(item.filename))
            target.write(ROOT/"scripts/benchmark_detection_cache_ablation.py", "scripts/benchmark_detection_cache_ablation.py")
        with ZipFile(destination) as archive:
            assert archive.testzip() is None
            assert len(archive.namelist()) == len(set(archive.namelist()))
            hashes = {}
            for name in archive.namelist():
                if name.endswith(".py"):
                    value = archive.read(name)
                    if value != (ROOT/name).read_bytes():
                        raise ValueError(f"Source changed while packaging: {name}")
                    hashes[name] = sha256(value).hexdigest()
        shutil.copy2(ROOT/"notebooks"/NOTEBOOK, output/NOTEBOOK)
    (output/"LIRE_LATENCE_CACHE.md").write_text(GUIDE, encoding="utf-8")
    proof = {"status":"PREPARED_NOT_RUN", "prepared_date_local":"2026-11-16",
             "archive_sha256":sha256(destination.read_bytes()).hexdigest(),
             "notebook_sha256":sha256((output/NOTEBOOK).read_bytes()).hexdigest(),
             "source_file_sha256":hashes, "data_archive_reused":"dsec_mod_trainval_inputs.zip",
             "training_executed":False, "GPU_benchmark_executed":False, "official_test_loaded":False}
    (output/"preparation.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")
    print(output)


if __name__ == "__main__":
    build()
