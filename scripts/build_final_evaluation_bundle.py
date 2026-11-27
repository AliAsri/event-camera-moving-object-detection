"""Package the frozen validation choices and the official-test evaluation code."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

from colab_setup import sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables/final_evaluation_colab"


def main():
    config_path = ROOT / "configs/phase4_final_evaluation.json"
    config = json.loads(config_path.read_bytes())
    if config["status"] != "FROZEN_ON_VALIDATION":
        raise ValueError("Finish validation and freeze the final configuration before packaging.")
    evidence_path = ROOT / config["selection"]["validation_evidence"]
    if sha256_file(evidence_path) != config["selection"]["validation_evidence_sha256"]:
        raise ValueError("The frozen validation evidence has changed.")
    evidence = json.loads(evidence_path.read_bytes())
    thresholds = {row["method"]: row["score_threshold"] for row in evidence["summary"]}
    expected_methods = {"ssdlite320": "ssdlite320_lr0p005",
                        "fasterrcnn_mobilenet_v3_large_fpn": "fasterrcnn_lr0p001"}
    if any(config["baseline"][key] != value for key, value in evidence["baseline_parameters"].items()):
        raise ValueError("Baseline parameters differ from the validation selection.")
    if config["baseline"]["score_threshold"] != thresholds["active_regions"]:
        raise ValueError("Baseline threshold differs from the validation selection.")
    for detector in config["detectors"]:
        if detector["score_threshold"] != thresholds[expected_methods[detector["model"]]]:
            raise ValueError("Detector threshold differs from the validation selection.")
    inventory = json.loads((OUTPUT / "test_files_manifest.json").read_bytes())
    inventory_sha = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    if inventory_sha != config["test_file_manifest_sha256"]:
        raise ValueError("Test file manifest differs from the frozen configuration.")
    data_path = OUTPUT / "dsec_mod_test_inputs.zip"
    if data_path.stat().st_size != inventory["archive_bytes"]:
        raise ValueError("The test data ZIP has a different size.")

    profile = json.loads((ROOT / "results/reports/phase4_pretrained_model_checks.json").read_bytes())
    weights = profile["backbone"]
    weights_source = ROOT / weights["cache_file"]
    if sha256_file(weights_source) != weights["sha256"]:
        raise ValueError("The cached ImageNet backbone differs from its verified hash.")
    weight_name = f"model_cache/checkpoints/{weights_source.name}"
    modules = ("__init__", "detection_baseline", "detection_data", "detection_metrics", "detection_models",
               "detection_training", "mod_data", "io", "rectification", "representations")
    files = {f"src/pfe_events/{name}.py": ROOT / f"src/pfe_events/{name}.py" for name in modules}
    files.update({name: ROOT / name for name in (
        "scripts/evaluate_mod_test.py", "scripts/predict_mod_detector.py", "scripts/colab_setup.py",
        "scripts/train_detection.py", "configs/phase4_final_evaluation.json",
    )})
    files.update({name: OUTPUT / name for name in ("portable_test_manifest.json", "test_files_manifest.json")})
    files.update({weight_name: weights_source, "README.md": ROOT / "docs/COLAB_FINAL_EVALUATION.md",
                  "requirements-colab.txt": ROOT / "requirements-colab-ssdlite.txt"})
    release = {
        "frozen_config_sha256": sha256_file(config_path),
        "test_file_manifest_sha256": inventory_sha,
        "test_archive_bytes": inventory["archive_bytes"],
        "test_examples": config["expected_test_examples"],
        "selected_run_archives": [item["archive_file"] for item in config["detectors"]],
    }
    destination = OUTPUT / "pfe_final_evaluation_colab.zip"
    temporary = destination.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("weights_info.json", json.dumps({**weights, "cache_file": weight_name}, indent=2))
        archive.writestr("release_info.json", json.dumps(release, indent=2))
    temporary.replace(destination)
    shutil.copy2(ROOT / "notebooks/09_final_detection_evaluation.ipynb", OUTPUT)
    shutil.copy2(ROOT / "docs/COLAB_FINAL_EVALUATION.md", OUTPUT / "LIRE_EVALUATION_FINALE.md")
    print(f"Final evaluation code ZIP: {destination.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
