"""Verify the third correction delivery without inference or training."""

import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_project import digest, inspect_sources, read_junit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/reports/remaining_corrections_verification_20261116.json"
JUNIT = ROOT / "results/reports/remaining_corrections_full_pytest_20261116.xml"


def load(name):
    return json.loads((ROOT / name).read_bytes())


def check_delivery(folder, archive_name, notebook_name, archive_key="archive_sha256"):
    folder = ROOT / folder
    proof = json.loads((folder / "preparation.json").read_bytes())
    archive_path = folder / archive_name
    if digest(archive_path) != proof[archive_key] or digest(folder / notebook_name) != proof["notebook_sha256"]:
        raise ValueError(f"Delivery hash differs: {folder}")
    if digest(ROOT / "notebooks" / notebook_name) != proof["notebook_sha256"]:
        raise ValueError(f"Notebook copy differs: {notebook_name}")
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None or len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError(f"Invalid delivery ZIP: {archive_path}")
        for name, expected in proof["source_file_sha256"].items():
            from hashlib import sha256
            if sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"ZIP source hash differs: {name}")
    return {"archive_sha256": digest(archive_path), "notebook_sha256": proof["notebook_sha256"],
            "recorded_sources_verified": len(proof["source_file_sha256"])}


def verify():
    if OUTPUT.exists():
        raise FileExistsError("Existing verification is preserved.")
    static = inspect_sources(ROOT)
    if any(static[k] for k in ("python_syntax_errors", "notebook_errors", "json_errors", "broken_local_markdown_links")):
        raise ValueError(f"Static checks failed: {static}")
    tests = read_junit(JUNIT)
    if any(tests[k] for k in ("failures", "errors", "skipped")):
        raise ValueError("The complete test suite must pass without skips.")
    baseline = load("results/reports/project_deep_audit_after.json")
    protected = {name: {"expected_sha256": row["expected_sha256"], "actual_sha256": digest(ROOT / name)}
                 for name, row in baseline["protected_files"].items()}
    if not all(row["expected_sha256"] == row["actual_sha256"] for row in protected.values()):
        raise ValueError("A protected scientific result changed.")
    deliveries = {}
    for folder, archive, notebook, key in (
        ("deliverables/priority_corrections_20261114/fasterrcnn_extension", "pfe_fasterrcnn_extension15_colab.zip", "11_fasterrcnn_colab_extension15.ipynb", "code_archive_sha256"),
        ("deliverables/priority_corrections_20261115/controlled_detection", "pfe_controlled_detection_colab.zip", "12_controlled_detection_trials.ipynb", "code_archive_sha256"),
        ("deliverables/cache_latency_colab_20261116", "pfe_cache_latency_colab.zip", "14_detection_cache_latency_colab.ipynb", "archive_sha256"),
        ("deliverables/validation_tools_20261116", "pfe_detection_validation_colab.zip", "15_detection_validation_colab.ipynb", "archive_sha256"),
    ):
        deliveries[notebook] = check_delivery(folder, archive, notebook, key)
    recovery = load("deliverables/colab_recovery_20261116/preparation.json")
    if digest(ROOT / "notebooks/13_fasterrcnn_extension15_recovery.ipynb") != recovery["notebook_sha256"]:
        raise ValueError("The recovery notebook changed.")
    deliveries["13_fasterrcnn_extension15_recovery.ipynb"] = {"notebook_sha256": recovery["notebook_sha256"], "code_zip_reused": True}
    imports = load("results/reports/validation_kit_import_20261116.json")
    if imports["status"] != "PASS" or digest(ROOT / imports["archive"]) != imports["archive_sha256"]:
        raise ValueError("Isolated validation kit import proof differs.")
    with ZipFile(ROOT / "results/reports/project_deep_audit_source_before.zip") as archive:
        previous_depth = ast.parse(archive.read("src/pfe_events/depth.py"))
    current_depth = ast.parse((ROOT / "src/pfe_events/depth.py").read_text())
    old_functions = {n.name: ast.dump(n) for n in previous_depth.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.dump(n) for n in current_depth.body if isinstance(n, ast.FunctionDef)}
    if any(new_functions.get(name) != value for name, value in old_functions.items()):
        raise ValueError("An existing disparity/depth conversion changed.")
    alignment = load("results/reports/priority_alignment_20261116_verification.json")
    if (alignment["status"] != "COMPLETE_ALL_CHECKS_PASS" or alignment["witnesses_compared"] != 320
            or alignment["witnesses_passing"] != 320):
        raise ValueError("Expanded alignment is incomplete.")
    alignment_integrity = load("results/reports/priority_alignment_20261116_integrity.json")
    if (alignment_integrity["status"] != "PASS" or alignment_integrity["image_file_sha256_and_CRC_checks"] != 925
            or alignment_integrity["original_witnesses_bit_identical_replay"] != 48
            or alignment_integrity["raw_report_sha256"] != digest(ROOT / "results/reports/priority_alignment_20261116_verification.json")):
        raise ValueError("Expanded alignment integrity checks differ.")
    cache = load("results/metrics/priority_cache_pipeline_20261116/verification.json")
    if cache["status"] != "PASS" or cache["paired_output_hash_checks"] != 180:
        raise ValueError("Cache parity verification is incomplete.")
    prototype = load("results/metrics/priority_box_depth_20261116/report.json")
    figure = load("results/metrics/priority_box_depth_20261116/figure_verification.json")
    if (figure["source_report_sha256"] != digest(ROOT / "results/metrics/priority_box_depth_20261116/report.json")
            or figure["figure_sha256"] != digest(ROOT / "results/metrics/priority_box_depth_20261116/demo_box_depth_zoom.png")):
        raise ValueError("Prototype figure provenance differs.")
    ledger = (ROOT / "docs/CORRECTIONS_PRIORITAIRES_18_POINTS.md").read_text(encoding="utf-8")
    points = []
    for number, title, detail in re.findall(r"^\| \*\*(\d+)\. ([^*]+)\*\* \| ([^|]+) \|", ledger, re.M):
        status = detail.strip().split(" — ")[0].split(" pour ")[0]
        points.append({"point": int(number), "title": title, "status": status})
    if len(points) != 18 or {p["point"] for p in points} != set(range(1, 19)):
        raise ValueError("The ledger must account for all 18 points.")
    artifacts = ["docs/CORRECTIONS_PRIORITAIRES_18_POINTS.md", "docs/ALIGNEMENT_ELARGI.md",
                 "docs/PROFONDEUR_PAR_BOITE_PROTOTYPE.md", "docs/LATENCE_CACHE_ABLATION.md",
                 "docs/EVALUATION_ESSAIS_CONTROLES.md", "results/reports/priority_third_lot_docs_before_20261116.zip",
                 "results/reports/priority_alignment_20261116_verification.json",
                 "results/reports/priority_alignment_20261116_integrity.json",
                 "results/reports/controlled_validation_tools_preparation_20261116.json",
                 "results/reports/validation_kit_import_20261116.json",
                 "results/metrics/priority_box_depth_20261116/report.json",
                 "results/metrics/priority_box_depth_20261116/rois.json",
                 "results/metrics/priority_cache_pipeline_20261116/verification.json"]
    jury = ROOT.parent / "DOSSIER_SOUTENANCE_PFE.zip"
    if digest(jury) != "c9a56c1ac76ad992399e57c51790a619b27a02410e1209ed050382f05dfb89ac":
        raise ValueError("The historical jury archive changed.")
    desktop = ROOT.parent.parent
    external_documents = {}
    for name, expected in (
        ("PROBLEMES_PFE_A_CORRIGER.md", "6d4892915f303a37a2e98d59b93ac9c8428c7e9dfdd6f6552d4f4ff82a961d5d"),
        ("audit_forensique_complet_pfe7.md", "8dbe8057db448c2b439ed3187cfefcd10101fd2b37fe546a6413490198866bfd"),
    ):
        path = desktop / name
        external_documents[name] = {"status": "PRESENT" if path.is_file() else "NOT_PRESENT",
                                    "historical_sha256": expected,
                                    "current_sha256": digest(path) if path.is_file() else None}
    report = {"status": "PASS_THIRD_BATCH_WITH_UNEXECUTED_COLAB_TRIALS", "verified_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Local integrity, synthetic tests, archived benchmark/prototype checks and isolated validation-tool preparation. No new real training or official-test detector evaluation.",
              "full_pytest": tests, "static_checks": static, "points": points,
              "status_counts": dict(Counter(p["status"] for p in points)),
              "protected_unchanged_count": len(protected), "protected_scientific_artifacts": protected,
              "colab_deliveries": deliveries, "existing_depth_conversions_AST_unchanged": sorted(old_functions),
              "isolated_validation_kit_import": imports,
              "alignment": {k: alignment[k] for k in ("status", "witnesses_compared", "witnesses_passing")},
              "cache_pipeline": cache, "box_depth_prototype": {"detector_frames": prototype["detector_frames"], "predicted_boxes": prototype["predicted_box_count"], "GT_boxes": prototype["GT_box_count"], "scope": prototype["scope"]},
              "real_training_executed": False, "new_Colab_weights_evaluated": False,
              "official_test_detector_evaluation_repeated": False, "jury_archive_unchanged": True,
              "external_original_documents": external_documents,
              "remaining_limits": ["GPU trials and their validations await user Colab execution.", "Cache GPU benchmark NOT_RUN.", "One train-frame box-depth prototype; no object-foreground depth benchmark.", "Alignment uses sampled images, not every frame.", "Second stereo sequence/RGB, augmentation/initialization ablations and presentation-machine browser QA remain unexecuted."],
              "artifact_sha256": {name: digest(ROOT / name) for name in artifacts}, "script_sha256": digest(__file__)}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "tests": tests["tests"], "points": report["status_counts"]}))


if __name__ == "__main__":
    verify()
