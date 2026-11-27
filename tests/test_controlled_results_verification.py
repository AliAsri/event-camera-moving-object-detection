"""SYNTHETIC_TEST_ONLY: reject changed trial provenance and validation populations."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("controlled_results_verifier", ROOT / "scripts/verify_controlled_results.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def sign(metadata):
    metadata["run_signature"] = sha256(json.dumps({k: metadata[k] for k in MODULE.PAYLOAD_KEYS}, sort_keys=True).encode()).hexdigest()


@pytest.fixture
def case():
    registry = (ROOT / "configs/controlled_detection_trials.json").read_bytes()
    config = b'{"scope":"SYNTHETIC_TEST_ONLY"}'
    sources = {name: str(i) * 64 for i, name in enumerate(MODULE.TRAIN_CODE)}
    model = {"name": "fasterrcnn_mobilenet_v3_large_fpn", "num_classes": 2,
             "controlled_variant": {"anchor_sizes": [[8, 16, 32, 64, 128]] * 3,
                                    "aspect_ratios": [[.5, 1., 2.]] * 3, "anchors_per_location": [15] * 3,
                                    "fixed_size": None},
             "transform": {"min_size": [480], "max_size": 640, "fixed_size": None},
             "postprocess": {"score_thresh": .001, "nms_thresh": .5, "detections_per_img": 100}}
    metadata = {"source_status": "REAL_CONTROLLED_DSEC_MOD_TRAINING", "test_evaluation": "NOT_RUN",
                "trial_id": MODULE.TRIAL, "settings": json.loads(registry)["trials"][MODULE.TRIAL],
                "registry_sha256": sha256(registry).hexdigest(), "config_sha256": sha256(config).hexdigest(),
                "manifest_sha256": "a" * 64, "upstream_manifest_sha256": MODULE.UPSTREAM_MANIFEST_SHA256,
                "embedded_asset_sha256": deepcopy(MODULE.EMBEDDED_SHA256), "backbone": deepcopy(MODULE.BACKBONE),
                "checkpoint3_sha256": "b" * 64, "versions": {"torch": "SYNTHETIC_TEST_ONLY"},
                "code_sha256": sources.copy(), "model": model}
    sign(metadata)
    return metadata, config, registry, sources


def test_valid_pinned_trial_metadata_requires_no_checkpoint_or_forward(case):
    MODULE.check_metadata(*case)


@pytest.mark.parametrize("change", ["signature", "config", "registry", "settings", "source_inventory", "source_bytes", "ancestry"])
def test_modified_provenance_is_rejected_even_after_resigning_where_applicable(case, change):
    metadata, config, registry, sources = case
    if change == "signature": metadata["run_signature"] = "0" * 64
    elif change == "config": config += b" "
    elif change == "registry":
        registry += b" "; metadata["registry_sha256"] = sha256(registry).hexdigest(); sign(metadata)
    elif change == "settings":
        metadata["settings"]["variant"]["anchor_sizes"][0][0] = 16; sign(metadata)
    elif change == "source_inventory":
        metadata["code_sha256"].pop(next(iter(sources))); sign(metadata)
    elif change == "source_bytes": sources[next(iter(sources))] = "f" * 64
    else:
        metadata["upstream_manifest_sha256"] = "c" * 64; sign(metadata)
    with pytest.raises(ValueError):
        MODULE.check_metadata(metadata, config, registry, sources)


@pytest.mark.parametrize("change", ["anchors", "ratios", "fixed_resolution", "score", "nms"])
def test_equal_weight_shapes_do_not_authorize_another_geometry_or_threshold(case, change):
    metadata, config, registry, sources = case
    model = metadata["model"]
    if change == "anchors": model["controlled_variant"]["anchor_sizes"][0][0] = 32
    elif change == "ratios": model["controlled_variant"]["aspect_ratios"][0][0] = .25
    elif change == "fixed_resolution": model["transform"]["fixed_size"] = [320, 320]
    elif change == "score": model["postprocess"]["score_thresh"] = .1
    else: model["postprocess"]["nms_thresh"] = .7
    with pytest.raises(ValueError, match="geometry"):
        MODULE.check_metadata(metadata, config, registry, sources)


def population():
    return [{"split": "validation", "sequence": "zurich_city_00_a", "annotation_index": i + 1,
             "t_end_us": 10000 + i} for i in range(937)]


@pytest.mark.parametrize("change", ["duplicate", "order", "timestamp", "split", "identity_hash"])
def test_validation_population_cannot_silently_change(change):
    canonical = population(); samples = deepcopy(canonical)
    identity = sha256(json.dumps([(r["sequence"], r["annotation_index"], r["t_end_us"]) for r in samples]).encode()).hexdigest()
    MODULE.check_population(samples, canonical, identity)
    if change == "duplicate": samples[-1] = deepcopy(samples[0])
    elif change == "order": samples[0], samples[1] = samples[1], samples[0]
    elif change == "timestamp": samples[0]["t_end_us"] += 1
    elif change == "split": samples[0]["split"] = "test"
    else: identity = "0" * 64
    with pytest.raises(ValueError): MODULE.check_population(samples, canonical, identity)


def test_existing_comparison_is_preserved_before_reading_inputs(tmp_path):
    output = tmp_path / "comparison"; output.mkdir()
    original = output / "comparison.csv"; original.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        MODULE.run_verification(tmp_path, tmp_path / "absent", tmp_path / "absent", output)
    assert original.read_bytes() == b"preserve"
