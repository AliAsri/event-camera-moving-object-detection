"""SYNTHETIC_TEST_ONLY: frozen test protocol and reporting, without real test inference."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def evaluator(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("pfe_final_evaluator_tests", scripts / "evaluate_mod_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact_hash(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def frozen_inputs(tmp_path, evaluator, monkeypatch):
    counts = {"zurich_city_09_b": 365, "zurich_city_13_a": 377, "zurich_city_13_b": 313,
              "zurich_city_14_b": 575, "zurich_city_14_c": 1189}
    data_root = tmp_path / "data"
    data_root.mkdir()
    rows = []
    for sequence, count in counts.items():
        for index in range(1, count + 1):
            rows.append({"sequence": sequence, "split": "test", "annotation_index": index,
                         "original_image_index": index, "t_end_us": 10_000_000 + index * 50_000,
                         "annotation_path": str(data_root / sequence / "gt_bb" / f"{index:06d}.txt"),
                         "event_path": str(data_root / sequence / "events/left/events.h5"),
                         "rectify_map_path": str(data_root / sequence / "events/left/rectify_map.h5")})
    identity = [[row[key] for key in ("sequence", "annotation_index", "t_end_us", "original_image_index")]
                for row in rows]
    bindings = [item + [Path(row[key]).relative_to(data_root).as_posix()
                        for key in ("annotation_path", "event_path", "rectify_map_path")]
                for item, row in zip(identity, rows)]
    manifest = {"upstream_manifest_sha256": "synthetic_verified_source", "rows": rows}
    inventory = {"source_manifest_sha256": "synthetic_verified_source", "files": []}
    config = {"status": "FROZEN_ON_VALIDATION", "data_root": "unused_source_platform_path",
              "source_manifest_sha256": "synthetic_verified_source", "test_sequences": list(counts),
              "expected_test_counts": counts, "test_sample_identity_sha256": compact_hash(identity),
              "test_sample_binding_sha256": compact_hash(bindings),
              "test_file_manifest_sha256": sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
              "image_size": [480, 640], "event_representation": {"c_max": 12, "window_us": 10000, "tau_us": 10000},
              "baseline": {"score_threshold": .9},
              "detectors": [{"model": "ssdlite320", "score_threshold": .2},
                            {"model": "fasterrcnn_mobilenet_v3_large_fpn", "score_threshold": .35}],
              "evaluation": {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253, 918]}}
    paths = [tmp_path / name for name in ("config.json", "manifest.json", "inventory.json")]
    for path, value in zip(paths, (config, manifest, inventory)):
        path.write_text(json.dumps(value), encoding="utf-8")

    def fake_manifest_split(path, split, *, require_rgb):
        assert split == "test" and require_rgb is False
        return json.loads(Path(path).read_text())["rows"], {"source_status": "SYNTHETIC_TEST_ONLY"}

    monkeypatch.setattr(evaluator, "_manifest_split", fake_manifest_split)
    return paths, data_root, config, manifest


def test_frozen_inputs_accept_rebased_paths_with_same_identity_and_bindings(evaluator, frozen_inputs):
    paths, data_root, config, _ = frozen_inputs
    result, rows, _, provenance = evaluator.load_frozen_inputs(*paths, data_root=data_root)
    assert result == config and len(rows) == 2819
    assert provenance["test_sample_binding_sha256"] == config["test_sample_binding_sha256"]


def test_frozen_inputs_reject_swapped_annotation_paths(evaluator, frozen_inputs):
    paths, data_root, _, manifest = frozen_inputs
    first, second = manifest["rows"][:2]
    first["annotation_path"], second["annotation_path"] = second["annotation_path"], first["annotation_path"]
    paths[1].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="file bindings"):
        evaluator.load_frozen_inputs(*paths, data_root=data_root)


def test_frozen_inputs_reject_timestamps_changed_with_valid_source_stamp(evaluator, frozen_inputs):
    paths, data_root, _, manifest = frozen_inputs
    manifest["rows"][0]["t_end_us"] += 1
    paths[1].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="identities or timestamps"):
        evaluator.load_frozen_inputs(*paths, data_root=data_root)


def test_zero_iou_is_rejected_before_input_or_model_loading(evaluator, frozen_inputs, monkeypatch):
    paths, data_root, config, _ = frozen_inputs
    config["evaluation"]["iou_threshold"] = 0
    paths[0].write_text(json.dumps(config), encoding="utf-8")
    loader = Mock(side_effect=AssertionError("input loading must not be reached"))
    monkeypatch.setattr(evaluator, "_manifest_split", loader)
    with pytest.raises(ValueError, match="greater than zero"):
        evaluator.load_frozen_inputs(*paths, data_root=data_root)
    loader.assert_not_called()


def test_method_metrics_pool_negative_images_and_keep_ap_threshold_separate(evaluator):
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    predictions = [{"boxes": box.copy(), "scores": np.array([.9])},
                   {"boxes": box.copy(), "scores": np.array([.95])}]
    targets = [{"boxes": box.copy()}, {"boxes": np.empty((0, 4), dtype=np.float32)}]
    rows = [{"sequence": "sequence_a"}, {"sequence": "sequence_b"}]
    config = {"image_size": [480, 640], "evaluation": {"iou_threshold": .5,
              "ap_score_threshold": .001, "area_thresholds": [253, 918]}}
    low = evaluator.method_metrics(predictions, targets, rows, config, "method", .5)
    high = evaluator.method_metrics(predictions, targets, rows, config, "method", .96)
    assert low[0]["sequence"] == "ALL" and low[0]["negative_image_count"] == 1
    assert (low[0]["TP"], low[0]["FP"], low[0]["FN"]) == (1, 1, 0)
    assert low[0]["AP50"] == high[0]["AP50"] == pytest.approx(.5)
    assert low[0]["precision"] == .5 and low[0]["recall"] == 1
    assert high[0]["TP"] == 0 and high[0]["FN"] == 1
    assert low[1]["AP50"] == pytest.approx(1) and low[2]["AP50"] is None
    assert low[2]["FP"] == 1 and low[0]["small_gt_count"] == 1
    assert low[0]["small_AP50"] == pytest.approx(.5) and low[0]["small_recall"] == 1


def test_interrupt_is_recorded_and_does_not_publish_complete_metrics(evaluator, tmp_path, monkeypatch):
    rows = [{"annotation_path": "synthetic.txt"}]
    config = {"data_root": str(tmp_path), "image_size": [480, 640]}
    monkeypatch.setattr(evaluator, "load_frozen_inputs", lambda *args, **kwargs: (config, rows, {}, {}))
    monkeypatch.setattr(evaluator, "verify_manifest_inputs", lambda *args: {})
    monkeypatch.setattr(evaluator, "load_mod_boxes", lambda *args: np.empty((0, 4), dtype=np.float32))
    monkeypatch.setattr(evaluator, "predict_baseline", Mock(side_effect=KeyboardInterrupt("synthetic interruption")))
    output = tmp_path / "output"
    args = argparse.Namespace(root=tmp_path, config=None, manifest=None, data_inventory=None,
                              data_root=None, device="cpu", output_dir=output, checkpoint_dir=tmp_path)
    with pytest.raises(KeyboardInterrupt):
        evaluator.run_evaluation(args)
    progress = json.loads((output / "progress.json").read_text())
    assert progress["status"] == "INTERRUPTED" and progress["error_type"] == "KeyboardInterrupt"
    assert not (output / "final_evaluation.json").exists() and not (output / "metrics.csv").exists()


def test_mock_end_to_end_evaluation_uses_frozen_thresholds_and_records_hardware(evaluator, tmp_path, monkeypatch):
    rows = [{"sequence": "sequence_a", "annotation_index": 1, "t_end_us": 10000,
             "annotation_path": "positive.txt"},
            {"sequence": "sequence_b", "annotation_index": 1, "t_end_us": 20000,
             "annotation_path": "empty.txt"}]
    representation = {"c_max": 12, "window_us": 10000, "tau_us": 10000}
    config = {"data_root": str(tmp_path), "image_size": [480, 640], "event_representation": representation,
              "baseline": {"score_threshold": .9},
              "evaluation": {"iou_threshold": .5, "ap_score_threshold": .001, "area_thresholds": [253, 918]},
              "detectors": [{"model": "ssdlite320", "score_threshold": .31, "archive_file": "ssd.zip"},
                            {"model": "fasterrcnn_mobilenet_v3_large_fpn", "score_threshold": .77,
                             "archive_file": "frcnn.zip"}]}
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    prediction = [{"boxes": box.copy(), "scores": np.array([.9]), "labels": np.array([1])},
                  {"boxes": box.copy(), "scores": np.array([.95]), "labels": np.array([1])}]
    monkeypatch.setattr(evaluator, "load_frozen_inputs", lambda *args, **kwargs: (config, rows, {}, {}))
    monkeypatch.setattr(evaluator, "verify_manifest_inputs", lambda *args: {"files": 0})
    monkeypatch.setattr(evaluator, "load_mod_boxes", lambda path: box if path == "positive.txt" else np.empty((0, 4)))
    monkeypatch.setattr(evaluator, "predict_baseline", lambda *args: prediction)
    monkeypatch.setattr(evaluator, "ModFrameDataset", lambda *args, **kwargs: SimpleNamespace(rows=rows))
    loaded = []

    def load_model(root, archive, descriptor, **kwargs):
        loaded.append(descriptor["model"])
        return object(), {"event_representation": representation, "settings": {"ap_score_threshold": .001}}

    monkeypatch.setattr(evaluator, "load_selected_model", load_model)
    monkeypatch.setattr(evaluator, "predict_detector", lambda *args: (prediction, 0))
    output = tmp_path / "output"
    args = argparse.Namespace(root=tmp_path, config=None, manifest=None, data_inventory=None,
                              data_root=None, device="cpu", output_dir=output, checkpoint_dir=tmp_path)
    report = evaluator.run_evaluation(args)
    assert report["status"] == "COMPLETE" and report["sample_count"] == 2
    assert report["negative_image_count"] == 1 and report["hardware"]["device"] == "cpu"
    assert report["hardware"]["logical_cpus"] >= 1 and report["git_hash"] == "not_available"
    assert len(report["metrics"]) == 9 and loaded == [item["model"] for item in config["detectors"]]
    aggregate = {row["method"]: row for row in report["metrics"] if row["sequence"] == "ALL"}
    assert aggregate["ssdlite320"]["score_threshold"] == .31
    assert aggregate["fasterrcnn_mobilenet_v3_large_fpn"]["score_threshold"] == .77
    assert all(row["AP50"] == pytest.approx(.5) for row in aggregate.values())
    assert (output / "metrics.csv").is_file() and (output / "final_evaluation.json").is_file()
    assert json.loads((output / "progress.json").read_text())["status"] == "COMPLETE"
