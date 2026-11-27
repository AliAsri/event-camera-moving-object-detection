"""SYNTHETIC_TEST_ONLY: runner guards/checkpoint mechanics, no real training."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/train_detection.py"
    spec = importlib.util.spec_from_file_location("pfe_training_run_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def request_files(tmp_path):
    config = {
        "training_enabled": True, "seed": 42, "image_size": [480, 640],
        "planned_training": {"epochs": 2, "batch_size": 2, "drop_last": True,
                             "learning_rate_trials_each": [.005, .001], "momentum": .9, "weight_decay": .0005,
                             "optimizer": "SGD", "augmentation": "none", "checkpoint_selection": "validation_AP50"},
        "event_representation": {"c_max": 12, "window_us": 10000, "tau_us": 10000},
        "models": {"ssdlite320": {"planned_trainable_backbone_layers": 3,
                                   "planned_backbone_weights": "MobileNet_V3_Large_Weights.DEFAULT",
                                   "num_classes": 2, "effective_resolution": [320, 320], "ap_score_threshold": .001}},
        "evaluation": {"ap_score_threshold": .001},
        "split": {"train_sequences": ["train_seq"], "validation_sequences": ["val_seq"]},
    }
    approval = {"checkpoint": 3, "status": "APPROVED", "approved_by": "student", "approved_at": "SYNTHETIC_TEST_ONLY",
                "dataset_ready": True, "split_verified": True, "real_gt_overlays_verified": True,
                "data_license_resolved": True, "training_enabled": True,
                "normalization_fitted_on": "train", "gpu_resources_verified": True}
    config_path, approval_path, manifest_path = [tmp_path / name for name in ("config.json", "approval.json", "manifest.json")]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    approval_path.write_text(json.dumps(approval), encoding="utf-8")
    manifest_path.write_text(json.dumps({"rows": [], "source_status": "SYNTHETIC_TEST_ONLY"}), encoding="utf-8")
    args = argparse.Namespace(model="ssdlite320", config=config_path, epochs=None, lr=.005,
                              device="cuda", manifest=manifest_path, checkpoint=approval_path,
                              output_dir=tmp_path / "outputs/run", resume=None)
    return args, config, approval


@pytest.fixture
def second_trial_files(request_files):
    args, config, approval = request_files
    trial = {"model": "ssdlite320", "learning_rate": .001, "epochs": 5, "batch_size": 2, "seed": 42}
    config["planned_training"].update(epochs=5, second_trial=trial)
    approval["training_authorization"] = {
        "second_trial": {"authorized_by": "student", "client_date": "SYNTHETIC_TEST_ONLY", "settings": trial}
    }
    approval["gpu_learning_rate"] = .001
    approval["gpu_manifest_sha256"] = sha256(args.manifest.read_bytes()).hexdigest()
    args.lr = .001
    args.output_dir = args.output_dir.with_name("ssdlite_seed42_lr0p001_trial02")
    args.config.write_text(json.dumps(config), encoding="utf-8")
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    return args, config, approval


@pytest.fixture
def fasterrcnn_files(runner, request_files):
    args, _, approval = request_files
    config = json.loads((runner.PROJECT_ROOT / "configs/phase4_detection.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((runner.PROJECT_ROOT / "docs/CHECKPOINT_3.json").read_text(encoding="utf-8"))
    assert config["training_enabled"] is checkpoint["training_enabled"] is False
    config["training_enabled"] = True
    authorization = checkpoint["training_authorization"]["fasterrcnn_trials"]
    approval["training_authorization"] = {"fasterrcnn_trials": authorization}
    approval["gpu_learning_rate"] = args.lr
    approval["gpu_model"] = args.model = runner.FASTER_RCNN
    approval["gpu_manifest_sha256"] = sha256(args.manifest.read_bytes()).hexdigest()
    args.config.write_text(json.dumps(config), encoding="utf-8")
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    return args, config, approval


@pytest.mark.parametrize("field,value", [("epochs", 6), ("epochs", 0), ("epochs", True),
                                        ("lr", .001), ("lr", float("nan")), ("model", "fasterrcnn")])
def test_first_run_scope_rejects_unapproved_model_lr_or_epoch_budget(runner, request_files, field, value):
    args, config, _ = request_files
    setattr(args, field, value)
    with pytest.raises(ValueError):
        runner.validate_run_settings(config, args)


def test_cpu_or_missing_cuda_never_falls_back_to_training(runner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        runner.require_gpu_ready("cuda")
    with pytest.raises(RuntimeError, match="CPU fallback"):
        runner.require_gpu_ready("cpu")


@pytest.mark.parametrize("defect", ["config_disabled", "checkpoint_unapproved", "gpu_preflight_missing"])
def test_guards_run_before_model_or_optimizer_construction(runner, request_files, monkeypatch, defect):
    args, config, approval = request_files
    if defect == "config_disabled":
        config["training_enabled"] = False
    elif defect == "checkpoint_unapproved":
        approval["status"] = "READY_FOR_REVIEW"
    else:
        approval["gpu_resources_verified"] = False
    args.config.write_text(json.dumps(config), encoding="utf-8")
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    builder, optimizer, gpu = Mock(), Mock(), Mock()
    monkeypatch.setattr(runner, "build_detector", builder)
    monkeypatch.setattr(runner.torch.optim, "SGD", optimizer)
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    with pytest.raises(RuntimeError):
        runner.run_training(args)
    builder.assert_not_called()
    optimizer.assert_not_called()
    gpu.assert_not_called()
    assert not args.output_dir.exists()


@pytest.mark.parametrize("defect", ["scope", "empty_validation", "no_validation_gt"])
def test_validation_preflight_rejects_wrong_scope_or_undefined_ap(runner, request_files, monkeypatch, defect):
    _, config, _ = request_files
    train = SimpleNamespace(rows=[{"sequence": "train_seq"}])

    class Validation:
        rows = [{"sequence": "val_seq", "annotation_path": "unused.txt"}]

        def __len__(self):
            return 0 if defect == "empty_validation" else 1

    if defect == "scope":
        train.rows = [{"sequence": "wrong_seq"}]
    monkeypatch.setattr(runner, "load_mod_boxes", lambda path: np.empty((0, 4)))
    with pytest.raises(ValueError):
        runner._validate_dataset_scope(train, Validation(), config)


def mock_runtime(runner, monkeypatch, ap_values=(.4, .2)):
    """Replace all dataset/model/optimization work with explicit test doubles."""
    dataset_splits = []

    class Dataset:
        def __init__(self, path, split, c_max, **kwargs):
            dataset_splits.append((split, c_max, kwargs))
            self.split = split
            self.rows = [{"sequence": "train_seq" if split == "train" else "val_seq"}]

        def __len__(self):
            return 2 if self.split == "train" else 1

    class Loader:
        def __init__(self):
            self.generator = torch.Generator().manual_seed(42)

        def __len__(self):
            return 1

        def __iter__(self):
            yield [torch.zeros(1)], [{"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64)}]

    model = Mock()
    model.to.return_value = model
    model.parameters.return_value = [SimpleNamespace(requires_grad=True)]
    model.state_dict.return_value = {"weight": torch.tensor([7.])}
    optimizer = Mock()
    optimizer.state_dict.return_value = {"state": {}, "param_groups": []}
    training_calls = []

    def train(*args):
        training_calls.append(True)
        list(args[1])  # Exercise atomic batch progress, with no model/optimizer call.
        return {"mean_loss": 1.25, "examples": 2}

    def predict(model, loader, device):
        list(loader)
        return [{"boxes": torch.tensor([[640., 1., 640., 2.]]), "scores": torch.tensor([.5])}], [{"boxes": torch.tensor([[1., 1., 2., 2.]])}]

    aps = iter(ap_values)
    monkeypatch.setattr(runner, "ModFrameDataset", Dataset)
    monkeypatch.setattr(runner, "_validate_dataset_scope", lambda *args: None)
    monkeypatch.setattr(runner, "make_training_loader", lambda *args, **kwargs: Loader())
    monkeypatch.setattr(runner, "DataLoader", lambda *args, **kwargs: Loader())
    monkeypatch.setattr(runner, "require_gpu_ready", lambda name: ("cuda", {"gpu_name": "SYNTHETIC_TEST_ONLY"}))
    builder = Mock(return_value=model)
    monkeypatch.setattr(runner, "build_detector", builder)
    monkeypatch.setattr(runner, "detector_info", lambda model: {"name": "FAKE_NO_TRAINING"})
    monkeypatch.setattr(runner.torch.optim, "SGD", Mock(return_value=optimizer))
    monkeypatch.setattr(runner, "train_one_epoch", train)
    monkeypatch.setattr(runner, "predict_batches", predict)
    monkeypatch.setattr(runner, "evaluate_detection", lambda *args, **kwargs: {"AP50": next(aps)})
    monkeypatch.setattr(runner, "_versions", lambda: {"test_runtime": "SYNTHETIC_TEST_ONLY"})
    monkeypatch.setattr(runner.shutil, "which", lambda command: None)
    for name in ("manual_seed_all", "synchronize", "reset_peak_memory_stats", "set_rng_state_all"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.tensor([1], dtype=torch.uint8)])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 456)
    return dataset_splits, model, optimizer, training_calls, builder


def test_mock_run_selects_validation_best_and_saves_safe_complete_state(runner, request_files, monkeypatch):
    args, _, _ = request_files
    splits, model, optimizer, training_calls, _ = mock_runtime(runner, monkeypatch)
    result = runner.run_training(args)
    assert result["status"] == "COMPLETE" and result["completed_epochs"] == 2
    assert len(training_calls) == 2
    assert [split[0] for split in splits] == ["train", "validation"]
    assert all(split[1] == 12 and split[2]["require_rgb"] is False for split in splits)
    optimizer.step.assert_not_called()
    model.assert_not_called()
    best = torch.load(args.output_dir / "best.pt", weights_only=True, map_location="cpu")
    last = torch.load(args.output_dir / "last.pt", weights_only=True, map_location="cpu")
    assert best["completed_epoch"] == 1 and last["completed_epoch"] == 2
    assert last["best_ap50"] == .4 and last["optimizer_state"] == {"state": {}, "param_groups": []}
    assert isinstance(last["rng_state"]["numpy"]["keys"], torch.Tensor)
    with (args.output_dir / "epochs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert [row["removed_zero_area_predictions"] for row in rows] == ["1", "1"]
    assert not list(args.output_dir.glob("*.tmp"))
    metadata = json.loads((args.output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["test_data_loaded"] is False and metadata["test_evaluation"] == "NOT_RUN"
    assert metadata["preflight_manifest_binding"] == "NOT_RECORDED_LEGACY_APPROVAL"
    assert metadata["settings"]["lr"] == .005
    assert metadata["sessions"][0]["hardware"]["gpu_name"] == "SYNTHETIC_TEST_ONLY"


def test_second_trial_uses_only_its_approved_lr_and_fresh_imagenet_init(runner, second_trial_files, monkeypatch):
    args, config, _ = second_trial_files
    first = runner.validate_run_settings(config, argparse.Namespace(model=args.model, lr=.005, epochs=5))
    args.epochs = 4
    with pytest.raises(ValueError, match="explicit five-epoch"):
        runner.validate_run_settings(config, args)
    args.epochs = 5
    assert runner.validate_run_settings(config, args) == {**first, "lr": .001}

    splits, model, optimizer, calls, builder = mock_runtime(runner, monkeypatch, ap_values=(.1, .3, .3, .2, .1))
    result = runner.run_training(args)
    assert result["status"] == "COMPLETE" and result["completed_epochs"] == len(calls) == 5
    assert result["best_AP50"] == .3
    assert [split[0] for split in splits] == ["train", "validation"]
    builder.assert_called_once_with("ssdlite320", pretrained_backbone=True, trainable_backbone_layers=3,
                                    score_thresh=.001)
    assert runner.torch.optim.SGD.call_args.kwargs["lr"] == .001
    model.load_state_dict.assert_not_called()
    optimizer.load_state_dict.assert_not_called()


@pytest.mark.parametrize(
    "field,value,message",
    [("training_authorization", {}, "Explicit student authorization"),
     ("gpu_learning_rate", None, "requires its own GPU"),
     ("gpu_learning_rate", .005, "different learning-rate trial"),
     ("gpu_manifest_sha256", None, "requires its own GPU")],
)
def test_second_trial_requires_its_own_approval_and_preflight(
    runner, second_trial_files, monkeypatch, field, value, message
):
    args, _, approval = second_trial_files
    approval[field] = value
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    gpu = Mock()
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    with pytest.raises(RuntimeError, match=message):
        runner.run_training(args)
    gpu.assert_not_called()
    assert not args.output_dir.exists()


@pytest.mark.parametrize("learning_rate", [.005, .001])
def test_fasterrcnn_approved_trials_use_common_validation_and_model(runner, fasterrcnn_files, monkeypatch, learning_rate):
    args, config, approval = fasterrcnn_files
    args.lr = approval["gpu_learning_rate"] = learning_rate
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    ssd = runner.validate_run_settings(config, argparse.Namespace(model="ssdlite320", lr=learning_rate, epochs=5))
    assert runner.validate_run_settings(config, args) == {**ssd, "model": runner.FASTER_RCNN}

    splits, model, optimizer, calls, builder = mock_runtime(runner, monkeypatch, ap_values=(.1, .2, .3, .3, .1))
    result = runner.run_training(args)
    assert result["status"] == "COMPLETE" and result["completed_epochs"] == len(calls) == 5
    assert result["model"] == runner.FASTER_RCNN and result["best_AP50"] == .3
    assert [split[0] for split in splits] == ["train", "validation"]
    builder.assert_called_once_with(runner.FASTER_RCNN, pretrained_backbone=True, trainable_backbone_layers=3,
                                    score_thresh=.001)
    assert runner.torch.optim.SGD.call_args.kwargs == {"lr": learning_rate, "momentum": .9, "weight_decay": .0005}
    model.load_state_dict.assert_not_called()
    optimizer.step.assert_not_called()
    metadata = json.loads((args.output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["test_data_loaded"] is False and metadata["test_evaluation"] == "NOT_RUN"
    assert metadata["preflight_manifest_binding"] == "VERIFIED_INLINE"
    best = torch.load(args.output_dir / "best.pt", weights_only=True, map_location="cpu")
    assert best["completed_epoch"] == 3


@pytest.mark.parametrize(
    "field,value,message",
    [("training_authorization", {}, "Explicit student authorization"),
     ("gpu_model", None, "requires its own model"),
     ("gpu_model", "ssdlite320", "different detector model"),
     ("gpu_learning_rate", None, "requires its own model"),
     ("gpu_learning_rate", .001, "different learning-rate trial"),
     ("gpu_manifest_sha256", None, "requires its own model"),
     ("gpu_manifest_sha256", "wrong-manifest", "Manifest SHA256 differs")],
)
def test_fasterrcnn_rejects_incomplete_or_wrong_preflight(
    runner, fasterrcnn_files, monkeypatch, field, value, message
):
    args, _, approval = fasterrcnn_files
    approval[field] = value
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    gpu = Mock()
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    with pytest.raises((RuntimeError, ValueError), match=message):
        runner.run_training(args)
    gpu.assert_not_called()
    assert not args.output_dir.exists()


def test_fasterrcnn_rejects_protocol_changes_before_cuda(runner, fasterrcnn_files, monkeypatch):
    args, config, _ = fasterrcnn_files
    gpu = Mock()
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    args.epochs = 4
    with pytest.raises(ValueError, match="exactly five epochs"):
        runner.run_training(args)
    args.epochs = 5
    config["models"][runner.FASTER_RCNN]["min_size"] = 800
    args.config.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="native image geometry"):
        runner.run_training(args)
    gpu.assert_not_called()


def test_ssdlite_rejects_fasterrcnn_preflight(runner, request_files, monkeypatch):
    args, _, approval = request_files
    approval["gpu_model"] = runner.FASTER_RCNN
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    gpu = Mock()
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    with pytest.raises(RuntimeError, match="different detector model"):
        runner.run_training(args)
    gpu.assert_not_called()


def test_native_ssd_clipped_box_does_not_abort_validation_ap(runner):
    from torchvision.models.detection.ssd import SSD

    model = SimpleNamespace(box_coder=SimpleNamespace(decode_single=lambda boxes, anchors: boxes),
                            score_thresh=.001, topk_candidates=300, nms_thresh=.55,
                            detections_per_img=300)
    heads = {"bbox_regression": torch.tensor([[[700., 10., 710., 20.], [1., 1., 10., 10.]]]),
             "cls_logits": torch.tensor([[[0., 9.], [0., 8.]]])}
    predictions = SSD.postprocess_detections(model, heads, [torch.zeros((2, 4))], [(480, 640)])
    targets = [{"boxes": torch.tensor([[1., 1., 10., 10.]])}]
    with pytest.raises(ValueError, match="nondegenerate"):
        runner.evaluate_detection(predictions, targets)

    cleaned, removed = runner._drop_zero_area_predictions(predictions)
    assert removed == 1
    assert cleaned[0]["boxes"].tolist() == [[1., 1., 10., 10.]]
    assert cleaned[0]["labels"].tolist() == [1]
    torch.testing.assert_close(cleaned[0]["scores"], predictions[0]["scores"][1:])
    assert runner.evaluate_detection(cleaned, targets)["AP50"] == pytest.approx(1)


def test_completed_resume_does_not_repeat_epochs_and_retains_best(runner, request_files, monkeypatch):
    args, _, _ = request_files
    _, _, _, calls, _ = mock_runtime(runner, monkeypatch)
    runner.run_training(args)
    args.resume = args.output_dir / "last.pt"
    result = runner.run_training(args)
    assert len(calls) == 2 and result["completed_epochs"] == 2
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 1
    metadata = json.loads((args.output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert len(metadata["sessions"]) == 2


def test_resuming_older_best_cannot_overwrite_latest_run(runner, request_files, monkeypatch):
    args, _, _ = request_files
    _, _, _, calls, _ = mock_runtime(runner, monkeypatch, ap_values=(.4, .2))
    runner.run_training(args)
    last = args.output_dir / "last.pt"
    best = args.output_dir / "best.pt"
    history = args.output_dir / "epochs.csv"
    saved = {path: path.read_bytes() for path in (last, best, history)}
    assert torch.load(best, weights_only=True)["completed_epoch"] == 1
    assert torch.load(last, weights_only=True)["completed_epoch"] == 2

    args.resume = best
    with pytest.raises(ValueError, match="requires last.pt"):
        runner.run_training(args)

    assert len(calls) == 2
    assert all(path.read_bytes() == before for path, before in saved.items())


@pytest.mark.parametrize("inline", [True, False], ids=["inline", "legacy-report"])
@pytest.mark.parametrize("changed", [True, False], ids=["changed-manifest", "matching-manifest"])
def test_runtime_manifest_matches_gpu_preflight(runner, request_files, monkeypatch, inline, changed):
    args, _, approval = request_files
    manifest_digest = sha256(args.manifest.read_bytes()).hexdigest()
    if inline:
        approval["gpu_manifest_sha256"] = manifest_digest
    else:
        evidence = args.checkpoint.with_name("gpu_evidence.json")
        evidence.write_text(json.dumps({"manifest_sha256": manifest_digest}), encoding="utf-8")
        approval["gpu_evidence_ref"] = str(evidence)
    args.checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    if changed:
        args.manifest.write_text('{"rows": [], "changed_after_preflight": true}', encoding="utf-8")
        gpu_probe = Mock()
        monkeypatch.setattr(runner, "require_gpu_ready", gpu_probe)
        with pytest.raises(ValueError, match="Manifest SHA256 differs"):
            runner.run_training(args)
        gpu_probe.assert_not_called()
        assert not args.output_dir.exists()
    else:
        mock_runtime(runner, monkeypatch)
        runner.run_training(args)
        metadata = json.loads((args.output_dir / "run_metadata.json").read_text(encoding="utf-8"))
        assert metadata["manifest_sha256"] == manifest_digest
        assert metadata["preflight_manifest_binding"] == ("VERIFIED_INLINE" if inline else "VERIFIED_LEGACY_EVIDENCE")


def test_interrupted_run_resumes_only_the_next_epoch(runner, request_files, monkeypatch):
    args, _, _ = request_files
    _, _, _, calls, _ = mock_runtime(runner, monkeypatch, ap_values=(.4, .6))
    original_train = runner.train_one_epoch

    def interrupted(*arguments):
        if calls:
            raise KeyboardInterrupt("synthetic interruption before second epoch")
        return original_train(*arguments)

    monkeypatch.setattr(runner, "train_one_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run_training(args)
    assert torch.load(args.output_dir / "last.pt", weights_only=True)["completed_epoch"] == 1
    args.resume = args.output_dir / "last.pt"
    monkeypatch.setattr(runner, "train_one_epoch", original_train)
    result = runner.run_training(args)
    assert result["completed_epochs"] == 2 and len(calls) == 2
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 2


def test_resume_restores_best_and_history_after_last_commit(runner, request_files, monkeypatch):
    args, _, _ = request_files
    _, _, _, calls, _ = mock_runtime(runner, monkeypatch, ap_values=(.4, .6))
    save_checkpoint = runner._atomic_checkpoint

    def interrupt_best(path, state):
        if path.name == "best.pt" and state["completed_epoch"] == 2:
            raise KeyboardInterrupt("synthetic interruption after last.pt commit")
        save_checkpoint(path, state)

    monkeypatch.setattr(runner, "_atomic_checkpoint", interrupt_best)
    with pytest.raises(KeyboardInterrupt):
        runner.run_training(args)
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 1
    args.resume = args.output_dir / "last.pt"
    monkeypatch.setattr(runner, "_atomic_checkpoint", save_checkpoint)
    result = runner.run_training(args)
    assert result["completed_epochs"] == 2 and len(calls) == 2
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 2
    with (args.output_dir / "epochs.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_resume_rejects_changed_representation_before_model_creation(runner, request_files, monkeypatch):
    args, config, _ = request_files
    _, _, _, _, builder = mock_runtime(runner, monkeypatch)
    runner.run_training(args)
    args.resume = args.output_dir / "last.pt"
    config["event_representation"]["window_us"] = 20000
    args.config.write_text(json.dumps(config), encoding="utf-8")
    builder.reset_mock()
    with pytest.raises(ValueError, match="approved.*representation"):
        runner.run_training(args)
    builder.assert_not_called()


def test_failed_validation_records_failure_without_a_false_completed_checkpoint(runner, request_files, monkeypatch):
    args, _, _ = request_files
    mock_runtime(runner, monkeypatch, ap_values=(None,))
    with pytest.raises(RuntimeError, match="Validation AP50"):
        runner.run_training(args)
    progress = json.loads((args.output_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "FAILED" and progress["completed_epochs"] == 0
    assert not (args.output_dir / "last.pt").exists()


def test_rng_roundtrip_is_weights_only_compatible_without_numpy_pickle(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda values: None)
    loader = SimpleNamespace(generator=torch.Generator().manual_seed(42))
    np.random.seed(42)
    state = runner.capture_rng(loader)
    expected = np.random.random(4)
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    restored = torch.load(path, weights_only=True)
    runner.restore_rng(restored, loader)
    np.testing.assert_array_equal(np.random.random(4), expected)


def test_output_weights_cannot_overwrite_source_or_an_existing_run(runner, tmp_path):
    with pytest.raises(ValueError, match="outputs"):
        runner._prepare_output(tmp_path / "src", None)
    folder = runner._prepare_output(tmp_path / "outputs/run", None)
    (folder / "last.pt").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        runner._prepare_output(folder, None)
    with pytest.raises(ValueError, match="same output"):
        runner._prepare_output(tmp_path / "outputs/other", folder / "last.pt")


@pytest.mark.parametrize("section,key,value", [
    ("planned_training", "optimizer", "Adam"), ("planned_training", "momentum", .8),
    ("planned_training", "weight_decay", .01), ("planned_training", "augmentation", "random_crop"),
    ("planned_training", "checkpoint_selection", "training_loss"),
    ("event_representation", "window_us", 20000), ("event_representation", "tau_us", 20000),
    ("evaluation", "ap_score_threshold", .1),
])
def test_ssdlite_rejects_changes_to_the_approved_protocol_before_cuda(
    runner, request_files, monkeypatch, section, key, value
):
    args, config, _ = request_files
    config[section][key] = value
    args.config.write_text(json.dumps(config), encoding="utf-8")
    gpu = Mock()
    monkeypatch.setattr(runner, "require_gpu_ready", gpu)
    with pytest.raises(ValueError, match="approved"):
        runner.run_training(args)
    gpu.assert_not_called()
    assert not args.output_dir.exists()


@pytest.mark.parametrize("defect", ["foreign_signature", "wrong_epoch", "wrong_score", "unreadable"])
def test_resume_rejects_an_unrelated_or_broken_best_checkpoint_without_rewriting_outputs(
    runner, request_files, monkeypatch, defect
):
    args, _, _ = request_files
    _, _, _, calls, builder = mock_runtime(runner, monkeypatch)
    runner.run_training(args)
    best = args.output_dir / "best.pt"
    state = torch.load(best, weights_only=True)
    if defect == "unreadable":
        best.write_bytes(b"not a checkpoint")
    else:
        if defect == "foreign_signature":
            state["run_signature"] = "another-run"
        elif defect == "wrong_epoch":
            state["completed_epoch"] = 2
        else:
            state["best_ap50"] = .9
        torch.save(state, best)
    preserved = {path: path.read_bytes() for path in args.output_dir.iterdir() if path.is_file()}
    args.resume = args.output_dir / "last.pt"
    builder.reset_mock()
    with pytest.raises(ValueError, match="best checkpoint"):
        runner.run_training(args)
    builder.assert_not_called()
    assert len(calls) == 2
    assert all(path.read_bytes() == before for path, before in preserved.items())


@pytest.mark.parametrize("defect", ["nonconsecutive_epoch", "wrong_best_score", "wrong_selection_flag"])
def test_resume_rejects_inconsistent_committed_history(runner, request_files, monkeypatch, defect):
    args, _, _ = request_files
    mock_runtime(runner, monkeypatch)
    runner.run_training(args)
    last = args.output_dir / "last.pt"
    state = torch.load(last, weights_only=True)
    if defect == "nonconsecutive_epoch":
        state["history"][0]["epoch"] = 3
    elif defect == "wrong_best_score":
        state["best_ap50"] = .9
    else:
        state["history"][1]["selected_as_best"] = True
    torch.save(state, last)
    with pytest.raises(ValueError, match="Resume"):
        runner.load_resume(last, state["run_signature"])


@pytest.mark.parametrize("checkpoint", [False, True], ids=["json-bytes", "torch-checkpoint"])
def test_failed_atomic_publish_keeps_existing_target_and_removes_temporary(runner, tmp_path, monkeypatch, checkpoint):
    path = tmp_path / ("last.pt" if checkpoint else "progress.json")
    path.write_bytes(b"previous committed contents")

    def fail_replace(*args):
        raise OSError("synthetic publish failure")

    monkeypatch.setattr(runner.os, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic publish"):
        if checkpoint:
            runner._atomic_checkpoint(path, {"weight": torch.tensor([1.])})
        else:
            runner._atomic_bytes(path, b"new contents")
    assert path.read_bytes() == b"previous committed contents"
    assert list(tmp_path.iterdir()) == [path]
