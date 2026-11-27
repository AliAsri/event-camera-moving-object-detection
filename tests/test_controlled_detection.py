"""SYNTHETIC_TEST_ONLY: controlled plans, native geometry and mocked training."""

import argparse
import csv
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from pfe_events.detection_models import build_detector, detector_info

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("controlled_runner_tests", ROOT / "scripts/train_controlled_detection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(tmp_path, runner, monkeypatch):
    config = json.loads((ROOT / "configs/phase4_detection.json").read_text(encoding="utf-8"))
    config.update(training_enabled=True, backbone_cache=str(tmp_path / "cache"))
    config_path, manifest, checkpoint = [tmp_path / name for name in ("config.json", "manifest.json", "checkpoint.json")]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manifest.write_text(json.dumps({"rows": [{"split": "train"}] * 9558 + [{"split": "validation"}] * 937}), encoding="utf-8")
    synthetic_manifest = json.loads(manifest.read_text())
    monkeypatch.setattr(runner, "approved_runtime_manifest", lambda config: deepcopy(synthetic_manifest))
    monkeypatch.setattr(runner, "approved_asset", lambda name: {"source_status": "SYNTHETIC_TEST_ONLY"})
    monkeypatch.setattr(runner, "backbone_provenance", lambda config: {"sha256": "SYNTHETIC_TEST_ONLY"})
    registry = ROOT / "configs/controlled_detection_trials.json"
    _, registry_sha = runner.load_trial(registry, "faster_small_anchors")
    approval = {"checkpoint": 3, "status": "APPROVED", "approved_by": "student", "approved_at": "SYNTHETIC_TEST_ONLY",
                "dataset_ready": True, "split_verified": True, "real_gt_overlays_verified": True,
                "data_license_resolved": True, "training_enabled": True, "normalization_fitted_on": "train",
                "gpu_resources_verified": False, "training_authorization": {"controlled_detection": {
                    "trial": "faster_small_anchors", "registry_sha256": registry_sha,
                    "manifest_sha256": runner.digest(manifest),
                    "prepared_by": "student", "prepared_at": "2026-11-15"}}}
    checkpoint.write_text(json.dumps(approval), encoding="utf-8")
    args = argparse.Namespace(trial="faster_small_anchors", config=config_path, manifest=manifest,
                              checkpoint=checkpoint, registry=registry, output_dir=tmp_path / "outputs/newrun",
                              preflight_file=tmp_path / "preflight.json", preflight_only=False,
                              train=True, resume=None, device="cuda")
    return args, config, approval


def proof_for(runner, args):
    proof = {"status": "READY_FORWARD_ONLY", "payload": runner.payload(args, runner.validate_inputs(args)),
             "optimizer_updates": 0, "backward_calls": 0, "finite_cuda_losses": True,
             "hardware": {"gpu_name": "SYNTHETIC_TEST_ONLY"}}
    args.preflight_file.write_text(json.dumps(proof), encoding="utf-8")
    return proof


def test_registry_changes_exactly_one_factor_and_keeps_fresh_controls(runner):
    expected = runner.expected_trials()
    assert len(expected) == 9
    for name, trial in expected.items():
        actual, _ = runner.load_trial(ROOT / "configs/controlled_detection_trials.json", name)
        assert actual == trial
        ref = expected[trial["reference_trial"]]
        ignore = {"changed_factor", "reference_trial"}
        diff = {key for key in trial if key not in ignore and trial[key] != ref[key]}
        factor = trial["changed_factor"]
        assert diff == (set() if factor == "none" else {"variant"} if factor in ("fixed_size", "anchor_sizes") else {factor})
        assert trial["initialization"] == "fresh_detector_head_cached_ImageNet_backbone"
        assert trial["epochs"] == 5


@pytest.mark.parametrize("defect", ["seed", "loop", "status", "unknown"])
def test_registry_rejects_undocumented_trials(tmp_path, runner, defect):
    registry = json.loads((ROOT / "configs/controlled_detection_trials.json").read_text())
    trial = "faster_small_anchors"
    if defect == "seed": registry["trials"][trial]["seed"] = 1
    elif defect == "loop": registry["automatic_trial_loop"] = True
    elif defect == "status": registry["status"] = "RUNNING"
    else: trial = "all"
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError): runner.load_trial(path, trial)


def test_native_small_anchors_keep_head_and_other_rpn_settings():
    torch.manual_seed(42)
    base = build_detector("fasterrcnn_mobilenet_v3_large_fpn")
    torch.manual_seed(42)
    variant = build_detector("fasterrcnn_mobilenet_v3_large_fpn", anchor_sizes=[[8, 16, 32, 64, 128]] * 3)
    assert variant.rpn.anchor_generator.sizes == ((8, 16, 32, 64, 128),) * 3
    assert variant.rpn.anchor_generator.num_anchors_per_location() == [15] * 3
    assert variant.rpn.head.cls_logits.out_channels == base.rpn.head.cls_logits.out_channels == 15
    assert variant.rpn.head.bbox_pred.out_channels == 60
    assert variant.rpn._pre_nms_top_n == base.rpn._pre_nms_top_n
    assert variant.rpn._post_nms_top_n == base.rpn._post_nms_top_n
    assert variant.rpn.nms_thresh == base.rpn.nms_thresh
    assert variant.roi_heads.nms_thresh == base.roi_heads.nms_thresh
    assert torch.equal(variant.rpn.head.cls_logits.weight, base.rpn.head.cls_logits.weight)
    assert "controlled_variant" not in detector_info(base)
    assert detector_info(variant)["controlled_variant"]["anchors_per_location"] == [15] * 3


def test_fixed_resolution_uses_native_box_transform_without_changing_anchors():
    model = build_detector("fasterrcnn_mobilenet_v3_large_fpn", fixed_size=[320, 320])
    model.eval()
    box = torch.tensor([[64., 48., 128., 96.]])
    with torch.no_grad():
        images, targets = model.transform([torch.zeros(3, 480, 640)], [{"boxes": box, "labels": torch.ones(1, dtype=torch.long)}])
    assert images.tensors.shape[-2:] == (320, 320)
    assert torch.equal(targets[0]["boxes"], torch.tensor([[32., 32., 64., 64.]]))
    assert model.rpn.anchor_generator.sizes == ((32, 64, 128, 256, 512),) * 3
    assert model.transform.min_size == (480,) and model.transform.max_size == 640


@pytest.mark.parametrize("kwargs", [{"anchor_sizes": [[8, 16]] * 3}, {"anchor_sizes": [[True] * 5] * 3},
                                    {"fixed_size": [0, 320]}, {"fixed_size": [320., 320]}])
def test_invalid_variant_options_refused(kwargs):
    with pytest.raises(ValueError): build_detector("fasterrcnn_mobilenet_v3_large_fpn", **kwargs)


def test_ssdlite_does_not_silently_accept_faster_variants():
    with pytest.raises(ValueError): build_detector("ssdlite320", fixed_size=[320, 320])


@pytest.mark.parametrize("defect", ["test_rows", "unapproved", "changed_science", "wrong_plan", "best_resume"])
def test_guards_before_gpu_model_optimizer(runner, inputs, monkeypatch, defect):
    args, config, approval = inputs
    if defect == "test_rows":
        args.manifest.write_text('{"rows":[{"split":"test"}]}')
    elif defect == "unapproved":
        approval["status"] = "READY_FOR_REVIEW"
    elif defect == "changed_science":
        config["event_representation"]["c_max"] = 11
    elif defect == "wrong_plan":
        approval["training_authorization"]["controlled_detection"]["trial"] = "faster_reference"
    else:
        args.resume = args.output_dir / "best.pt"
    args.config.write_text(json.dumps(config))
    args.checkpoint.write_text(json.dumps(approval))
    gpu, builder, optimizer = Mock(), Mock(), Mock()
    monkeypatch.setattr(runner.history, "require_gpu_ready", gpu)
    monkeypatch.setattr(runner, "build_trial_model", builder)
    monkeypatch.setattr(runner.torch.optim, "SGD", optimizer)
    with pytest.raises((RuntimeError, ValueError)): runner.run_training(args)
    gpu.assert_not_called(); builder.assert_not_called(); optimizer.assert_not_called()
    assert not args.output_dir.exists()


def test_current_trial_preflight_is_required_before_output_or_gpu(runner, inputs, monkeypatch):
    args, _, _ = inputs
    proof = proof_for(runner, args)
    proof["payload"]["settings"]["seed"] = 123
    args.preflight_file.write_text(json.dumps(proof))
    gpu = Mock()
    monkeypatch.setattr(runner.history, "require_gpu_ready", gpu)
    with pytest.raises(RuntimeError, match="exact"): runner.run_training(args)
    gpu.assert_not_called()
    assert not args.output_dir.exists()


class FakeDataset:
    def __init__(self, split):
        self.rows = [{"sequence": split, "annotation_index": i + 1, "t_end_us": 10000 + i} for i in range(4 if split == "train" else 2)]
        self.closed = False
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        return torch.zeros(3, 2, 2), {"boxes": torch.tensor([[0., 0., 1., 1.]]), "labels": torch.ones(1, dtype=torch.long),
                                    "sample_index": torch.tensor(index), "raw_event_count": torch.tensor(10),
                                    "rectified_event_count": torch.tensor(8)}
    def close(self): self.closed = True


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.]))
    def to(self, device): return self
    def forward(self, images, targets=None):
        if self.training: return {"loss": self.weight.sum() * 0 + 1}
        return [{"boxes": torch.tensor([[0., 0., 1., 1.]]), "scores": torch.tensor([.9]), "labels": torch.ones(1, dtype=torch.long)} for _ in images]


def mock_runtime(runner, monkeypatch, aps=(.1, .3, .2, .3, .25)):
    train, validation = FakeDataset("train"), FakeDataset("validation")
    model = FakeModel()
    monkeypatch.setattr(runner, "datasets", lambda *a: (train, validation))
    monkeypatch.setattr(runner, "build_trial_model", lambda *a: model)
    monkeypatch.setattr(runner, "detector_info", lambda *a: {"name": "SYNTHETIC_TEST_ONLY"})
    monkeypatch.setattr(runner.history, "require_gpu_ready", lambda *a: (torch.device("cpu"), {"gpu_name": "SYNTHETIC_TEST_ONLY"}))
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: 123)
    monkeypatch.setattr(runner.history, "_resource_context", lambda: {"ram_total_bytes": None})
    values = iter(aps)
    monkeypatch.setattr(runner, "evaluate_detection", lambda *a, **k: {"AP50": next(values)})
    calls = []
    def trained(model, loader, *a):
        batches = list(loader)
        calls.append(True)
        return {"mean_loss": .2, "examples": sum(len(b[0]) for b in batches)}
    monkeypatch.setattr(runner, "train_one_epoch", trained)
    return train, validation, model, calls


def test_preflight_no_optimizer_backward_or_persistent_model_update(runner, inputs, monkeypatch):
    args, _, _ = inputs
    args.preflight_only = True
    _, _, model, calls = mock_runtime(runner, monkeypatch)
    optimizer = Mock(side_effect=AssertionError("No optimizer during preflight"))
    monkeypatch.setattr(torch.optim, "SGD", optimizer)
    result = runner.preflight(args)
    assert result["status"] == "READY_FORWARD_ONLY"
    assert result["optimizer_updates"] == result["backward_calls"] == 0
    assert result["full_backward_memory_verified"] is False
    assert model.weight.grad is None and not calls and not args.output_dir.exists()
    optimizer.assert_not_called()


def test_mocked_five_epochs_and_completed_resume_keep_best_and_rng(runner, inputs, monkeypatch):
    args, _, _ = inputs
    train, validation, model, calls = mock_runtime(runner, monkeypatch)
    proof_for(runner, args)
    result = runner.run_training(args)
    assert result["status"] == "COMPLETE" and result["completed_epochs"] == 5 and len(calls) == 5
    last = torch.load(args.output_dir / "last.pt", weights_only=True)
    best = torch.load(args.output_dir / "best.pt", weights_only=True)
    assert best["completed_epoch"] == 2 and best["best_ap50"] == .3
    assert len(last["history"]) == 5
    assert all(row["validation_mean_loss"] > 0 for row in last["history"])
    assert last["history"][0]["validation_loss"] == 1.0  # native component name of the fake model
    metadata = json.loads((args.output_dir / "run_metadata.json").read_bytes())
    assert metadata["sessions"][0]["determinism"]["deterministic_algorithms"] is False
    assert "validation_mean_loss" in next(csv.DictReader((args.output_dir / "epochs.csv").open()))
    assert train.closed and validation.closed
    args.resume = args.output_dir / "last.pt"
    restored = Mock()
    monkeypatch.setattr(runner.history, "restore_rng", restored)
    runner.run_training(args)
    restored.assert_called_once()
    assert len(calls) == 5
    assert (args.output_dir / "event_counts_session_01.csv").is_file()
    assert len(list(csv.DictReader((args.output_dir / "event_counts_session_00.csv").open()))) == 6


def test_new_run_refuses_existing_outputs(runner, inputs, monkeypatch):
    args, _, _ = inputs
    proof_for(runner, args)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "keep.txt").write_text("preserve")
    with pytest.raises(FileExistsError): runner.run_training(args)
    assert (args.output_dir / "keep.txt").read_text() == "preserve"


def test_resume_repairs_best_and_csv_after_last_committed_first(runner, inputs, monkeypatch):
    args, _, _ = inputs
    _, _, _, calls = mock_runtime(runner, monkeypatch)
    proof_for(runner, args)
    publish = runner.history._atomic_checkpoint
    failed = []
    def interrupted(path, state):
        if path.name == "best.pt" and state["completed_epoch"] == 2 and not failed:
            failed.append(True)
            raise OSError("synthetic interruption after last.pt commit")
        publish(path, state)
    monkeypatch.setattr(runner.history, "_atomic_checkpoint", interrupted)
    with pytest.raises(OSError): runner.run_training(args)
    assert torch.load(args.output_dir / "last.pt", weights_only=True)["completed_epoch"] == 2
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 1
    args.resume = args.output_dir / "last.pt"
    runner.run_training(args)
    best = torch.load(args.output_dir / "best.pt", weights_only=True)
    assert best["completed_epoch"] == 2 and len(calls) == 5
    assert len(list(csv.DictReader((args.output_dir / "epochs.csv").open()))) == 5


def test_completed_resume_repairs_last_epoch_publication_without_new_training(runner, inputs, monkeypatch):
    args, _, _ = inputs
    _, _, _, calls = mock_runtime(runner, monkeypatch, aps=(.1, .2, .3, .4, .5))
    proof_for(runner, args)
    runner.run_training(args)
    created = json.loads((args.output_dir / "run_metadata.json").read_bytes())["created_utc"]
    last = torch.load(args.output_dir / "last.pt", weights_only=True)
    stale_best = {**last, "completed_epoch": 4, "history": last["history"][:4], "best_ap50": .4}
    torch.save(stale_best, args.output_dir / "best.pt")
    (args.output_dir / "epochs.csv").write_text("epoch\n1\n")
    args.resume = args.output_dir / "last.pt"
    runner.run_training(args)
    assert len(calls) == 5
    assert torch.load(args.output_dir / "best.pt", weights_only=True)["completed_epoch"] == 5
    assert len(list(csv.DictReader((args.output_dir / "epochs.csv").open()))) == 5
    assert json.loads((args.output_dir / "run_metadata.json").read_bytes())["created_utc"] == created


def test_equal_counts_do_not_allow_changed_runtime_manifest(runner, inputs):
    args, _, approval = inputs
    manifest = json.loads(args.manifest.read_bytes())
    manifest["rows"][0]["t_end_us"] = 123
    args.manifest.write_text(json.dumps(manifest))
    approval["training_authorization"]["controlled_detection"]["manifest_sha256"] = runner.digest(args.manifest)
    args.checkpoint.write_text(json.dumps(approval))
    with pytest.raises(ValueError, match="exact approved portable"):
        runner.validate_inputs(args)


def test_backbone_payload_refuses_cache_changed_after_preflight(runner, tmp_path, monkeypatch):
    from hashlib import sha256
    path = tmp_path / "checkpoints/backbone.pth"
    path.parent.mkdir()
    path.write_bytes(b"SYNTHETIC_TEST_ONLY: original backbone")
    expected = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(runner, "approved_asset", lambda name: {"cache_file": "model_cache/checkpoints/backbone.pth", "sha256": expected})
    assert runner.backbone_provenance({"backbone_cache": str(tmp_path)})["sha256"] == expected
    path.write_bytes(b"changed synthetic backbone")
    with pytest.raises(ValueError, match="backbone checksum"):
        runner.backbone_provenance({"backbone_cache": str(tmp_path)})


def test_asset_pin_refuses_changed_portable_metadata(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "portable_manifest.json").write_text('{}')
    with pytest.raises(ValueError, match="checksum differs"):
        runner.approved_asset("portable_manifest.json")


def test_bad_backbone_is_refused_before_preflight_gpu_or_model(runner, inputs, monkeypatch):
    args, _, _ = inputs
    args.preflight_only = True
    def invalid(config): raise ValueError("Cached backbone checksum differs")
    monkeypatch.setattr(runner, "backbone_provenance", invalid)
    gpu, model = Mock(), Mock()
    monkeypatch.setattr(runner.history, "require_gpu_ready", gpu)
    monkeypatch.setattr(runner, "build_trial_model", model)
    with pytest.raises(ValueError, match="checksum"):
        runner.preflight(args)
    gpu.assert_not_called(); model.assert_not_called()
    assert not args.preflight_file.exists()
