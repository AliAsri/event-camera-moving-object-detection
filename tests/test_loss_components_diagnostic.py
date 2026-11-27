"""SYNTHETIC_TEST_ONLY checks for the loss-component diagnostic script."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("diagnose_loss_components", ROOT / "scripts/diagnose_loss_components.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_evenly_spaced_is_deterministic_sorted_and_bounded():
    assert diagnostic.evenly_spaced(10, 3) == [0, 4, 9]
    assert diagnostic.evenly_spaced(3, 10) == [0, 1, 2]
    assert diagnostic.evenly_spaced(5, 5) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        diagnostic.evenly_spaced(0, 3)


def test_summarize_sums_components_and_pools_roi_fraction():
    records = [
        {"loss_classifier": .1, "loss_box_reg": .2, "loss_objectness": .3, "loss_rpn_box_reg": .4,
         "roi_sampled": 100, "roi_foreground": 10, "gt_count": 2},
        {"loss_classifier": .3, "loss_box_reg": .0, "loss_objectness": .1, "loss_rpn_box_reg": .0,
         "roi_sampled": 300, "roi_foreground": 50, "gt_count": 0},
    ]
    summary = diagnostic.summarize(records)
    assert summary["loss_classifier"] == pytest.approx(.2)
    assert summary["loss_total"] == pytest.approx(.2 + .1 + .2 + .2)
    assert summary["roi_foreground_fraction"] == pytest.approx(60 / 400)
    assert summary["images"] == 2 and summary["images_with_gt"] == 1
    with pytest.raises(ValueError):
        diagnostic.summarize([])


def test_measure_counts_native_roi_samples_and_restores_sampler():
    from pfe_events.detection_models import build_detector

    torch.manual_seed(0)
    model = build_detector(diagnostic.FASTER)
    original = model.roi_heads.select_training_samples
    image = torch.zeros(3, 480, 640)
    image[:, 100:200, 100:220] = 1.0
    target = {"boxes": torch.tensor([[100., 100., 220., 200.]]), "labels": torch.ones(1, dtype=torch.int64)}

    class Dataset:
        def __getitem__(self, index):
            return image, target

    first = diagnostic.measure(model, Dataset(), [0], seed=5)
    second = diagnostic.measure(model, Dataset(), [0], seed=5)
    assert model.roi_heads.select_training_samples == original
    assert first == second  # identical seeded sampling gives identical losses
    record = first[0]
    assert set(diagnostic.LOSS_KEYS) <= set(record)
    assert 0 < record["roi_foreground"] <= record["roi_sampled"] <= 512
    assert all(parameter.grad is None for parameter in model.parameters())


def test_same_protocol_comparison_uses_common_epochs_only():
    spec_compare = importlib.util.spec_from_file_location(
        "compare_same_protocol_runs", ROOT / "scripts/compare_same_protocol_runs.py")
    module = importlib.util.module_from_spec(spec_compare)
    spec_compare.loader.exec_module(module)
    rows = module.compare({1: .10, 2: .20, 3: .30}, {1: .12, 2: .15})
    assert [row["epoch"] for row in rows] == [1, 2]
    assert rows[0]["difference_pct_points"] == pytest.approx(2.0)
    assert rows[1]["absolute_difference_pct_points"] == pytest.approx(5.0)
