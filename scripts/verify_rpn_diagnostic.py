"""Verify a completed RPN diagnostic from CSV/JSON only; never run a model."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FROZEN_CONFIG_SHA256 = "34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387"
SOURCE_MANIFEST_SHA256 = "6ee43f14d726dda6257102e95d937a26437f9c3a3a017f1f713176441ede7399"
DATA_INVENTORY_SHA256 = "b532897442403a5b01b2523b21c9876b30e7b45db1700a0310ed61a8391e5254"
AREA_LABELS = ("small", "medium", "large")
STAGES = ("anchors_clipped", "rpn_decoded_clipped", "rpn_topk", "rpn_valid", "rpn_objectness",
          "rpn_nms", "rpn_final", "rpn_final_top100", "rpn_final_top300", "roi_regressed",
          "roi_score_native", "roi_valid", "roi_operational_pre_nms", "roi_nms", "roi_cap", "roi_operational")
SUBSETS = (("rpn_decoded_clipped", "rpn_topk", "rpn_valid", "rpn_objectness", "rpn_nms", "rpn_final"),
           ("rpn_final", "rpn_final_top300", "rpn_final_top100"),
           ("roi_regressed", "roi_score_native", "roi_valid", "roi_nms", "roi_cap", "roi_operational"),
           ("roi_valid", "roi_operational_pre_nms", "roi_operational"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return row["sequence"], int(row["annotation_index"]), int(row["t_end_us"])


def boolean(value):
    check(value in ("True", "False"), f"Invalid CSV boolean: {value}")
    return value == "True"


def number(value):
    result = float(value)
    check(math.isfinite(result), "Nonfinite diagnostic value")
    return result


def equal(actual, expected, name):
    if expected is None:
        check(actual in (None, ""), f"Expected empty {name}")
    elif isinstance(expected, str):
        check(actual == expected, f"Different {name}: {actual!r} != {expected!r}")
    else:
        check(math.isclose(number(actual), expected, rel_tol=1e-12, abs_tol=1e-13), f"Different {name}: {actual} != {expected}")


def box_ious(prediction, reference):
    """Independent continuous-coordinate IoU for the cached native boxes."""
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 4)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(prediction[:, None, 2:], reference[None, :, 2:])
                              - np.maximum(prediction[:, None, :2], reference[None, :, :2])).prod(axis=2)
    union = np.prod(prediction[:, 2:] - prediction[:, :2], axis=1)[:, None]
    union = union + np.prod(reference[:, 2:] - reference[:, :2], axis=1)[None, :] - intersection
    return intersection / union


def native_matches(ious):
    candidates = [(float(ious[p, g]), int(p), int(g)) for p, g in zip(*np.nonzero(ious >= .5))]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_prediction, used_gt, result = set(), set(), []
    for overlap, prediction, gt in candidates:
        if prediction not in used_prediction and gt not in used_gt:
            used_prediction.add(prediction)
            used_gt.add(gt)
            result.append((prediction, gt, overlap))
    return result


def outcome(row):
    if boolean(row["matched"]):
        return "detected"
    last = (("roi_operational", "final_available_unmatched"), ("roi_cap", "operational_score_removed"),
            ("roi_nms", "detection_cap_removed"), ("roi_valid", "roi_nms_removed"),
            ("roi_score_native", "roi_min_size_removed"), ("roi_regressed", "roi_native_score_removed"),
            ("rpn_final", "roi_regression_alignment_lost"))
    return next((name for stage, name in last if number(row[f"{stage}_best_iou"]) >= .5), "no_aligned_rpn_or_roi")


def verify(folder, reference_path, *, allow_smoke=False):
    folder, reference_path = Path(folder), Path(reference_path)
    summary = json.loads((folder / "summary.json").read_bytes())
    progress = json.loads((folder / "progress.json").read_bytes())
    smoke = summary["source_status"] == "REAL_VALIDATION_SMOKE_ONLY"
    check(not smoke or allow_smoke, "A smoke diagnostic is not a completed full validation diagnostic")
    check(summary["source_status"] in ("REAL_VALIDATION_SMOKE_ONLY", "REAL_VALIDATION_RPN_DIAGNOSTIC"), "Unexpected diagnostic origin")
    check(progress["status"] == "COMPLETED", "Wait until the diagnostic run is completed")
    n = summary["images"]
    check(n == progress["images"] == progress["total_images"] and (1 <= n <= 937 if smoke else n == 937), "Image counts differ")
    for source in (summary, progress):
        check(source["optimizer_updates"] == 0 and source["test_evaluation"] == "NOT_RUN", "Unexpected training/test activity")
    check(summary["backward_calls"] == 0 and summary["device"] == "cpu" and summary["batch_size"] == 1, "Unexpected diagnostic execution scope")
    config_path = ROOT / "configs/phase4_final_evaluation.json"
    config = json.loads(config_path.read_bytes())
    check(digest(config_path) == summary["frozen_config_sha256"] == FROZEN_CONFIG_SHA256, "Frozen configuration hash differs")
    unchanged_test_artifacts = {}
    consolidation_path = ROOT / "results/reports/phase5_consolidation.json"
    if consolidation_path.is_file():
        consolidation = json.loads(consolidation_path.read_bytes())
        check(consolidation["config_sha256"] == FROZEN_CONFIG_SHA256, "Consolidation frozen configuration hash differs")
        for source in consolidation["sources"]:
            if source["path"] in ("results/metrics/final_detection_evaluation/metrics.csv",
                                  "results/metrics/final_detection_evaluation/final_evaluation.json"):
                actual = digest(ROOT / source["path"])
                check(actual == source["sha256"], f"Official-test artifact changed: {source['path']}")
                unchanged_test_artifacts[source["path"]] = actual
    check(digest(reference_path) == summary["reference_predictions_sha256"], "Reference prediction cache hash differs")
    check(digest(ROOT / "scripts/diagnose_fasterrcnn_rpn.py") == summary["script_sha256"], "Diagnostic runner source hash differs")
    check(digest(ROOT / "src/pfe_events/rpn_diagnostics.py") == summary["diagnostic_module_sha256"], "Diagnostic module source hash differs")
    expected_tables = {f"{name}.csv" for name in ("ground_truth", "images", "coverage", "observed_outcomes", "geometry_and_score", "candidate_counts")}
    check(set(summary["tables"]) == expected_tables, "Diagnostic table inventory differs")
    hashes = {name: digest(folder / name) for name in sorted(expected_tables)}
    check(hashes == summary["tables"], "A diagnostic table differs from its recorded SHA-256")
    descriptor = next(item for item in config["detectors"] if item["model"] == "fasterrcnn_mobilenet_v3_large_fpn")
    selected = summary["selected_model"]
    for actual, expected in (("archive", "archive_file"), ("archive_sha256", "archive_sha256"),
                             ("member", "member"), ("sha256", "checkpoint_sha256"), ("epoch", "epoch")):
        equal(selected["checkpoint"][actual], descriptor[expected], f"checkpoint {actual}")
    check(selected["strict_state_dict_loaded"] is True and selected["event_representation"] == config["event_representation"], "Selected model representation differs")
    check(summary["all_native_rpn_and_roi_exact"] is True and summary["all_cached_native_outputs_exact"] is True, "Native replay equality was not reported")
    cache = json.loads(reference_path.read_bytes())
    check(cache["checkpoint"]["sha256"] == descriptor["checkpoint_sha256"] and len(cache["samples"]) == len(cache["predictions"]) == 937, "Unexpected cache checkpoint or split")
    inventory = json.loads((ROOT / "deliverables/ssdlite_colab/data_files_manifest.json").read_bytes())
    canonical_inventory_sha = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    check(canonical_inventory_sha == summary["verified_inputs"]["file_manifest_sha256"]
          == cache["colab_data_inventory_sha256"] == DATA_INVENTORY_SHA256, "Verified inventory differs from the native Colab preflight")
    check(summary["verified_inputs"]["source_manifest_sha256"] == cache["source_manifest_sha256"]
          == inventory["source_manifest_sha256"] == config["source_manifest_sha256"]
          == digest(ROOT / config["manifest"]) == SOURCE_MANIFEST_SHA256, "Source manifest differs from the frozen/native dataset")
    check(summary["verified_inputs"]["files"] == 939 and summary["verified_inputs"]["verified_bytes"] == 1050800584,
          "The full validation input verification scope differs")
    images, gt = read_csv(folder / "images.csv"), read_csv(folder / "ground_truth.csv")
    check(len(images) == n and len(gt) == summary["gt_count"], "CSV row totals differ")
    check([identity(row) for row in images] == [identity(row) for row in cache["samples"][:n]], "Image identities/order differ from native cache")
    check(len({identity(row) for row in images}) == n, "Repeated image identity")
    gt_lookup = {(identity(row), int(row["gt_index"])): row for row in gt}
    check(len(gt_lookup) == len(gt), "Repeated GT row identity")
    gt_count, tp, fp, matched_ious, area_counts, area_tp = 0, 0, 0, [], Counter(), Counter()
    anchor_count = sum(h * w * len(sizes) * len(ratios)
                       for (h, w), sizes, ratios in zip(summary["architecture"]["feature_shapes"],
                            summary["architecture"]["anchor_sizes"], summary["architecture"]["anchor_aspect_ratios"], strict=True))
    for image, sample, prediction in zip(images, cache["samples"][:n], cache["predictions"][:n], strict=True):
        key = identity(image)
        boxes = np.asarray(sample["boxes"], dtype=np.float64).reshape(-1, 4)
        native = np.asarray(prediction["boxes"], dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(prediction["scores"])
        check(np.all(np.isfinite(native)) and np.all(np.isfinite(scores)), f"Nonfinite cached native prediction: {key}")
        check(np.all((scores >= 0) & (scores <= 1)) and np.all(native >= 0)
              and np.all(native <= np.asarray([640, 480, 640, 480]))
              and np.all(native[:, 2:] > native[:, :2]), f"Invalid cached native box/score: {key}")
        check(len(scores) == len(native) == int(image["roi_cap"]), f"Native candidate count differs: {key}")
        check(len(sample["labels"]) == len(boxes) and len(prediction["labels"]) == len(native), f"Cached label lengths differ: {key}")
        check(all(label == 1 for label in sample["labels"] + prediction["labels"]), f"Unexpected cached foreground labels: {key}")
        check(int(image["gt_count"]) == len(boxes) and boolean(image["native_exact"]) and boolean(image["cached_native_exact"]), f"GT/native flags differ: {key}")
        check(int(image["degenerate_native_removed"]) == 0, f"Unexpected native degenerate box removal: {key}")
        operational = native[scores >= descriptor["score_threshold"]]
        check(len(operational) == int(image["roi_operational"]), f"Operating count differs: {key}")
        all_ious, operating_ious = box_ious(native, boxes), box_ious(operational, boxes)
        matches = native_matches(operating_ious)
        matched = {item[1] for item in matches}
        tp += len(matches)
        fp += len(operational) - len(matches)
        matched_ious.extend(item[2] for item in matches)
        gt_count += len(boxes)
        for chain in SUBSETS:
            check(all(int(image[left]) >= int(image[right]) >= 0 for left, right in zip(chain, chain[1:])), f"Nonmonotone candidate suppression: {key}, {chain}")
        check(all(0 <= int(image[stage]) <= anchor_count for stage in STAGES), f"Invalid candidate count: {key}")
        check(int(image["rpn_final"]) <= summary["architecture"]["rpn_post_nms_top_n"]
              and int(image["rpn_final_top100"]) <= 100 and int(image["rpn_final_top300"]) <= 300
              and len(native) <= summary["architecture"]["roi_detections_per_image"], f"Native candidate cap differs: {key}")
        for index, box in enumerate(boxes):
            row = gt_lookup.get((key, index))
            check(row is not None, f"Missing GT row: {key}, {index}")
            check(np.array_equal(box, [number(row[name]) for name in ("x1", "y1", "x2", "y2")]), f"GT coordinates differ: {key}, {index}")
            area = float(np.prod(box[2:] - box[:2]))
            area_bin = AREA_LABELS[int(np.searchsorted(config["evaluation"]["area_thresholds"], area, side="left"))]
            equal(row["area_px2"], area, "GT area")
            equal(row["area_bin"], area_bin, "GT area bin")
            area_counts[area_bin] += 1
            area_tp[area_bin] += index in matched
            check(boolean(row["matched"]) == (index in matched), f"Native one-to-one match differs: {key}, {index}")
            equal(row["roi_cap_best_iou"], float(all_ious[:, index].max()) if len(native) else 0., "native best IoU")
            equal(row["roi_operational_best_iou"], float(operating_ious[:, index].max()) if len(operational) else 0., "operating best IoU")
            for stage in STAGES:
                overlap, anchor = number(row[f"{stage}_best_iou"]), int(row[f"{stage}_best_anchor_id"])
                check(0 <= overlap <= 1 and -1 <= anchor < anchor_count, f"Invalid stage IoU/lineage: {key}, {index}, {stage}")
                check((anchor == -1) == (int(image[stage]) == 0), f"Empty-stage lineage differs: {key}, {stage}")
                if anchor == -1:
                    check(overlap == 0, "An empty stage cannot cover a GT")
            for chain in SUBSETS:
                check(all(number(row[f"{left}_best_iou"]) + 1e-13 >= number(row[f"{right}_best_iou"])
                          for left, right in zip(chain, chain[1:])), f"Nonmonotone same-geometry coverage: {key}, {index}, {chain}")
            check(boolean(row["rpn_covered"]) == (number(row["rpn_final_best_iou"]) >= .5)
                  and boolean(row["roi_covered"]) == (number(row["roi_regressed_best_iou"]) >= .5), "RPN/ROI coverage flags differ")
            aligned = int(row["roi_aligned_candidate_count"])
            check(0 <= aligned <= int(image["roi_regressed"]) and (aligned > 0) == boolean(row["roi_covered"]), "Aligned ROI count differs")
            if aligned:
                check(0 <= number(row["max_foreground_score_aligned_roi"]) <= 1, "Invalid aligned ROI score")
            else:
                equal(row["max_foreground_score_aligned_roi"], None, "empty aligned ROI score")
            equal(row["observed_outcome"], outcome(row), "observed outcome")
    check(gt_count == len(gt), "Unexpected extra diagnostic GT rows")
    if not smoke:
        check(gt_count == 3276 and area_counts == Counter(small=1506, medium=937, large=833), "Full validation GT/area totals differ")
        check(tp == 626 and fp == 448, "Full native replay differs from the selected operating point")
    metrics = summary["operating_metrics"]
    fn = gt_count - tp
    expected_metrics = {"TP": tp, "FP": fp, "FN": fn, "precision": tp / (tp + fp) if tp + fp else 0.,
                        "recall": tp / gt_count if gt_count else 0.,
                        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                        "mean_iou": float(np.mean(matched_ious)) if matched_ious else None, "AP50": None}
    for name, value in expected_metrics.items():
        equal(metrics[name], value, f"native metric {name}")
    for label in AREA_LABELS:
        for name, value in {"gt_count": area_counts[label], "TP": area_tp[label],
                            "recall": area_tp[label] / area_counts[label] if area_counts[label] else None, "AP50": None}.items():
            equal(metrics["by_area"][label][name], value, f"native {label} {name}")
    coverage_rows = read_csv(folder / "coverage.csv")
    coverage = {(row["area_bin"], row["stage"], number(row["iou_threshold"])): row for row in coverage_rows}
    check(len(coverage) == len(coverage_rows) == 4 * len(STAGES) * 3, "Coverage table keys differ")
    geometry_rows = read_csv(folder / "geometry_and_score.csv")
    geometry = {row["area_bin"]: row for row in geometry_rows}
    outcome_rows = read_csv(folder / "observed_outcomes.csv")
    outcomes = {(row["area_bin"], row["observed_outcome"]): row for row in outcome_rows}
    check(len(geometry) == len(geometry_rows) and len(outcomes) == len(outcome_rows), "Repeated geometry/outcome key")
    expected_outcome_keys = set()
    for label in ("all", *AREA_LABELS):
        group = [row for row in gt if label == "all" or row["area_bin"] == label]
        count = len(group)
        for stage in STAGES:
            for threshold in (.3, .5, .7):
                row = coverage[label, stage, threshold]
                covered = sum(number(item[f"{stage}_best_iou"]) >= threshold for item in group)
                equal(row["gt_count"], count, "coverage GT count")
                equal(row["covered_gt"], covered, "covered GT")
                equal(row["coverage"], covered / count if count else None, "coverage fraction")
        bins = {(rpn, roi): sum(boolean(row["rpn_covered"]) == rpn and boolean(row["roi_covered"]) == roi for row in group)
                for rpn in (True, False) for roi in (True, False)}
        expected = {"gt_count": count, "rpn_and_roi_covered": bins[True, True],
                    "rpn_covered_roi_uncovered": bins[True, False], "rpn_uncovered_roi_rescued": bins[False, True],
                    "rpn_and_roi_uncovered": bins[False, False],
                    "aligned_roi_but_no_operating_score": sum(boolean(row["roi_covered"]) and number(row["max_foreground_score_aligned_roi"]) < .5 for row in group),
                    "operating_score_eligible_but_no_final_box": sum(number(row["roi_operational_pre_nms_best_iou"]) >= .5 and number(row["roi_operational_best_iou"]) < .5 for row in group),
                    "detected_one_to_one": sum(boolean(row["matched"]) for row in group)}
        for name, value in expected.items():
            equal(geometry[label][name], value, f"geometry {label} {name}")
        for name, value in Counter(row["observed_outcome"] for row in group).items():
            expected_outcome_keys.add((label, name))
            row = outcomes[label, name]
            equal(row["gt_count"], count, "outcome GT count")
            equal(row["count"], value, "outcome count")
            equal(row["fraction"], value / count if count else None, "outcome fraction")
    check(set(geometry) == {"all", *AREA_LABELS} and set(outcomes) == expected_outcome_keys, "Geometry/outcome table keys differ")
    candidate_rows = read_csv(folder / "candidate_counts.csv")
    candidates = {row["stage"]: row for row in candidate_rows}
    check(len(candidates) == len(candidate_rows) and set(candidates) == set(STAGES), "Candidate-count stages differ")
    for stage, row in candidates.items():
        values = [int(image[stage]) for image in images]
        for name, value in {"images": n, "candidates_total": sum(values), "candidates_mean": sum(values) / n,
                            "candidates_min": min(values), "candidates_max": max(values)}.items():
            equal(row[name], value, f"candidate {stage} {name}")
    return {"status": "PASS", "verified_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "CSV/JSON/cache consistency; no inference, checkpoint deserialization or training",
            "images": n, "gt_count": gt_count, "gt_by_area": dict(area_counts), "native_metrics": expected_metrics,
            "matched_by_area": dict(area_tp), "negative_images": sum(int(row["gt_count"]) == 0 for row in images),
            "coverage_rows": len(coverage), "candidate_stages": len(candidates), "smoke_only": smoke,
            "output_sha256": {**hashes, "summary.json": digest(folder / "summary.json"), "progress.json": digest(folder / "progress.json")},
            "reference_predictions_sha256": digest(reference_path), "verification_script_sha256": digest(Path(__file__)),
            "frozen_config_sha256": FROZEN_CONFIG_SHA256, "unchanged_test_artifacts": unchanged_test_artifacts,
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256, "canonical_inventory_sha256": canonical_inventory_sha,
            "anchor_scope": "anchors_clipped are clipped inference observations, not the raw anchors used by the training matcher; "
                            "no monotonic geometry assumption is made from anchors to decoded boxes or from RPN to ROI regression.",
            "limitation": "Intermediate stage boxes are not archived. Their IoUs, lineage and reported native equality "
                          "can be checked for consistency only; roi_cap and roi_operational geometry/matches are recomputed from native cached boxes."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-dir", type=Path, default=ROOT / "results/metrics/phase4_rpn_diagnostic")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/derived/phase4_validation/fasterrcnn_predictions.json")
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reports/phase4_rpn_diagnostic_verification.json")
    args = parser.parse_args()
    result = verify(args.diagnostic_dir, args.reference, allow_smoke=args.allow_smoke)
    if result["smoke_only"] and args.output == ROOT / "results/reports/phase4_rpn_diagnostic_verification.json":
        raise ValueError("Choose an explicit smoke verification output to preserve the full-run audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": result["status"], "images": result["images"], "gt_count": result["gt_count"],
                      "native_TP": result["native_metrics"]["TP"], "output": str(args.output)}))
