"""Measure tentative stereo feature residuals without filtering vertical errors."""

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral, Real
from pathlib import Path
import platform
import shutil
import subprocess

import cv2
import numpy as np


def _ratio_matches(descriptors_query, descriptors_train, norm, ratio_threshold):
    """Return descriptor matches passing the two-neighbour ambiguity test."""
    if descriptors_query is None or descriptors_train is None or len(descriptors_train) < 2:
        return {}
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    accepted = {}
    for neighbours in matcher.knnMatch(descriptors_query, descriptors_train, k=2):
        if len(neighbours) != 2:
            continue
        best, second = neighbours
        if second.distance <= 0:
            continue
        ratio = float(best.distance / second.distance)
        if ratio < ratio_threshold:
            accepted[best.queryIdx] = (best, ratio)
    return accepted


def _dy_summary(dy):
    """Describe signed vertical differences; leave absent measurements missing."""
    dy = np.asarray(dy, dtype=np.float64)
    return {
        "median_abs_dy_px": float(np.median(np.abs(dy))) if dy.size else None,
        "p95_abs_dy_px": float(np.percentile(np.abs(dy), 95)) if dy.size else None,
        "mean_signed_dy_px": float(dy.mean()) if dy.size else None,
        "median_signed_dy_px": float(np.median(dy)) if dy.size else None,
        "max_abs_dy_px": float(np.max(np.abs(dy))) if dy.size else None,
    }


def _fundamental_consensus(matches):
    """Add a separate general-F association diagnostic, preserving all raw matches."""
    diagnostic = {
        "status": "NOT_ENOUGH_INLIERS", "model": "GENERAL_FUNDAMENTAL_MATRIX",
        "estimator": "cv2.findFundamentalMat, cv2.FM_RANSAC",
        "ransac_reprojection_threshold_px": 2.0, "confidence": 0.99,
        "max_iterations": 2000, "seed": 42,
        "threshold_reason": (
            "Two pixels allow feature localization and event-map rasterization differences "
            "during association. This point-to-epipolar-line tolerance is not a "
            "calibration acceptance threshold or a threshold on vertical displacement."
        ),
        "horizontal_epipolar_constraint_imposed": False,
        "minimum_inliers_for_summary": 8,
        "matrix": None, "inlier_count": 0,
        "inlier_flags": [None] * len(matches), "inlier_summary": _dy_summary([]),
        "reason": "At least eight tentative correspondences are required for this diagnostic.",
    }
    for match in matches:
        match["fundamental_inlier"] = None
    if len(matches) < 8:
        return diagnostic
    left = np.asarray([[match["x_left_px"], match["y_left_px"]] for match in matches], dtype=np.float64)
    right = np.asarray([[match["x_right_px"], match["y_right_px"]] for match in matches], dtype=np.float64)
    cv2.setRNGSeed(diagnostic["seed"])
    matrix, mask = cv2.findFundamentalMat(
        left, right, cv2.FM_RANSAC, diagnostic["ransac_reprojection_threshold_px"],
        diagnostic["confidence"], diagnostic["max_iterations"],
    )
    if (matrix is None or mask is None or np.shape(matrix) != (3, 3)
            or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 2
            or np.size(mask) != len(matches)):
        diagnostic["reason"] = "No finite nondegenerate fundamental matrix and matching inlier mask returned."
        return diagnostic
    inliers = np.asarray(mask).ravel() != 0
    diagnostic["matrix"] = np.asarray(matrix).tolist()
    diagnostic["inlier_flags"] = inliers.tolist()
    diagnostic["inlier_count"] = int(inliers.sum())
    for match, inlier in zip(matches, inliers):
        match["fundamental_inlier"] = bool(inlier)
    if inliers.sum() < 8:
        diagnostic["reason"] = "Fewer than eight inliers; no inlier residual summary is reported."
        return diagnostic
    diagnostic["status"] = "MEASURED_GENERAL_F_CONSENSUS"
    diagnostic["reason"] = "General-F consensus only; a coherent wrong association can still pass."
    diagnostic["inlier_summary"] = _dy_summary([match["dy_px"] for match in matches if match["fundamental_inlier"]])
    return diagnostic


def measure_epipolar_residual(left_u8, right_u8, *, ratio_threshold=0.75, nfeatures=2000):
    """Match native SIFT/ORB descriptors and measure y_left - y_right in pixels.

    Both descriptor directions must pass the same ratio test and agree on the
    correspondence. Raw matches are never filtered by disparity, vertical
    residual or SGBM output. A separately labelled general-F RANSAC consensus
    is diagnostic only: all raw coordinates and their statistics are retained.
    Repeated structures and event timing differences can leave outliers.
    The result describes these tentative photometric correspondences only;
    it does not establish a general calibration or synchronization accuracy.
    """
    left, right = np.asarray(left_u8), np.asarray(right_u8)
    if (left.dtype != np.uint8 or right.dtype != np.uint8
            or left.ndim != 2 or right.ndim != 2
            or left.shape != right.shape or not left.size):
        raise ValueError("Images must be nonempty uint8 grayscale arrays of matching shape")
    if (isinstance(ratio_threshold, (bool, np.bool_))
            or not isinstance(ratio_threshold, Real)
            or not np.isfinite(ratio_threshold) or not 0 < ratio_threshold < 1):
        raise ValueError("ratio_threshold must be a finite scalar strictly between zero and one")
    if (isinstance(nfeatures, (bool, np.bool_)) or not isinstance(nfeatures, Integral)
            or nfeatures <= 0):
        raise ValueError("nfeatures must be a positive integer")
    use_sift = callable(getattr(cv2, "SIFT_create", None))
    detector = (cv2.SIFT_create(nfeatures=int(nfeatures)) if use_sift
                else cv2.ORB_create(nfeatures=int(nfeatures)))
    norm = cv2.NORM_L2 if use_sift else cv2.NORM_HAMMING
    keypoints_left, descriptors_left = detector.detectAndCompute(left, None)
    keypoints_right, descriptors_right = detector.detectAndCompute(right, None)
    forward = _ratio_matches(descriptors_left, descriptors_right, norm, ratio_threshold)
    backward = _ratio_matches(descriptors_right, descriptors_left, norm, ratio_threshold)
    matches = []
    for query_index in sorted(forward):
        match, forward_ratio = forward[query_index]
        reverse = backward.get(match.trainIdx)
        if reverse is None or reverse[0].trainIdx != query_index:
            continue
        x_left, y_left = keypoints_left[query_index].pt
        x_right, y_right = keypoints_right[match.trainIdx].pt
        matches.append({
            "keypoint_left_index": int(query_index),
            "keypoint_right_index": int(match.trainIdx),
            "x_left_px": float(x_left), "y_left_px": float(y_left),
            "x_right_px": float(x_right), "y_right_px": float(y_right),
            "dy_px": float(y_left-y_right), "dx_px": float(x_left-x_right),
            "descriptor_distance": float(match.distance),
            "ratio_left_to_right": forward_ratio,
            "ratio_right_to_left": reverse[1],
        })
    summary = _dy_summary([match["dy_px"] for match in matches])
    fundamental_consensus = _fundamental_consensus(matches)
    return {
        "status": "MEASURED_TENTATIVE_CORRESPONDENCES" if matches else "NOT_ENOUGH_MATCHES",
        "detector": "SIFT" if use_sift else "ORB",
        "descriptor_norm": "L2" if use_sift else "HAMMING",
        "nfeatures_requested": int(nfeatures), "ratio_threshold": float(ratio_threshold),
        "mutual_ratio_check": True, "geometry_filter": "NONE",
        "delta_convention": "dy=y_left-y_right; dx=x_left-x_right; pixels",
        "keypoint_count_left": len(keypoints_left), "keypoint_count_right": len(keypoints_right),
        "ratio_matches_left_to_right": len(forward), "ratio_matches_right_to_left": len(backward),
        "match_count": len(matches), "summary": summary, "matches": matches,
        "fundamental_consensus": fundamental_consensus,
    }


def _plot_correspondences(left_u8, right_u8, measurement, output_path, *, sequence, start_us, end_us):
    """Show raw matches and the separately labelled general-F association subset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 12), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(3, 3, 1.2))
    raw_axis = fig.add_subplot(grid[0, :])
    consensus_axis = fig.add_subplot(grid[1, :])
    raw_hist = fig.add_subplot(grid[2, 0])
    consensus_hist = fig.add_subplot(grid[2, 1])
    width = left_u8.shape[1]
    consensus = measurement["fundamental_consensus"]
    groups = [
        (raw_axis, raw_hist, measurement["matches"], "Brut : toutes les correspondances", measurement["summary"]),
        (consensus_axis, consensus_hist,
         [match for match in measurement["matches"] if match["fundamental_inlier"]],
         "Diagnostic distinct : consensus F générale RANSAC (distance à la ligne 2 px)",
         consensus["inlier_summary"]),
    ]
    for axis, histogram, matches, title, summary in groups:
        axis.imshow(np.concatenate((left_u8, right_u8), axis=1), cmap="gray", vmin=0, vmax=255)
        dy = np.asarray([match["dy_px"] for match in matches])
        scale = max(float(np.abs(dy).max()), 1e-12) if dy.size else 1.0
        norm = Normalize(vmin=-scale, vmax=scale)
        for match in matches:
            colour = plt.get_cmap("coolwarm")(norm(match["dy_px"]))
            axis.plot([match["x_left_px"], match["x_right_px"] + width],
                      [match["y_left_px"], match["y_right_px"]],
                      color=colour, linewidth=0.6, marker=".", markersize=2, alpha=0.75)
        axis.axvline(width-0.5, color="yellow", linewidth=0.7)
        axis.set_title(f"{title} — n={len(matches)}")
        axis.set_xlabel(f"x (pixels ; droite décalée de {width} pixels pour l'affichage)")
        axis.set_ylabel("y (pixels)")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="coolwarm"), ax=axis,
                     label="dY = yG − yD (px)", shrink=0.8)
        if dy.size:
            histogram.hist(dy, bins=min(50, max(5, int(np.sqrt(len(dy))))), color="steelblue")
            histogram.axvline(0, color="black", linestyle="--", linewidth=0.8)
        else:
            histogram.text(0.5, 0.5, "NOT_ENOUGH_INLIERS", ha="center", transform=histogram.transAxes)
        if summary["median_abs_dy_px"] is not None:
            histogram.set_title(f"Médiane |dY|={summary['median_abs_dy_px']:.3f} px ; "
                                f"p95={summary['p95_abs_dy_px']:.3f} px", fontsize=10)
        histogram.set_xlabel("dY signé (pixels) ; aucun seuil direct sur y")
        histogram.set_ylabel("Correspondances")
    fig.suptitle(f"DSEC réel — {sequence} — contrôle épipolaire descriptif, sans seuil de réussite\n"
                 f"[{start_us}, {end_us}) µs ; time-surface 50 ms, tau 50 ms ; "
                 f"{measurement['detector']}, ratio mutuel < {measurement['ratio_threshold']:g}\n"
                 "F estimée librement, sans imposer des épipolaires horizontales ; brut conservé", fontsize=12)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def run_epipolar_check(project_root):
    """Inspect the approved real sequence at the fixed preview timestamp."""
    from .pipeline import stereo_event_frames
    from .representations import quantize_uint8

    root = Path(project_root).resolve()
    sequence_name = "zurich_city_04_e"
    sequence = root / "data/DSEC/train" / sequence_name
    end_us, window_us, tau_us = 36887500430, 50000, 50000.0
    paths = {f"{side}_{kind}_path": sequence / f"events/{side}/{name}"
             for side in ("left", "right")
             for kind, name in (("events", "events.h5"), ("map", "rectify_map.h5"))}
    frames = stereo_event_frames(**paths, start_us=end_us-window_us, end_us=end_us,
                                  c_max=5.0, tau_us=tau_us)
    left_u8 = quantize_uint8(frames["left"]["frame"][2])
    right_u8 = quantize_uint8(frames["right"]["frame"][2])
    cv2.setRNGSeed(42)
    measurement = measure_epipolar_residual(left_u8, right_u8)
    output_figure = root / "results/figures/phase3_epipolar_correspondences.png"
    _plot_correspondences(left_u8, right_u8, measurement, output_figure,
                          sequence=sequence_name, start_us=end_us-window_us, end_us=end_us)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                         text=True, check=False) if shutil.which("git") else None
    report = {
        "source_status": "DSEC_OFFICIAL_REAL_DATA",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sequence": sequence_name, "input_directory": str(sequence),
        "download_manifest": "results/reports/dsec_download_manifest.json",
        "git_hash": git.stdout.strip() if git and git.returncode == 0 else "not_available",
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "platform": platform.platform(), "seed": 42,
        "start_us": end_us-window_us, "end_us": end_us, "window_us": window_us,
        "clock": "global_integer_microseconds", "window_convention": "[start_us,end_us)",
        "representation": "latest-event time surface, exp(-(end_us-latest_time_us)/tau_us)",
        "tau_us": tau_us, "quantization": "floor(clip(surface,0,1)*255+0.5), uint8",
        "c_max": 5.0, "c_max_affects_feature_image": False,
        "stereo_matching_dependency": "NONE; SGBM results not used",
        "measurement": measurement,
        "rectification": {side: frames[side]["rectification"] for side in ("left", "right")},
        "figure": output_figure.relative_to(root).as_posix(),
        "limitations": [
            "Mutual descriptor ratio matching is photometric evidence, not ground-truth correspondence.",
            "Repeated structures and viewpoint/event timing differences may leave false matches.",
            "The raw measurements preserve all mutual-ratio matches; no direct y/disparity threshold is applied.",
            "A separate general-F RANSAC association diagnostic uses a 2 px point-line tolerance, confidence 0.99 and seed 42.",
            "The F model does not impose horizontal epipolar lines and can still accept coherent false matches or degenerate scene geometry.",
            "No acceptance threshold and no claim of general epipolar or synchronization accuracy.",
            "One synchronized 50 ms window only; these observations do not validate all sequence frames.",
        ],
    }
    output = root / "results/reports/phase3_epipolar_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure unfiltered real stereo feature residuals.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    arguments = parser.parse_args()
    report = run_epipolar_check(arguments.root)
    print(json.dumps({"source_status": report["source_status"],
                      "match_count": report["measurement"]["match_count"],
                      "summary": report["measurement"]["summary"],
                      "fundamental_consensus": {
                          key: report["measurement"]["fundamental_consensus"][key]
                          for key in ("status", "inlier_count", "inlier_summary")
                      },
                      "figure": report["figure"]}, ensure_ascii=False, indent=2))
