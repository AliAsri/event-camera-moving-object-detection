"""Plot measured validation GT coverage; keep one-to-one recall distinct."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from colab_setup import sha256_file
from train_detection import atomic_json


ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    ("anchors_clipped", "Ancres (clippées)"),
    ("rpn_decoded_clipped", "RPN décodé, avant filtres"),
    ("rpn_topk", "RPN top-k par niveau"),
    ("rpn_objectness", "RPN objectness ≥ 0,05"),
    ("rpn_nms", "RPN après NMS"),
    ("rpn_final", "RPN envoyé aux ROI"),
    ("roi_regressed", "ROI régressées, tout score"),
    ("roi_operational_pre_nms", "ROI score ≥ 0,50, avant NMS"),
    ("roi_operational", "Détections finales : couverture"),
)


def write_tables(path, summary, coverage):
    """Render raw counts directly from the diagnostic CSV, without interpretation."""
    lookup = {(row["area_bin"], row["stage"]): row for row in coverage if float(row["iou_threshold"]) == .5}
    lines = ["# Diagnostic RPN / ROI — tableaux générés", "",
             "Validation `zurich_city_00_a`, 937 images, IoU ≥ 0,50, scores et checkpoint inchangés.", "",
             "Couverture indépendante : une boîte peut couvrir plusieurs GT. La dernière ligne utilise l'appariement un-à-un.", "",
             "| Étape | Tous / 3276 | Petits / 1506 | Moyens / 937 | Grands / 833 |",
             "|---|---:|---:|---:|---:|"]
    for stage, label in STAGES:
        values = [f"{lookup[area, stage]['covered_gt']} ({100 * float(lookup[area, stage]['coverage']):.2f} %)"
                  for area in ("all", "small", "medium", "large")]
        lines.append("| " + " | ".join([label, *values]) + " |")
    metrics = summary["operating_metrics"]
    values = [f"{item['TP']} ({100 * item['recall']:.2f} %)"
              for item in [metrics, *(metrics["by_area"][area] for area in ("small", "medium", "large"))]]
    lines.extend(["| " + " | ".join(["Rappel final un-à-un", *values]) + " |", "",
                  "Source : `results/metrics/phase4_rpn_diagnostic/coverage.csv` et `summary.json`.", "",
                  "Les boîtes intermédiaires ne sont pas archivées ; les étapes finales et le matching sont recalculés depuis le cache natif par le vérificateur indépendant.", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/metrics/phase4_rpn_diagnostic")
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/phase4_rpn_diagnostic.png")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/reports/phase4_rpn_tables.md")
    args = parser.parse_args()
    summary = json.loads((args.input_dir / "summary.json").read_bytes())
    coverage_path = args.input_dir / "coverage.csv"
    if sha256_file(coverage_path) != summary["tables"]["coverage.csv"]:
        raise ValueError("Coverage table differs from the diagnostic provenance")
    with coverage_path.open(encoding="utf-8", newline="") as stream:
        coverage = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), sharey=True)
    y = np.arange(len(STAGES) + 1)
    labels = [label for _, label in STAGES] + ["Rappel final : appariement 1-à-1"]
    for ax, area, title in zip(axes, ("small", "medium", "large"),
                               ("Petits : aire ≤ 253 px²", "Moyens : 253 < aire ≤ 918 px²", "Grands : aire > 918 px²"), strict=True):
        values = [100 * float(next(row["coverage"] for row in coverage
                                  if row["stage"] == stage and row["area_bin"] == area
                                  and float(row["iou_threshold"]) == .5)) for stage, _ in STAGES]
        area_metrics = summary["operating_metrics"]["by_area"][area]
        values.append(100 * area_metrics["recall"])
        bars = ax.barh(y, values, height=.66,
                       color=["#6b7b90"] * 6 + ["#318a9b", "#d89a37", "#5484bf", "#5484bf"])
        bars[-1].set_hatch("///")
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(y, labels)
        ax.set_xlabel("Couverture GT à IoU ≥ 0,50 (%)")
        ax.set_title(f"{title}\nn = {area_metrics['gt_count']} GT", fontsize=11)
        ax.grid(axis="x", alpha=.20)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for bar, value in zip(bars, values, strict=True):
            ax.text(value + 1.2, bar.get_y() + bar.get_height() / 2, f"{value:.1f} %", va="center", fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Faster R-CNN MobileNetV3-FPN — diagnostic sur la validation DSEC-MOD", fontsize=14)
    fig.text(.5, .035,
             "937 images · fenêtre 10 ms · checkpoint et seuils inchangés · aucun entraînement\n"
             "Couverture : au moins une boîte par GT, sans contrainte d'unicité. La dernière ligne utilise l'appariement 1-à-1.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.24, right=.98, top=.84, bottom=.18, wspace=.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor="white")
    plt.close(fig)
    write_tables(args.tables, summary, coverage)
    atomic_json(args.output.with_suffix(".json"), {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_summary_sha256": sha256_file(args.input_dir / "summary.json"),
        "source_coverage_sha256": sha256_file(coverage_path),
        "figure_sha256": sha256_file(args.output), "script_sha256": sha256_file(__file__),
        "tables_sha256": sha256_file(args.tables),
        "source_status": summary["source_status"], "synthetic_results": False})
    print(args.output)


if __name__ == "__main__":
    main()
