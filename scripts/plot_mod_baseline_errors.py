"""Draw two reviewed active-region false positives from real MOD validation."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from predict_mod_baseline import IMAGE_SIZE, PROJECT_ROOT, SEQUENCE, WINDOW_US, rectified_counts, validation_rows
from pfe_events.detection_metrics import match_boxes
from pfe_events.io import load_rectify_map


EXAMPLES = [(149, 2, 'Enseigne lumineuse sur une façade'), (687, 7, 'Feu de circulation')]
MIN_COUNT, MIN_AREA, MORPH_KERNEL = 3, 40, 0
SCORE_THRESHOLD, IOU_THRESHOLD = .90, .50
DISPLAY_MAX_COUNT = 40


def draw_boxes(axis, boxes, color):
    for x1, y1, x2, y2 in boxes:
        axis.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.5))


def main():
    root = PROJECT_ROOT
    rows, manifest = validation_rows(root / 'data/derived/dsec_mod/manifest.json', require_rgb=True)
    rows = {row['annotation_index']: row for row in rows}
    predictions_path = root / 'data/derived/phase4_validation/baseline_predictions.json'
    raw = predictions_path.read_bytes()
    results = json.loads(raw)
    if results['source_manifest_sha256'] != manifest['manifest_sha256'] or results['window_us'] != WINDOW_US:
        raise ValueError('The prediction cache must match the verified manifest and event window.')
    candidate = next(item for item in results['candidates'] if (
        item['min_count'], item['min_area'], item['morph_kernel']) == (MIN_COUNT, MIN_AREA, MORPH_KERNEL))
    positions = {sample['annotation_index']: i for i, sample in enumerate(results['samples'])}

    height, width = IMAGE_SIZE
    extent = (0, width, height, 0)
    fig, axes = plt.subplots(len(EXAMPLES), 3, figsize=(14.5, 7.9), layout='constrained')
    reports = []
    for row_axes, (annotation_index, prediction_index, context) in zip(axes, EXAMPLES):
        row = rows[annotation_index]
        position = positions[annotation_index]
        sample, prediction = results['samples'][position], candidate['predictions'][position]
        box, score = prediction['boxes'][prediction_index], prediction['scores'][prediction_index]
        if (sample['sequence'] != SEQUENCE or sample['t_end_us'] != row['t_end_us']
                or score < SCORE_THRESHOLD or match_boxes([box], sample['boxes'], IOU_THRESHOLD)['FP'] != 1):
            raise ValueError(f'The selected proposal is no longer a verified false positive at frame {annotation_index}.')
        counts = rectified_counts(row, load_rectify_map(row['rectify_map_path'])).sum(axis=0)
        with Image.open(row['rgb_path']) as image:
            rgb = np.asarray(image.convert('RGB'))
        if rgb.shape != (height, width, 3):
            raise ValueError('RGB context must use the verified rectified event dimensions.')
        x1, y1, x2, y2 = box
        xlim = (max(0, x1 - 26), min(width, x2 + 26))
        ylim = (min(height, y2 + 22), max(0, y1 - 22))
        row_axes[0].imshow(rgb, extent=extent)
        row_axes[1].imshow(rgb, extent=extent)
        activity = row_axes[2].imshow(counts, cmap='gray', vmin=0, vmax=DISPLAY_MAX_COUNT, extent=extent)
        fig.colorbar(activity, ax=row_axes[2], shrink=.73, label='Événements par pixel')
        for axis in row_axes:
            draw_boxes(axis, sample['boxes'], '#6fea58')
            draw_boxes(axis, [box], '#ff8e35')
            axis.set_axis_off()
        row_axes[0].set_xlim(0, width)
        row_axes[0].set_ylim(height, 0)
        for axis in row_axes[1:]:
            axis.set_xlim(*xlim)
            axis.set_ylim(*ylim)
        row_axes[0].set_title(f'RGB MOD · annotation {annotation_index:06d}\n{len(sample["boxes"])} boîte(s) GT')
        row_axes[1].set_title(f'{context}\nFaux positif vis-à-vis du GT · score {score:.3f}')
        row_axes[2].set_title(f'Comptes rectifiés positifs + négatifs · 10 ms\nFin de fenêtre {row["t_end_us"]} µs')
        reports.append({'annotation_index': annotation_index, 'prediction_index_zero_based': prediction_index,
                        'rgb_filename': Path(row['rgb_path']).name, 'visual_context': context,
                        'start_us': row['t_end_us'] - WINDOW_US, 'end_us': row['t_end_us'],
                        'proposal_xyxy': box, 'score': score, 'gt_xyxy': sample['boxes'],
                        'matches_gt_at_iou_0_50': False})

    fig.suptitle(f'DSEC-MOD réel · validation {SEQUENCE} · baseline de régions actives\n'
                 'GT en vert · faux positif en orange · seuil de score 0,90 · IoU ≥ 0,50 pour une correspondance',
                 fontsize=14)
    figure = root / 'results/figures/phase4_baseline_false_positives.png'
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=135)
    plt.close(fig)
    report = {
        'source_status': 'DSEC_MOD_REAL_VERIFIED_VALIDATION', 'sequence': SEQUENCE, 'split': 'validation',
        'manifest_sha256': manifest['manifest_sha256'], 'predictions_sha256': sha256(raw).hexdigest(),
        'coordinate_frame': 'event_left_rectified', 'window_us': WINDOW_US,
        'parameters': {'min_count': MIN_COUNT, 'min_area': MIN_AREA, 'morph_kernel': MORPH_KERNEL,
                       'score_threshold': SCORE_THRESHOLD, 'iou_threshold': IOU_THRESHOLD},
        'display_max_count': DISPLAY_MAX_COUNT, 'figure': figure.relative_to(root).as_posix(),
        'selection': 'Two manually reviewed proposals above the operating score threshold without a GT match at IoU 0.50.',
        'interpretation_scope': 'RGB visual context and GT matching only. Cause of event activity is unmeasured.',
        'examples': reports,
    }
    destination = root / 'results/reports/phase4_baseline_false_positives.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {figure} and {destination}')


if __name__ == '__main__':
    main()
