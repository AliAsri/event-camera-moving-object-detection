"""Compare verified SSDLite/Faster R-CNN predictions on identical real frames."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

from build_recent_detection_gif import COLORS, PANEL_Y, draw_boxes, event_rgb, file_hash, font, gif_palette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pfe_events.detection_data import make_target
from pfe_events.detection_metrics import match_boxes
from pfe_events.mod_data import _manifest_split, _rectified_window, load_mod_boxes
from pfe_events.representations import event_frame


WIDTH, HEIGHT = 2000, 820
POSITIONS = (20, 680, 1340)
METHODS = ('ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')
NAMES = {'ssdlite320': 'SSDLite', 'fasterrcnn_mobilenet_v3_large_fpn': 'Faster R-CNN'}
MODEL_COLORS = {'ssdlite320': COLORS['accent'], 'fasterrcnn_mobilenet_v3_large_fpn': COLORS['prediction']}


def identity(sample):
    return sample['sequence'], int(sample['annotation_index']), int(sample['t_end_us'])


def read_records(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def render(row, frame, target, predictions, thresholds, metrics, clip_number, clip_first_us, position, total):
    canvas = Image.new('RGB', (WIDTH, HEIGHT), COLORS['bg'])
    image = Image.fromarray(event_rgb(frame))
    for x in POSITIONS:
        canvas.paste(image, (x, PANEL_Y))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), 'SSDLite et Faster R-CNN · comparaison sur les mêmes images',
              font=font(32, True), fill=COLORS['text'])
    draw.text((20, 58), 'Annotations réelles et prédictions archivées · cinq séquences du test officiel · aucun nouvel entraînement',
              font=font(21), fill=COLORS['muted'])
    draw.rounded_rectangle((1788, 18, 1980, 55), radius=8, fill=COLORS['line'])
    draw.text((1802, 22), 'TEST OFFICIEL', font=font(18, True), fill=COLORS['accent'])
    relative = (row['t_end_us'] - clip_first_us) / 1e6
    draw.text((20, 98), f"{row['sequence']}  ·  extrait {clip_number}/5  ·  image {row['annotation_index']:06d}  ·  t = +{relative:.3f} s  ·  {row['t_end_us']} µs",
              font=font(21, True), fill=COLORS['text'])
    draw.text((20, 128), 'Fenêtre 10 ms · entrées : SSDLite 320 × 320 / Faster R-CNN 480 × 640 · boîtes restituées en 640 × 480',
              font=font(17), fill=COLORS['muted'])
    draw.text((POSITIONS[0], 152), 'Annotations réelles (GT)', font=font(22, True), fill=COLORS['gt'])
    draw_boxes(draw, target['boxes'], POSITIONS[0], COLORS['gt'])
    draw.text((POSITIONS[0], 672), f"GT : {len(target['boxes'])} objets annotés", font=font(19), fill=COLORS['gt'])
    matching = {}
    for x, method in zip(POSITIONS[1:], METHODS, strict=True):
        prediction = predictions[method]
        color = MODEL_COLORS[method]
        threshold = f'{thresholds[method]:.2f}'.replace('.', ',')
        draw.text((x, 152), f'{NAMES[method]} · score ≥ {threshold}', font=font(22, True), fill=color)
        draw_boxes(draw, prediction['boxes'], x, color)
        stats = match_boxes(prediction['boxes'], target['boxes'], .5)
        matching[method] = {key: stats[key] for key in ('TP', 'FP', 'FN')}
        draw.text((x, 672), f"{len(prediction['boxes'])} prédictions · TP {stats['TP']} · FP {stats['FP']} · FN {stats['FN']}",
                  font=font(19), fill=color)
        record = metrics[method]
        scores = f"AP50 {100 * record['AP50']:.2f} %   ·   F1 {100 * record['F1']:.2f} %".replace('.', ',')
        secondary = f"Précision {100 * record['precision']:.2f} %   ·   Rappel {100 * record['recall']:.2f} %".replace('.', ',')
        draw.text((x, 714), scores, font=font(21, True), fill=color)
        draw.text((x, 745), secondary, font=font(18), fill=COLORS['text'])
    for x in POSITIONS:
        draw.rectangle((x - 1, PANEL_Y - 1, x + 640, PANEL_Y + 480), outline=COLORS['line'])
    draw.line((20, 705, 1980, 705), fill=COLORS['line'])
    draw.text((20, 714), 'Indicateurs : test complet · 2 819 images', font=font(21, True), fill=COLORS['text'])
    draw.text((20, 745), 'GT vert · SSDLite bleu · Faster R-CNN orange', font=font(18), fill=COLORS['muted'])
    draw.text((20, 784), 'Événements : rouge + / bleu −  ·  mêmes horodatages et même affichage  ·  lecture ralentie ×2, sans mesure de FPS du modèle',
              font=font(18), fill=COLORS['muted'])
    draw.rectangle((20, 814, 1980, 818), fill=COLORS['line'])
    draw.rectangle((20, 814, 20 + round(1960 * position / total), 818), fill=COLORS['accent'])
    return canvas, matching


def main():
    verification = json.loads((ROOT / 'results/reports/phase4_final_results_verification.json').read_bytes())
    config_path = ROOT / 'configs/phase4_final_evaluation.json'
    config = json.loads(config_path.read_bytes())
    archive_path = ROOT / 'data/derived/phase4_final_evaluation/source_export.zip'
    source_csv = ROOT / 'results/reports/demo_fasterrcnn_test_recent_frames.csv'
    previous = json.loads((ROOT / 'results/reports/demo_fasterrcnn_test_recent.json').read_bytes())
    if (file_hash(archive_path) != verification['sources'][0]['sha256']
            or file_hash(config_path) != verification['frozen_config_sha256']
            or file_hash(source_csv) != previous['frames_csv_sha256']):
        raise ValueError('The verified export, configuration or previous GIF identities changed.')
    source_records = read_records(source_csv)
    keys = [identity(row) for row in source_records]
    if len(keys) != 150 or len(set(keys)) != 150:
        raise ValueError('Expected exactly the 150 distinct frames of the preceding GIF.')
    rows, provenance = _manifest_split(ROOT / config['manifest'], 'test', require_rgb=False)
    row_lookup = {identity(row): row for row in rows}
    selected = [row_lookup[key] for key in keys]
    if provenance['manifest_sha256'] != config['source_manifest_sha256']:
        raise ValueError('The source manifest differs from the frozen evaluation.')
    descriptors = {item['model']: item for item in config['detectors']}
    thresholds = {method: descriptors[method]['score_threshold'] for method in METHODS}
    caches, member_hashes = {}, {}
    with zipfile.ZipFile(archive_path) as archive:
        report = json.loads(archive.read('final_detection_evaluation/final_evaluation.json'))
        for method in METHODS:
            member = f'final_detection_evaluation/{method}_predictions.json'
            raw = archive.read(member)
            expected = next(item['sha256'] for item in verification['artifacts'] if item['member'] == member)
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f'The verified predictions changed: {method}')
            cached = json.loads(raw)
            if cached['method'] != method or cached['split'] != 'test':
                raise ValueError('Expected the selected model on the official test split.')
            wanted = set(keys)
            caches[method] = {identity(sample): (sample, prediction) for sample, prediction in
                              zip(cached['samples'], cached['predictions'], strict=True)
                              if identity(sample) in wanted}
            if set(caches[method]) != wanted:
                raise ValueError('Both models must cover the same selected frames.')
            member_hashes[method] = expected
            del raw, cached
    metrics = {method: next(record for record in report['metrics']
                           if record['method'] == method and record['sequence'] == 'ALL') for method in METHODS}
    frames, records, previews = [], [], []
    palette = gif_palette()
    sequence_order = list(dict.fromkeys(row['sequence'] for row in selected))
    starts = {sequence: next(row['t_end_us'] for row in selected if row['sequence'] == sequence)
              for sequence in sequence_order}
    for index, row in enumerate(selected):
        target = make_target(load_mod_boxes(row['annotation_path']))
        boxes = target['boxes'].numpy()
        predictions = {}
        for method in METHODS:
            sample, prediction = caches[method][identity(row)]
            if sample['boxes'] != target['boxes'].tolist() or sample['labels'] != target['labels'].tolist():
                raise ValueError('Both cached GT records must match the same local annotation.')
            pred_boxes = np.asarray(prediction['boxes'], dtype=np.float32).reshape(-1, 4)
            pred_scores = np.asarray(prediction['scores'], dtype=np.float32)
            keep = (pred_scores >= thresholds[method]) & np.all(pred_boxes[:, 2:] > pred_boxes[:, :2], axis=1)
            predictions[method] = {'boxes': pred_boxes[keep], 'scores': pred_scores[keep]}
        representation = config['event_representation']
        events, event_stats = _rectified_window(row, representation['window_us'])
        frame = event_frame(events, row['t_end_us'], c_max=representation['c_max'], tau_us=representation['tau_us'])
        canvas, matching = render(row, frame, {'boxes': boxes}, predictions, thresholds, metrics,
            sequence_order.index(row['sequence']) + 1, starts[row['sequence']], index + 1, len(selected))
        if index % 30 == 15:
            previews.append(canvas.copy())
        frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))
        record = {'frame': index + 1, 'sequence': row['sequence'], 'annotation_index': row['annotation_index'],
                  't_end_us': row['t_end_us'], 'window_us': representation['window_us'], 'gt_count': len(boxes),
                  'events_raw': event_stats['input_count'], 'events_rectified': event_stats['kept_count']}
        for method, prefix in zip(METHODS, ('ssdlite', 'fasterrcnn'), strict=True):
            record[prefix + '_prediction_count'] = len(predictions[method]['boxes'])
            record.update({prefix + '_' + key: value for key, value in matching[method].items()})
        records.append(record)
        if (index + 1) % 30 == 0:
            print(f"Rendered {row['sequence']}: same 30 frames for GT and both models", flush=True)
    output = ROOT / 'results/figures/demo_ssdlite_vs_fasterrcnn_test.gif'
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=100,
                   loop=0, optimize=False, disposal=2)
    previews[-1].save(ROOT / 'results/figures/demo_ssdlite_vs_fasterrcnn_test_preview.png')
    sheet = Image.new('RGB', (WIDTH // 2, (HEIGHT // 2) * len(previews)), COLORS['bg'])
    for index, preview in enumerate(previews):
        sheet.paste(preview.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.LANCZOS), (0, index * HEIGHT // 2))
    sheet.save(ROOT / 'results/figures/demo_ssdlite_vs_fasterrcnn_test_contact.png')
    report_dir = ROOT / 'results/reports'
    csv_path = report_dir / 'demo_ssdlite_vs_fasterrcnn_test_frames.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with Image.open(output) as check:
        if check.n_frames != 150 or check.size != (WIDTH, HEIGHT):
            raise ValueError('Invalid comparison GIF size or frame count.')
        duration = 0
        for index in range(check.n_frames):
            check.seek(index)
            check.load()
            duration += check.info['duration']
        if duration != 15000:
            raise ValueError('Invalid comparison GIF playback duration.')
    metadata = {'status': 'COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_status': 'REAL_OFFICIAL_TEST_TWO_DETECTOR_REPLAY', 'source_archive_sha256': file_hash(archive_path),
        'config_sha256': file_hash(config_path), 'prediction_member_sha256': member_hashes,
        'previous_gif_frame_csv': source_csv.relative_to(ROOT).as_posix(),
        'previous_gif_frame_csv_sha256': file_hash(source_csv),
        'same_ordered_identities_as_previous_gif': True, 'gt_equal_between_models_and_local_annotations': True,
        'panels': ['Ground truth green', 'SSDLite blue', 'Faster R-CNN orange'],
        'selected_checkpoints': [descriptors[method] for method in METHODS], 'score_thresholds': thresholds,
        'selection': previous['selection_rule'], 'clips': previous['clips'], 'manifest': provenance,
        'representation': config['event_representation'], 'frame_count': 150, 'display_total_ms': duration,
        'display_frame_ms': 100, 'playback_scope': 'Approximate half-speed replay; not inference FPS or tracking',
        'display': 'Identical native 640x480 event images, fixed count gamma and palette, same source timestamps; input resize differs by architecture and is labeled. Per-box score labels omitted equally for both models to avoid overlap; frozen thresholds remain visible.',
        'metrics_scope': 'Full 2819-image test metrics, not clip metrics; frame counts use frozen IoU-greedy matching at 0.5',
        'inference_calls': 0, 'optimizer_updates': 0, 'new_threshold_selection': False,
        'script_sha256': file_hash(__file__), 'shared_render_helper_sha256': file_hash(ROOT / 'scripts/build_recent_detection_gif.py'),
        'gif': {'path': output.relative_to(ROOT).as_posix(), 'bytes': output.stat().st_size, 'sha256': file_hash(output),
                'width': WIDTH, 'height': HEIGHT}, 'frames_csv_sha256': file_hash(csv_path),
        'versions': {'numpy': np.__version__, 'Pillow': pillow_version}, 'git_hash': 'not_available'}
    (report_dir / 'demo_ssdlite_vs_fasterrcnn_test.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'COMPLETE', 'frames': len(frames), 'duration_ms': duration,
                      'gif': str(output), 'bytes': output.stat().st_size}), flush=True)


if __name__ == '__main__':
    main()
