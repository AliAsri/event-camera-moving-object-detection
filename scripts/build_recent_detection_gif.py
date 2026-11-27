"""Render real official-test predictions as a GIF, without inference or tuning."""

import csv
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pfe_events.detection_data import make_target
from pfe_events.detection_metrics import match_boxes
from pfe_events.mod_data import _manifest_split, _rectified_window, load_mod_boxes
from pfe_events.representations import event_frame


COLORS = {'bg': '#0c1220', 'panel': '#060a12', 'text': '#eef3fa', 'muted': '#9dacc1',
          'line': '#29374d', 'gt': '#3be095', 'prediction': '#ffba55', 'accent': '#72c7ff'}
WIDTH, HEIGHT = 1340, 788
LEFT, RIGHT, PANEL_Y = 20, 680, 182
CLIP_LENGTH = 30


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def font(size, bold=False):
    paths = [Path('C:/Windows/Fonts') / ('segoeuib.ttf' if bold else 'segoeui.ttf'),
             Path('/usr/share/fonts/truetype/dejavu') / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    return next((ImageFont.truetype(str(path), size) for path in paths if path.is_file()),
                ImageFont.load_default(size=size))


def event_rgb(frame):
    """Apply a fixed square-root display gamma, preserving model input values."""
    positive, negative = np.sqrt(frame[0]), np.sqrt(frame[1])
    background = np.array([6, 10, 18], dtype=np.float32)
    colors = (background + positive[..., None] * np.array([234, 66, 83])
              + negative[..., None] * np.array([30, 150, 234]))
    return np.clip(colors, 0, 255).astype(np.uint8)


def gif_palette():
    """Use one palette for all frames to keep the event and UI colors stable."""
    from PIL import ImageColor
    colors = [ImageColor.getrgb(value) for value in COLORS.values()]
    for positive in np.sqrt(np.arange(13) / 12):
        for negative in np.sqrt(np.arange(13) / 12):
            colors.append(tuple(np.clip(np.array([6, 10, 18]) + positive * np.array([234, 66, 83])
                                        + negative * np.array([30, 150, 234]), 0, 255).astype(int)))
    colors.extend((v, v, v) for v in range(0, 256, 8))
    colors = list(dict.fromkeys(colors))
    colors.extend([(0, 0, 0)] * (256 - len(colors)))
    palette = Image.new('P', (1, 1))
    palette.putpalette([int(channel) for color in colors[:256] for channel in color])
    return palette


def draw_boxes(draw, boxes, x_origin, color, scores=None):
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = map(float, box)
        edges = (x_origin + min(639, max(0, x1)), PANEL_Y + min(479, max(0, y1)),
                 x_origin + min(639, max(0, x2)), PANEL_Y + min(479, max(0, y2)))
        draw.rectangle(edges, outline=color, width=2)
        if scores is not None:
            label = f'{scores[index]:.2f}'
            small = font(14, bold=True)
            bounds = draw.textbbox((0, 0), label, font=small)
            label_width = bounds[2] + 8
            x = min(x_origin + 640 - label_width, max(x_origin, edges[0]))
            y = max(PANEL_Y, edges[1] - 22)
            draw.rectangle((x, y, x + label_width, y + 22), fill=color)
            draw.text((x + 4, y), label, fill=COLORS['bg'], font=small)


def render(row, frame, boxes, predictions, clip_number, frame_number, clip_first_us, global_metrics,
           clip_count, frame_count):
    canvas = Image.new('RGB', (WIDTH, HEIGHT), COLORS['bg'])
    image = Image.fromarray(event_rgb(frame))
    canvas.paste(image, (LEFT, PANEL_Y))
    canvas.paste(image, (RIGHT, PANEL_Y))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), 'Détection d’objets mobiles · résultats récents', font=font(30, True), fill=COLORS['text'])
    draw.text((20, 57), 'Faster R-CNN MobileNetV3-FPN · époque 5 · LR 0,001 · seuil 0,50',
              font=font(20), fill=COLORS['muted'])
    draw.rounded_rectangle((1132, 18, 1320, 53), radius=8, fill=COLORS['line'])
    draw.text((1145, 21), 'TEST OFFICIEL', font=font(18, True), fill=COLORS['accent'])
    relative = (row['t_end_us'] - clip_first_us) / 1e6
    draw.text((20, 96), f"{row['sequence']}  ·  extrait {clip_number}/{clip_count}  ·  image {row['annotation_index']:06d}  ·  t = +{relative:.3f} s",
              font=font(20, True), fill=COLORS['text'])
    draw.text((20, 126), f"Fenêtre d’événements : 10 ms  ·  horodatage global : {row['t_end_us']} µs",
              font=font(16), fill=COLORS['muted'])
    draw.text((LEFT, 151), 'Annotations de référence (GT)', font=font(21, True), fill=COLORS['gt'])
    draw.text((RIGHT, 151), 'Prédictions du modèle · score ≥ 0,50', font=font(21, True), fill=COLORS['prediction'])
    draw_boxes(draw, boxes, LEFT, COLORS['gt'])
    draw_boxes(draw, predictions['boxes'], RIGHT, COLORS['prediction'], predictions['scores'])
    for x in (LEFT, RIGHT):
        draw.rectangle((x - 1, PANEL_Y - 1, x + 640, PANEL_Y + 480), outline=COLORS['line'])
    stats = match_boxes(predictions['boxes'], boxes, .5)
    draw.text((LEFT, 671), f"GT : {len(boxes)} objets annotés", font=font(18), fill=COLORS['gt'])
    draw.text((RIGHT, 671), f"{len(predictions['boxes'])} prédictions · TP {stats['TP']} · FP {stats['FP']} · FN {stats['FN']}",
              font=font(18), fill=COLORS['prediction'])
    draw.line((20, 705, 1320, 705), fill=COLORS['line'], width=1)
    numbers = '   ·   '.join(f'{label} {100 * global_metrics[key]:.2f} %'.replace('.', ',') for key, label in
                            (('AP50', 'AP50'), ('precision', 'Précision'), ('recall', 'Rappel'), ('F1', 'F1')))
    draw.text((20, 714), 'Test complet · 2 819 images : ' + numbers, font=font(18, True), fill=COLORS['text'])
    draw.text((20, 750), 'Événements : rouge + / bleu −  ·  lecture ralentie ×2  ·  aucune mesure de FPS du modèle',
              font=font(17), fill=COLORS['muted'])
    draw.rectangle((20, 782, 1320, 786), fill=COLORS['line'])
    draw.rectangle((20, 782, 20 + round(1300 * frame_number / frame_count), 786), fill=COLORS['accent'])
    return canvas, stats


def main():
    config_path = ROOT / 'configs/phase4_final_evaluation.json'
    config = json.loads(config_path.read_bytes())
    verification = json.loads((ROOT / 'results/reports/phase4_final_results_verification.json').read_bytes())
    archive_path = ROOT / 'data/derived/phase4_final_evaluation/source_export.zip'
    if file_hash(archive_path) != verification['sources'][0]['sha256']:
        raise ValueError('The prediction archive differs from the verified official-test export.')
    if file_hash(config_path) != verification['frozen_config_sha256']:
        raise ValueError('The frozen evaluation configuration changed.')
    member = 'final_detection_evaluation/fasterrcnn_mobilenet_v3_large_fpn_predictions.json'
    with zipfile.ZipFile(archive_path) as archive:
        raw = archive.read(member)
        expected = next(item['sha256'] for item in verification['artifacts'] if item['member'] == member)
        if sha256(raw).hexdigest() != expected:
            raise ValueError('The selected predictions differ from the verified member.')
        cached = json.loads(raw)
        final_report = json.loads(archive.read('final_detection_evaluation/final_evaluation.json'))
    descriptor = next(item for item in config['detectors'] if item['model'] == 'fasterrcnn_mobilenet_v3_large_fpn')
    threshold = descriptor['score_threshold']
    if threshold != .5:
        raise ValueError('This rendering is defined for the frozen threshold 0.5.')
    rows, provenance = _manifest_split(ROOT / config['manifest'], 'test', require_rgb=False)
    identity = lambda item: (item['sequence'], item['annotation_index'], item['t_end_us'])
    cache = {identity(sample): (sample, prediction) for sample, prediction in
             zip(cached['samples'], cached['predictions'], strict=True)}
    global_metrics = next(item for item in final_report['metrics']
                          if item['method'] == descriptor['model'] and item['sequence'] == 'ALL')
    frames, records, previews, clips = [], [], [], []
    palette = gif_palette()
    sequences = sorted(config['test_sequences'])
    expected_frames = CLIP_LENGTH * len(sequences)
    for clip_number, sequence in enumerate(sequences, start=1):
        sequence_rows = [row for row in rows if row['sequence'] == sequence]
        begin = (len(sequence_rows) - CLIP_LENGTH) // 2
        selected = sequence_rows[begin:begin + CLIP_LENGTH]
        clips.append({'sequence': sequence, 'first_annotation': selected[0]['annotation_index'],
                      'last_annotation': selected[-1]['annotation_index'], 'frames': len(selected),
                      'first_t_end_us': selected[0]['t_end_us'], 'last_t_end_us': selected[-1]['t_end_us']})
        for position, row in enumerate(selected):
            sample, prediction = cache[identity(row)]
            target = make_target(load_mod_boxes(row['annotation_path']))
            if sample['boxes'] != target['boxes'].tolist() or sample['labels'] != target['labels'].tolist():
                raise ValueError('Cached GT differs from the local annotation.')
            boxes = np.asarray(prediction['boxes'], dtype=np.float32).reshape(-1, 4)
            scores = np.asarray(prediction['scores'], dtype=np.float32)
            keep = (scores >= threshold) & np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
            events, stats = _rectified_window(row, config['event_representation']['window_us'])
            frame = event_frame(events, row['t_end_us'], c_max=12, tau_us=10000)
            canvas, matching = render(row, frame, target['boxes'].numpy(),
                {'boxes': boxes[keep], 'scores': scores[keep]}, clip_number, len(frames) + 1,
                selected[0]['t_end_us'], global_metrics, len(sequences), expected_frames)
            if position in (0, CLIP_LENGTH // 2):
                previews.append(canvas.copy())
            frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))
            records.append({'frame': len(frames), 'sequence': sequence, 'annotation_index': row['annotation_index'],
                            't_end_us': row['t_end_us'], 'window_us': 10000,
                            'events_raw': stats['input_count'], 'events_rectified': stats['kept_count'],
                            'gt_count': len(target['boxes']), 'prediction_count': int(keep.sum()),
                            **{key: matching[key] for key in ('TP', 'FP', 'FN')}})
        print(f'Rendered {sequence}: {len(selected)} real frames', flush=True)
    output = ROOT / 'results/figures/demo_fasterrcnn_test_recent.gif'
    durations = [100] * len(frames)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False, disposal=2)
    previews[-1].save(ROOT / 'results/figures/demo_fasterrcnn_test_recent_preview.png')
    sheet = Image.new('RGB', (WIDTH, (HEIGHT // 2) * len(sequences)), COLORS['bg'])
    for index, preview in enumerate(previews):
        sheet.paste(preview.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.LANCZOS),
                    ((index % 2) * WIDTH // 2, (index // 2) * HEIGHT // 2))
    sheet.save(ROOT / 'results/figures/demo_fasterrcnn_test_recent_contact.png')
    report_dir = ROOT / 'results/reports'
    csv_path = report_dir / 'demo_fasterrcnn_test_recent_frames.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {'status': 'COMPLETE', 'source_status': 'REAL_OFFICIAL_TEST_PREDICTIONS_REPLAY',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'clips': clips,
        'selection_rule': 'All five frozen test sequences alphabetically; 30 consecutive central annotations each; no score-based selection',
        'config_sha256': file_hash(config_path), 'source_archive_sha256': file_hash(archive_path),
        'prediction_member_sha256': expected, 'manifest': provenance,
        'checkpoint': descriptor, 'image_size': [HEIGHT, WIDTH], 'frame_count': len(frames),
        'display_frame_duration_ms': 100, 'display_total_ms': sum(durations),
        'display_scope': 'Approximate half-speed replay of 20Hz annotation times; not model inference speed or tracking',
        'event_representation': config['event_representation'],
        'visualization': 'Same real event display in both panels; fixed sqrt gamma on normalized positive/negative counts. Visualization only; model tensors unchanged. GT green; predictions orange.',
        'ground_truth_checked_against_local_annotations': True, 'seed': config['seed'],
        'global_metrics_source': 'results/metrics/final_detection_evaluation/metrics.csv; full test, not clip scores',
        'optimizer_updates': 0, 'inference_calls': 0, 'new_threshold_selection': False,
        'script_sha256': file_hash(__file__), 'versions': {'numpy': np.__version__, 'Pillow': pillow_version},
        'gif': {'path': output.relative_to(ROOT).as_posix(), 'bytes': output.stat().st_size, 'sha256': file_hash(output)},
        'frames_csv_sha256': file_hash(csv_path), 'git_hash': 'not_available'}
    (report_dir / 'demo_fasterrcnn_test_recent.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    with Image.open(output) as check:
        if check.n_frames != expected_frames or check.size != (WIDTH, HEIGHT):
            raise ValueError('The saved GIF frame count or image size is incorrect.')
        actual_duration = 0
        for index in range(check.n_frames):
            check.seek(index)
            actual_duration += check.info['duration']
        if actual_duration != expected_frames * 100:
            raise ValueError('The saved GIF duration differs from the documented replay.')
    print(json.dumps({'status': 'COMPLETE', 'gif': str(output), 'frames': len(frames),
                      'duration_ms': actual_duration, 'bytes': output.stat().st_size}), flush=True)


if __name__ == '__main__':
    main()
