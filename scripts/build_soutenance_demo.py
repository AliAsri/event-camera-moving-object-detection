"""Compose a jury-facing technical replay from verified results; never run a model."""

import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SIZE = (1920, 1080)
FPS = 10
BG, PANEL, WHITE, MUTED, LINE = '#091322', '#132238', '#F3F7FD', '#B5C5DA', '#2D425D'
BLUE, ORANGE, GREEN, CYAN = '#75C7FF', '#FFBF64', '#57E3AA', '#9DD9DE'
SCENES = (
    ('Deux expériences indépendantes', 7), ('Représentation événementielle', 8),
    ('Comparaison sur le test officiel', 15), ('Résultats de détection', 11),
    ('Latence mesurée sur Tesla T4', 10), ('Exemple stéréo réel', 15),
    ('Mesures stéréo et couverture', 9), ('Diagnostic des petits objets', 9),
    ('Protocole et traçabilité', 9),
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=24)
def font(size, bold=False):
    paths = [Path('C:/Windows/Fonts') / ('segoeuib.ttf' if bold else 'segoeui.ttf'),
             Path('/usr/share/fonts/truetype/dejavu') / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in paths:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def text(image, xy, value, size=30, color=WHITE, bold=False, max_width=None):
    draw = ImageDraw.Draw(image)
    face = font(size, bold)
    lines = []
    for paragraph in str(value).split('\n'):
        line = ''
        for word in paragraph.split(' '):
            proposed = (line + ' ' + word).strip()
            if max_width and draw.textlength(proposed, font=face) > max_width and line:
                lines.append(line)
                line = word
            else:
                line = proposed
        lines.append(line)
    for i, line in enumerate(lines):
        draw.text((xy[0], xy[1] + i * round(size * 1.4)), line, font=face, fill=color)


def panel(image, box, color=PANEL):
    ImageDraw.Draw(image).rounded_rectangle(box, radius=20, fill=color)


def base(index, title, subtitle, footer):
    image = Image.new('RGB', SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 34, 94, 40), fill=BLUE)
    text(image, (110, 22), 'PFE · DÉMONSTRATION TECHNIQUE', 23, MUTED, True)
    text(image, (60, 75), title, 48, WHITE, True)
    text(image, (60, 145), subtitle, 27, MUTED, max_width=1780)
    panel(image, (1740, 20, 1860, 64))
    text(image, (1774, 23), f'{index + 1:02d}/09', 24, BLUE, True)
    draw.line((60, 968, 1860, 968), fill=LINE, width=2)
    text(image, (60, 989), footer, 23, MUTED, max_width=1790)
    return image


def pct(value, digits=2):
    return f'{100 * float(value):.{digits}f}'.replace('.', ',')


def number(value, digits=2):
    return f'{float(value):.{digits}f}'.replace('.', ',')


def intro():
    image = base(0, 'Caméras événementielles', 'Détection 2D d’objets mobiles et estimation de profondeur stéréo',
                 'Résultats réels enregistrés · lecture hors ligne · aucune nouvelle inférence ni entraînement')
    for box, color, heading, lines in (
        ((60, 265, 930, 820), BLUE, '01   DÉTECTION 2D',
         ['DSEC-MOD · événements gauches', 'Régions actives · SSDLite · Faster R-CNN', 'Annotations réelles et test officiel']),
        ((990, 265, 1860, 820), GREEN, '02   STÉRÉO ET PROFONDEUR',
         ['DSEC original · événements gauche/droite', 'Rectification · StereoSGBM · reprojection Q', 'Étude de cas : zurich_city_04_e']),
    ):
        panel(image, box)
        x, y = box[0] + 34, box[1] + 35
        text(image, (x, y), heading, 34, color, True)
        for i, line in enumerate(lines):
            text(image, (x, y + 118 + i * 92), line, 31, max_width=800)
    text(image, (60, 869), 'Deux expériences évaluées séparément', 40, WHITE, True)
    return image


def channels(project):
    with np.load(project / 'data/derived/dsec_mod/checkpoint_examples.npz') as stored:
        frame = stored['frame']
    preparation = json.loads((project / 'results/reports/phase4_real_preparation.json').read_bytes())
    example = preparation['examples'][0]
    if frame.shape != (3, 480, 640) or np.any((frame < 0) | (frame > 1)):
        raise ValueError('Unexpected checkpoint Event Frame')
    image = base(1, 'Des événements aux trois canaux du détecteur',
                 f"Exemple réel de préparation · {example['sequence']} · image {example['annotation_index']} · fenêtre 10 ms",
                 '640 × 480 natif · c_max = 12 fixé sur train · tau = 10 ms · contraste racine carrée pour l’affichage seulement')
    titles = ('Comptes positifs', 'Comptes négatifs', 'Surface temporelle')
    colors = (np.array([255, 90, 110]), np.array([80, 170, 255]), np.array([220, 245, 235]))
    for i, (title, color) in enumerate(zip(titles, colors, strict=True)):
        x = 60 + i * 610
        text(image, (x, 270), f'{i + 1:02d}   {title}', 34, (ORANGE, BLUE, GREEN)[i], True)
        rgb = np.clip(7 + np.sqrt(frame[i])[..., None] * color, 0, 255).astype(np.uint8)
        image.paste(Image.fromarray(rgb).resize((580, 435), Image.Resampling.LANCZOS), (x, 335))
    text(image, (60, 827), 'Même représentation et normalisation pour train / validation / test', 34, WHITE, True)
    text(image, (60, 891), 'Entrée du réseau (hauteur × largeur) : SSDLite 320 × 320 · Faster R-CNN 480 × 640', 29, MUTED)
    return image


def replay(source, row):
    image = base(2, 'Les mêmes images, les mêmes annotations',
                 f"TEST OFFICIEL · {row['sequence']} · image {int(row['annotation_index']):06d} · horodatage {row['t_end_us']} µs",
                 'Prédictions archivées · GT vert / SSDLite bleu / Faster R-CNN orange · lecture ralentie ×2, sans mesure de FPS')
    for i, (label, color, x_source) in enumerate(zip(
            ('Annotations réelles (GT)', 'SSDLite · score ≥ 0,20', 'Faster R-CNN · score ≥ 0,50'),
            (GREEN, BLUE, ORANGE), (20, 680, 1340), strict=True)):
        x = 60 + 610 * i
        text(image, (x, 249), label, 32, color, True)
        crop = source.crop((x_source, 182, x_source + 640, 662))
        image.paste(crop.resize((580, 435), Image.Resampling.LANCZOS), (x, 315))
        if i == 0:
            count = int(row['gt_count'])
            plural = 's' if count != 1 else ''
            label = f'{count} objet{plural} annoté{plural}'
        else:
            prefix = 'ssdlite' if i == 1 else 'fasterrcnn'
            label = f"TP {row[prefix + '_TP']}  ·  FP {row[prefix + '_FP']}  ·  FN {row[prefix + '_FN']}"
        text(image, (x, 785), label, 30, color, True)
    text(image, (60, 868), '150 images : 30 annotations centrales consécutives sur chacune des 5 séquences test', 29, MUTED)
    return image


def detection_table(rows):
    image = base(3, 'Résultats sur le test officiel DSEC-MOD',
                 '2 819 images · 5 séquences · 10 802 objets annotés · appariement un-à-un à IoU ≥ 0,50',
                 'Pourcentages du test complet · seuils choisis sur validation puis figés · une seule seed : 42')
    positions = (90, 810, 1080, 1350, 1620)
    headings = ('Méthode', 'AP50 (%)', 'Précision (%)', 'Rappel (%)', 'F1 (%)')
    for x, heading in zip(positions, headings, strict=True):
        text(image, (x, 290), heading, 29, MUTED, True)
    methods = ('baseline_active_regions', 'ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')
    labels = ('Régions actives', 'SSDLite320', 'Faster R-CNN MobileNetV3-FPN')
    for i, (identifier, label, color) in enumerate(zip(methods, labels, (MUTED, BLUE, ORANGE), strict=True)):
        row = next(item for item in rows if item['method'] == identifier)
        y = 390 + i * 155
        panel(image, (60, y - 14, 1860, y + 108))
        text(image, (90, y + 20), label, 32 if i == 2 else 37, color, True)
        for x, key in zip(positions[1:], ('AP50', 'precision', 'recall', 'F1'), strict=True):
            text(image, (x, y + 20), pct(row[key], 4 if i == 0 else 2), 43, color, True)
    text(image, (60, 886), 'La baseline localise des régions actives ; elle ne compense pas le mouvement de la caméra.', 29, MUTED)
    return image


def latency(rows):
    image = base(4, 'Temps de calcul mesurés sur Tesla T4',
                 'VALIDATION · batch 1 · 30 fenêtres × 3 cycles par modèle · 10 passages de chauffe',
                 'Temps du modèle : transformations et NMS natives incluses · fenêtre d’observation de 10 ms séparée du calcul')
    for x, label in ((680, 'Modèle seul'), (1240, 'Pipeline complet mesuré')):
        text(image, (x, 275), label, 33, MUTED, True)
    for i, identifier in enumerate(('ssdlite320', 'fasterrcnn_mobilenet_v3_large_fpn')):
        row = next(item for item in rows if item['method'] == identifier)
        y, color = 385 + i * 210, (BLUE, ORANGE)[i]
        panel(image, (60, y - 20, 1860, y + 155))
        text(image, (90, y + 36), ('SSDLite', 'Faster R-CNN')[i], 42, color, True)
        text(image, (680, y + 22), number(row['gpu_model_median_ms']) + ' ms', 62, color, True)
        text(image, (1240, y + 22), number(row['gpu_latency_median_ms']) + ' ms', 62, color, True)
        text(image, (1240, y + 108), 'p95 : ' + number(row['gpu_latency_p95_ms']) + ' ms', 28, MUTED)
    text(image, (60, 868), 'Médianes de requêtes individuelles · mesures hors installation, chargement des poids et évaluation GT', 28, MUTED)
    return image


def color_map(values, valid, maximum, name='turbo'):
    scaled = np.clip(np.nan_to_num(values, nan=0, posinf=maximum, neginf=0) / maximum, 0, 1)
    rgb = matplotlib.colormaps[name](scaled, bytes=True)[..., :3]
    rgb[~valid] = 0
    return Image.fromarray(rgb)


def stereo_example(project):
    with np.load(project / 'data/derived/zurich_city_04_e/phase3/preview_50ms.npz') as stored:
        data = {key: stored[key] for key in stored.files}
    image = base(5, 'Stéréo : un instant réel, deux vues rectifiées',
                 f"DSEC · zurich_city_04_e · fenêtre 50 ms · exemple fixe à {int(data['end_us'])} µs",
                 'Noir = invalide · affichage disparité 0–128 px / profondeur 0–100 m, saturé seulement pour l’affichage')
    panels = [
        ('Événements gauches', Image.fromarray(data['left_u8']).convert('RGB'), MUTED),
        ('Événements droits', Image.fromarray(data['right_u8']).convert('RGB'), MUTED),
        ('Disparité GT · 0–128 px', color_map(data['gt'], data['gt_valid'], 128), GREEN),
        ('Disparité SGBM · 0–128 px', color_map(data['pred'], data['pred_valid'], 128), BLUE),
        ('Profondeur SGBM · 0–100 m', color_map(data['depth'], data['depth_valid'], 100, 'turbo_r'), ORANGE),
        ('GT valide ∩ SGBM valide', Image.fromarray(np.uint8(data['intersection']) * 255).convert('RGB'), GREEN),
    ]
    for i, (title, view, color) in enumerate(panels):
        x, y = 60 + (i % 3) * 610, 215 + (i // 3) * 380
        text(image, (x, y), title, 28, color, True)
        image.paste(view.resize((440, 330), Image.Resampling.NEAREST), (x, y + 42))
        if i in (2, 3, 4):
            maximum = 100 if i == 4 else 128
            gradient = np.linspace(1, 0, 330)[:, None]
            strip = matplotlib.colormaps['turbo_r' if i == 4 else 'turbo'](gradient, bytes=True)[..., :3]
            image.paste(Image.fromarray(strip).resize((15, 330)), (x + 450, y + 42))
            text(image, (x + 474, y + 41), str(maximum), 20, MUTED)
            text(image, (x + 474, y + 344), '0', 20, MUTED)
    return image


def stereo_metrics(row):
    image = base(6, 'Stéréo : erreurs et couverture mesurées',
                 'DSEC · zurich_city_04_e · 134 timestamps · fenêtre 50 ms · étude de cas sur une séquence train',
                 'MAE sur GT valide ∩ prédiction valide · référence Z dérivée de la disparité GT avec la même matrice Q')
    for x, label, value, color in ((60, 'MAE disparité', number(row['mae_px'], 3) + ' px', BLUE),
                                   (990, 'MAE profondeur', number(row['depth_mae_m'], 3) + ' m', ORANGE)):
        panel(image, (x, 252, x + 870, 489))
        text(image, (x + 35, 278), label, 34, MUTED)
        text(image, (x + 35, 345), value, 70, color, True)
    draw = ImageDraw.Draw(image)
    for i, (label, key, color) in enumerate((('GT valide / image', 'gt_valid_pct', GREEN),
                                            ('SGBM valide / image', 'pred_valid_pct', BLUE),
                                            ('Intersection valide / image', 'intersection_pct', ORANGE))):
        y = 565 + 103 * i
        value = float(row[key])
        text(image, (60, y), label, 31, MUTED)
        draw.rounded_rectangle((650, y + 8, 1680, y + 43), radius=8, fill=PANEL)
        draw.rounded_rectangle((650, y + 8, 650 + 1030 * value / 100, y + 43), radius=8, fill=color)
        text(image, (1730, y - 2), number(value) + ' %', 37, color, True)
    text(image, (60, 892), 'Calibration des caméras événementielles cam0/cam3 · reprojection complète Q (cams_03)', 29, MUTED)
    return image


def rpn(rows):
    image = base(7, 'Diagnostic des petits objets sur la validation',
                 '937 images de validation · 1 506 petits GT, aire ≤ 253 px² · IoU ≥ 0,50',
                 'Couverture indépendante par GT, distincte du rappel un-à-un · ce zéro ne désigne pas le rappel du test officiel')
    labels = [('rpn_final', 'Propositions RPN envoyées aux ROI'),
              ('roi_regressed', 'Boîtes après régression ROI, avant scores'),
              ('roi_operational_pre_nms', 'Boîtes avec score ≥ 0,50, avant NMS')]
    draw = ImageDraw.Draw(image)
    for i, (stage, label) in enumerate(labels):
        item = next(row for row in rows if row['area_bin'] == 'small' and row['stage'] == stage
                    and float(row['iou_threshold']) == .5)
        y, count, color = 300 + i * 180, int(item['covered_gt']), (BLUE, GREEN, ORANGE)[i]
        text(image, (60, y), label, 36, MUTED)
        draw.rounded_rectangle((60, y + 72, 1460, y + 125), radius=9, fill=PANEL)
        if count:
            draw.rounded_rectangle((60, y + 72, 60 + 1400 * count / 1506, y + 125), radius=9, fill=color)
        text(image, (1530, y + 53), f'{count} / 1 506', 49, color, True)
    text(image, (60, 899), 'La régression peut perdre ou corriger des correspondances ; les trois ensembles ne sont pas identiques.', 27, MUTED)
    return image


def closing():
    image = base(8, 'Protocole et traçabilité', 'CSV, figures, paramètres et audits sont réunis dans le dossier de soutenance',
                 'Lecture hors ligne de résultats archivés · aucune intégration détection/profondeur ni mesure de vitesse 3D revendiquée')
    blocks = [
        ('654', 'tests logiciels réussis', BLUE), ('2 819', 'images du test détection', ORANGE),
        ('134', 'timestamps stéréo', GREEN),
    ]
    for i, (value, label, color) in enumerate(blocks):
        x = 60 + 610 * i
        panel(image, (x, 265, x + 580, 565))
        text(image, (x + 32, 308), value, 88, color, True)
        text(image, (x + 32, 450), label, 30, MUTED)
    for y, line in ((635, 'Détection DSEC-MOD et stéréo DSEC évaluées séparément'),
                    (720, 'Une seed · une séquence de validation · limites et couvertures conservées'),
                    (805, 'Architecture et résolution changent ensemble dans le duel des détecteurs')):
        text(image, (60, y), line, 35, WHITE, True)
    return image


def run(args):
    project, output = args.project.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'demo_generale_pfe.mp4'
    if destination.exists() and not args.overwrite:
        raise FileExistsError('The demonstration already exists; use a new output or --overwrite for this media export only')
    paths = {
        'global_metrics': project / 'results/metrics/phase5_detection_global.csv',
        'duel': project / 'results/metrics/phase5_detector_duel.csv',
        'stereo_metrics': project / 'results/metrics/phase5_stereo_sequences.csv',
        'rpn': project / 'results/metrics/phase4_rpn_diagnostic/coverage.csv',
        'checkpoint_arrays': project / 'data/derived/dsec_mod/checkpoint_examples.npz',
        'checkpoint_report': project / 'results/reports/phase4_real_preparation.json',
        'stereo_arrays': project / 'data/derived/zurich_city_04_e/phase3/preview_50ms.npz',
        'gif': project / 'results/figures/demo_ssdlite_vs_fasterrcnn_test.gif',
        'gif_report': project / 'results/reports/demo_ssdlite_vs_fasterrcnn_test.json',
        'frames': project / 'results/reports/demo_ssdlite_vs_fasterrcnn_test_frames.csv',
        'frozen_config': project / 'configs/phase4_final_evaluation.json',
    }
    sources = {key: {'path': path.relative_to(project).as_posix(), 'sha256': digest(path)} for key, path in paths.items()}
    evidence = json.loads(paths['gif_report'].read_bytes())
    if (evidence['status'] != 'COMPLETE' or evidence['gif']['sha256'] != sources['gif']['sha256']
            or evidence['config_sha256'] != sources['frozen_config']['sha256']
            or evidence['frames_csv_sha256'] != sources['frames']['sha256']):
        raise ValueError('The verified detection replay or frozen protocol differs')
    records = read_csv(paths['frames'])
    tests = [row for row in read_csv(paths['global_metrics']) if row['split'] == 'test']
    if (len(records) != 150 or len(tests) != 3 or any(int(row['image_count']) != 2819
            or int(row['TP']) + int(row['FN']) != 10802 for row in tests)):
        raise ValueError('Unexpected complete test/replay counts')
    stereo = next(row for row in read_csv(paths['stereo_metrics']) if int(row['window_us']) == 50000)
    statics = {0: intro(), 1: channels(project), 3: detection_table(tests), 4: latency(read_csv(paths['duel'])),
               5: stereo_example(project), 6: stereo_metrics(stereo), 7: rpn(read_csv(paths['rpn'])), 8: closing()}
    snapshots = output / 'captures'
    snapshots.mkdir(exist_ok=True)
    for index, image in statics.items():
        image.save(snapshots / f'{index + 1:02d}.png')
    statics[0].save(output / 'affiche_demo_generale.png')
    temporary = output / 'demo_generale_pfe.partial.mp4'
    log_path = output / 'encodage_video.log'
    command = [str(args.ffmpeg.resolve()), '-hide_banner', '-loglevel', 'warning', '-y',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(FPS), '-i', 'pipe:0',
               '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-threads', '2',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    brief, brief_durations, sections, count = [], [], [], 0
    total = sum(duration for _, duration in SCENES) * FPS
    with log_path.open('w', encoding='utf-8') as log, Image.open(paths['gif']) as source:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        try:
            elapsed = 0
            for index, (title, duration) in enumerate(SCENES):
                sections.append({'chapter': index + 1, 'title': title, 'start_seconds': elapsed,
                                 'duration_seconds': duration, 'scope': 'archived test replay' if index == 2 else 'technical results view'})
                for offset in range(duration * FPS):
                    if index == 2:
                        source.seek(offset)
                        image = replay(source.convert('RGB'), records[offset])
                        if offset == 50:
                            image.save(snapshots / '03.png')
                    else:
                        image = statics[index].copy()
                    progress = ImageDraw.Draw(image)
                    progress.rectangle((60, 1061, 1860, 1067), fill=LINE)
                    progress.rectangle((60, 1061, 60 + round(1800 * (count + 1) / total), 1067), fill=BLUE)
                    process.stdin.write(image.tobytes())
                    if (index == 2 and offset % 5 == 0) or (index != 2 and offset == 0):
                        thumbnail = image.resize((960, 540), Image.Resampling.LANCZOS)
                        brief.append(thumbnail.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
                        brief_durations.append(500 if index == 2 else 3000)
                    count += 1
                elapsed += duration
                print(f'Chapter {index + 1}/9: {count}/{total} frames', flush=True)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f'Video encoding failed; see {log_path}')
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(destination)
    brief[0].save(output / 'demo_generale_pfe.gif', save_all=True, append_images=brief[1:],
                  duration=brief_durations, loop=0, optimize=False, disposal=2)
    contact = Image.new('RGB', (960 * 3, 540 * 3), BG)
    for index in range(9):
        with Image.open(snapshots / f'{index + 1:02d}.png') as image:
            contact.paste(image.resize((960, 540), Image.Resampling.LANCZOS), ((index % 3) * 960, (index // 3) * 540))
    contact.save(output / 'planche_verification.png')
    for name in ('demo_ssdlite_vs_fasterrcnn_test.gif', 'demo_fasterrcnn_test_recent.gif'):
        shutil.copy2(project / 'results/figures' / name, output / name)
    evidence_path = output / 'demonstration_sources.json'
    record = {'status': 'COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_status': 'REAL_RESULTS_TECHNICAL_REPLAY_NO_INFERENCE', 'sources': sources,
              'duration_seconds': sum(duration for _, duration in SCENES), 'display_fps': FPS,
              'display_fps_scope': 'Encoding/playback cadence, not measured detector throughput',
              'frame_count': count, 'size': SIZE, 'codec': 'H264/libx264 yuv420p', 'audio': False,
              'gif_duration_seconds': sum(brief_durations) / 1000, 'chapters': sections,
              'test_metrics_displayed': tests, 'stereo_metrics_displayed': stereo,
              'stereo_example_scope': 'Single archived timestamp, no temporal animation or object-depth fusion',
              'display_policy': 'Fixed sqrt count display; invalid map pixels black; disparity clipped at128px and depth at100m for visualization only',
              'inference_calls': 0, 'optimizer_updates': 0, 'new_threshold_selection': False,
              'separate_detection_and_stereo_experiments': True,
              'encoder_sha256': digest(args.ffmpeg), 'script_sha256': digest(__file__),
              'outputs': {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                          for path in output.iterdir() if path.is_file() and path != evidence_path}}
    evidence_path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'mp4': str(destination), 'duration_seconds': record['duration_seconds'], 'frames': count}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'DOSSIER_SOUTENANCE_PFE/01_DEMONSTRATION')
    parser.add_argument('--ffmpeg', type=Path, default=ROOT / 'data/derived/demo_encoding_tools/ffmpeg.exe')
    parser.add_argument('--overwrite', action='store_true')
    run(parser.parse_args())
