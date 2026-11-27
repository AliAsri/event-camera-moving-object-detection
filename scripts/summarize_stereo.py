"""Generate the technical result tables from measured CSV/JSON artifacts."""

import csv
import json
from pathlib import Path


def number(value, digits=3):
    return f'{float(value):.{digits}f}' if value not in ('', None) else 'non défini'


def main():
    root = Path(__file__).resolve().parents[1]
    with (root/'results/metrics/phase3_sequence_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    epipolar = json.loads((root/'results/reports/phase3_epipolar_checks.json').read_text(encoding='utf-8'))['measurement']
    meta = json.loads((root/'results/reports/phase3_metadata.json').read_text(encoding='utf-8'))
    lines = ['# Phase 3 — résultats générés', '',
             'Origine : `DSEC_OFFICIAL_REAL_DATA`, séquence `zurich_city_04_e`. Une ligne par fenêtre ; paramètres fixés avant calcul. Erreurs calculées sur l’intersection GT/prédiction valide et agrégées par pixel.', '',
             '## Disparité', '',
             '| Fenêtre (ms) | Cartes | MAE (px) | RMSE (px) | 1PE (%) | 2PE (%) | 3PE (%) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [number(float(row['window_us'])/1000,0),row['evaluated_frames']]+[number(row[key]) for key in ['mae_px','rmse_px','1pe_pct','2pe_pct','3pe_pct']]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['', '1PE/2PE/3PE : pourcentages d’erreurs absolues strictement supérieures à 1/2/3 pixels sur l’intersection valide.', '',
              '## Couverture', '',
              '| Fenêtre (ms) | GT valide / image (%) | SGBM valide / image (%) | Intersection / image (%) | SGBM valide / GT valide (%) |',
              '|---|---:|---:|---:|---:|']
    for row in rows:
        values = [number(float(row['window_us'])/1000,0)]+[number(row[key]) for key in ['gt_valid_pct','pred_valid_pct','intersection_pct','pred_valid_on_gt_pct']]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['', 'Les pixels GT valides sans prédiction valide sont exclus des erreurs et comptabilisés séparément ; ils ne reçoivent pas une erreur nulle.', '',
              '## Profondeur Z', '',
              '| Fenêtre (ms) | MAE (m) | RMSE (m) | Pixels communs valides |',
              '|---|---:|---:|---:|']
    for row in rows:
        values = [number(float(row['window_us'])/1000,0),number(row['depth_mae_m']),number(row['depth_rmse_m']),row['depth_intersection_count']]
        lines.append('| '+' | '.join(values)+' |')
    bounds = meta['depth_tertile_boundaries_m']
    lines += ['', 'Référence Z dérivée du GT de disparité avec le même Q événementiel ; aucune référence profondeur indépendante.', '',
              f"Tertiles de profondeur GT : {number(bounds[0])} et {number(bounds[1])} m. Résultats par tranche dans `../metrics/phase3_depth_bins.csv`.", '',
              '## Contrôle épipolaire descriptif', '',
              '| Associations | Nombre | Médiane absolue Δy (px) | p95 absolu Δy (px) | Maximum absolu Δy (px) |',
              '|---|---:|---:|---:|---:|']
    for label,count,summary in [('Ratio SIFT mutuel, brut',epipolar['match_count'],epipolar['summary']),
                                ('Consensus F générale RANSAC',epipolar['fundamental_consensus']['inlier_count'],epipolar['fundamental_consensus']['inlier_summary'])]:
        values = [label,str(count)]+[number(summary[key]) for key in ['median_abs_dy_px','p95_abs_dy_px','max_abs_dy_px']]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['', 'Le consensus utilise une F générale, sans contrainte horizontale ni filtre direct sur Δy. Tolérance d’association RANSAC : 2 px, pas un seuil de réussite de calibration. Des associations erronées peuvent rester. Aucun verdict de performance ou de calibration générale.', '',
              'Sources : `../metrics/phase3_sequence_metrics.csv`, `phase3_metadata.json`, `phase3_epipolar_checks.json`. Tableaux générés par `scripts/summarize_stereo.py`.', '']
    destination = root/'results/reports/phase3_results_table.md'
    destination.write_text('\n'.join(lines),encoding='utf-8')
    print(destination)


if __name__=='__main__':
    main()
