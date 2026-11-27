"""Verify MOD/DSEC RGB index correspondence on three anchors per sequence."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from pfe_events.mod_alignment import compare_rgb_pair, sift_features

    cv2.setNumThreads(1)
    config = json.loads((root/'configs/mod_alignment.json').read_text())
    inventory = json.loads((root/'results/reports/dsec_mod_local_inventory.json').read_text())
    records = []
    for item in inventory['sequences']:
        sequence = item['sequence']
        folder = root/'data/DSEC/alignment_reference'/sequence
        reference = json.loads((root/f'results/reports/dsec_rgb_reference_{sequence}.json').read_text())
        timestamps = np.loadtxt(folder/'timestamps.txt', dtype=np.int64, ndmin=1)
        calibration = yaml.safe_load((folder/'cam_to_cam.yaml').read_text())
        anchors = [1, (item['annotations']+1)//2, item['annotations']]
        source_cache = {}
        checks = []
        for anchor in anchors:
            target = cv2.imread(str(Path(item['path'])/'rgb_calib'/f'{anchor:06d}.png'))
            target_features = sift_features(target)
            candidates = []
            for index in [anchor+delta for delta in config['neighbour_image_indices']]:
                if index not in source_cache:
                    original = cv2.imread(str(folder/'images_left'/f'{index:06d}.png'))
                    source_cache[index] = original, sift_features(original, half_resolution=True)
                original, original_features = source_cache[index]
                comparison = compare_rgb_pair(original, target, calibration, original_features, target_features)
                candidates.append({'original_index': index, **comparison})
            ordered = sorted(candidates, key=lambda row: row['photometric_rmse_u8'])
            winner, next_best = ordered[:2]
            ratio = winner['photometric_rmse_u8']/next_best['photometric_rmse_u8']
            temporal = (winner['original_index'] == anchor
                        and winner['homography_inliers'] >= config['minimum_inliers']
                        and winner['inlier_fraction'] >= config['minimum_inlier_fraction']
                        and winner['fitted_median_error_px'] <= config['maximum_fitted_median_error_px']
                        and ratio <= config['maximum_best_to_next_rmse_ratio'])
            coordinates = (winner['calibrated_rectified_median_error_px'] <= config['maximum_calibrated_rectified_median_error_px']
                           and winner['calibrated_raw_median_error_px']-winner['calibrated_rectified_median_error_px']
                           >= config['minimum_raw_minus_rectified_median_error_px'])
            checks.append({'mod_index': anchor, 'best_original_index': winner['original_index'],
                           'best_to_next_rmse_ratio': ratio, 'temporal_verified': bool(temporal),
                           'coordinates_verified': bool(coordinates), 'candidates': candidates})
        count_ok = len(timestamps) == reference['archive_directory_image_count'] == item['annotations']+2
        verified = count_ok and all(check['temporal_verified'] and check['coordinates_verified'] for check in checks)
        row = {'sequence': sequence, 'mod_annotation_count': item['annotations'], 'original_image_count': len(timestamps),
               'count_relation_N_minus_2': count_ok, 'index_rule': 'original_image_index = mod_annotation_index',
               'temporal_scope': 'Empirical first/middle/last image anchors and complete consecutive filename/count check; not a per-image pixel comparison.',
               'coordinates': 'event_left_rectified_camRect0', 'anchors': checks, 'verified': bool(verified)}
        records.append(row)
        print(json.dumps({'sequence': sequence, 'verified': bool(verified),
                          'anchors': [{'mod': check['mod_index'], 'best': check['best_original_index'],
                                       'ratio': round(check['best_to_next_rmse_ratio'], 4),
                                       'temporal': check['temporal_verified'], 'coordinates': check['coordinates_verified']}
                                      for check in checks]}), flush=True)
    report = {'source_status': 'REAL_MOD_RGB_VS_OFFICIAL_DSEC_RGB_REGISTRATION',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol': config,
              'sequence_checks': records, 'all_sequences_verified': all(row['verified'] for row in records),
              'test_data_use': 'Image index/coordinate integrity only; no detection tuning, prediction metrics or model training.',
              'limitations': ['No author-supplied MOD timestamp file found; image-content correspondence is the recorded evidence.',
                              'The RGB warp identifies the annotation image frame; it does not remove physical RGB/event parallax.',
                              'Checks cover three anchors per sequence, with consecutive filenames and matching counts over the full sequence.'],
              'optimizer_updates': 0, 'backward_calls': 0}
    path = root/'results/reports/dsec_mod_temporal_alignment.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if not report['all_sequences_verified']:
        raise SystemExit('Some image registration checks failed; no complete manifest can be marked verified.')


if __name__ == '__main__':
    main()
