"""Extract active-region predictions for the verified DSEC-MOD validation sequence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from pfe_events.detection_baseline import detect_active_regions
from pfe_events.detection_data import make_target
from pfe_events.io import load_rectify_map, read_dsec_window
from pfe_events.mod_data import _manifest_split, load_mod_boxes
from pfe_events.rectification import rectify_events
from pfe_events.representations import event_counts


SEQUENCE = 'zurich_city_00_a'
FRAME_COUNT = 937
WINDOW_US = 10_000
IMAGE_SIZE = (480, 640)
MIN_COUNTS = (3, 5, 8)
MIN_AREAS = (20, 40)


def validation_rows(manifest_path, *, require_rgb=False):
    rows, provenance = _manifest_split(manifest_path, 'validation', require_rgb=require_rgb)
    if len(rows) != FRAME_COUNT or {row['sequence'] for row in rows} != {SEQUENCE}:
        raise ValueError(f'Expected the verified {SEQUENCE} validation split with {FRAME_COUNT} rows.')
    return rows, provenance


def rectified_counts(row, mapping):
    end_us = row['t_end_us']
    events = read_dsec_window(row['event_path'], end_us - WINDOW_US, end_us)
    events, _ = rectify_events(events, mapping, image_size=IMAGE_SIZE)
    return event_counts(events, image_size=IMAGE_SIZE)


def predict_validation(manifest_path):
    rows, provenance = validation_rows(manifest_path)
    mapping_paths = {row['rectify_map_path'] for row in rows}
    if len(mapping_paths) != 1:
        raise ValueError(f'Expected one rectification map for {SEQUENCE}.')
    mapping = load_rectify_map(next(iter(mapping_paths)))
    candidates = [
        {'min_count': count, 'min_area': area, 'morph_kernel': 0, 'predictions': []}
        for count in MIN_COUNTS for area in MIN_AREAS
    ]
    samples = []
    cv2.setNumThreads(1)
    start = perf_counter()
    for position, row in enumerate(rows, start=1):
        counts = rectified_counts(row, mapping)
        for candidate in candidates:
            prediction = detect_active_regions(counts, candidate['min_count'], candidate['min_area'],
                                               candidate['morph_kernel'])
            candidate['predictions'].append({key: value.tolist() for key, value in prediction.items()})
        target = make_target(load_mod_boxes(row['annotation_path']), image_size=IMAGE_SIZE)
        samples.append({
            'sequence': row['sequence'], 'annotation_index': row['annotation_index'], 't_end_us': row['t_end_us'],
            'boxes': target['boxes'].tolist(), 'labels': target['labels'].tolist(),
        })
        if position % 100 == 0 or position == len(rows):
            print(f'{SEQUENCE} validation {position}/{len(rows)}', flush=True)
    return {
        'source_manifest_sha256': provenance['manifest_sha256'], 'sequence': SEQUENCE, 'split': 'validation',
        'source_status': provenance['source_status'], 'window_us': WINDOW_US, 'image_size': list(IMAGE_SIZE),
        'coordinate_frame': 'event_left_rectified', 'sample_order': 'sequence, annotation_index',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'prediction_wall_seconds': perf_counter() - start,
        'versions': {'python': platform.python_version(), 'opencv': cv2.__version__, 'numpy': np.__version__},
        'device': 'cpu', 'opencv_threads': cv2.getNumThreads(), 'candidates': candidates, 'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=PROJECT_ROOT / 'data/derived/dsec_mod/manifest.json')
    parser.add_argument('--output', type=Path,
                        default=PROJECT_ROOT / 'data/derived/phase4_validation/baseline_predictions.json')
    args = parser.parse_args()
    result = predict_validation(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    temporary.replace(args.output)
    print(f'Wrote {len(result["samples"])} samples with {len(result["candidates"])} candidates to {args.output}')


if __name__ == '__main__':
    main()
