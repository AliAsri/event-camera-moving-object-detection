"""Compare opt-in reader caching on validation inputs, without model execution."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pfe_events.io import DsecReaderCache, load_rectify_map, read_dsec_window
from pfe_events.mod_data import _manifest_split
from pfe_events.rectification import rectify_events
from pfe_events.representations import event_frame


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def timed(function):
    start = perf_counter_ns()
    result = function()
    return result, (perf_counter_ns() - start) / 1e6


def measure(row, representation, reader):
    start = perf_counter_ns()
    end, width = row['t_end_us'], representation['window_us']
    raw, read_ms = timed(lambda: read_dsec_window(row['event_path'], end-width, end)
                        if reader is None else reader.read_window(row['event_path'], end-width, end))
    mapping, map_ms = timed(lambda: load_rectify_map(row['rectify_map_path'])
                           if reader is None else reader.load_map(row['rectify_map_path']))
    (events, stats), rectification_ms = timed(lambda: rectify_events(raw, mapping))
    frame, representation_ms = timed(lambda: event_frame(
        events, end, c_max=representation['c_max'], tau_us=representation['tau_us']))
    duration = (perf_counter_ns() - start) / 1e6
    return (raw, events, frame, stats), {
        'read_slice_ms': read_ms, 'map_io_ms': map_ms,
        'rectification_ms': rectification_ms, 'representation_ms': representation_ms,
        'total_preprocessing_ms': duration, 'raw_event_count': len(raw['t']),
        'rectified_event_count': len(events['t']),
    }


def verify_equal(plain, cached):
    for left, right in zip(plain[:2], cached[:2]):
        if left.keys() != right.keys():
            raise ValueError('Reader outputs have different fields')
        for key in left:
            if left[key].dtype != right[key].dtype or not np.array_equal(left[key], right[key]):
                raise ValueError(f'Cached output differs: {key}')
    if plain[3] != cached[3] or not np.array_equal(plain[2], cached[2]):
        raise ValueError('Rectification or representation differs')


def run(args):
    if args.sample_count < 1 or args.repeats < 1:
        raise ValueError('sample_count and repeats must be positive')
    config_path = ROOT / 'configs/phase4_final_evaluation.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    rows, provenance = _manifest_split(args.manifest, 'validation', require_rgb=False)
    if (len(rows) != 937 or {row['sequence'] for row in rows} != {'zurich_city_00_a'}
            or provenance['manifest_sha256'] != config['source_manifest_sha256']):
        raise ValueError('Use the original frozen validation manifest')
    if args.sample_count > len(rows):
        raise ValueError('sample_count exceeds validation size')
    indices = np.linspace(0, len(rows)-1, args.sample_count, dtype=int)
    selected = [rows[int(index)] for index in indices]
    # Every output belongs to this new run; an existing directory is never replaced.
    args.output.mkdir(parents=True, exist_ok=False)
    representation = config['event_representation']
    rng = np.random.default_rng(42)
    orders = [np.arange(len(selected))] + [rng.permutation(len(selected)) for _ in range(args.repeats)]
    records, equal_pairs = [], 0
    with DsecReaderCache(2, 2) as reader:
        for cycle, order in enumerate(orders):
            phase = ('first_pass_initially_empty_application_cache' if cycle == 0
                     else 'repeated_passes_application_cache_populated')
            for position, index in enumerate(order):
                row = selected[int(index)]
                # Counterbalance request order. No OS cache flushing is claimed.
                modes = ('reopened', 'cached') if (cycle + position) % 2 == 0 else ('cached', 'reopened')
                outputs = {}
                for mode in modes:
                    output, times = measure(row, representation, reader if mode == 'cached' else None)
                    outputs[mode] = output
                    records.append({'mode': mode, 'phase': phase, 'cycle': cycle,
                                    'sequence': row['sequence'], 'annotation_index': row['annotation_index'],
                                    'window_us': representation['window_us'], **times})
                verify_equal(outputs['reopened'], outputs['cached'])
                equal_pairs += 1
    stages = ('read_slice_ms', 'map_io_ms', 'rectification_ms', 'representation_ms', 'total_preprocessing_ms')
    summary = []
    for phase in sorted({row['phase'] for row in records}):
        for mode in ('reopened', 'cached'):
            group = [row for row in records if row['mode'] == mode and row['phase'] == phase]
            for stage in stages:
                values = np.asarray([row[stage] for row in group])
                if not len(values) or not np.isfinite(values).all() or np.any(values <= 0):
                    raise ValueError('All measured durations must be finite and positive')
                summary.append({'mode': mode, 'phase': phase, 'stage': stage,
                                'median_ms': float(np.median(values)),
                                'p95_ms': float(np.percentile(values,95)), 'request_count': len(group)})
    for name, values in (('requests.csv', records), ('summary.csv', summary)):
        with (args.output/name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    sources = ['scripts/benchmark_cached_event_reader.py','src/pfe_events/io.py',
               'src/pfe_events/mod_data.py','src/pfe_events/rectification.py',
               'src/pfe_events/representations.py','configs/phase4_final_evaluation.json']
    metadata = {
        'status': 'COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_status': 'REAL_DSEC_MOD_VALIDATION_IO_ONLY',
        'scope': 'Local CPU I/O, rectification and representation; no model, training or official-test evaluation.',
        'manifest': provenance, 'source_sha256': {path: digest(ROOT/path) for path in sources},
        'representation': representation, 'sample_count': len(selected), 'repeats_after_first_pass': args.repeats,
        'measured_pairs_with_exact_outputs': equal_pairs, 'measured_requests': len(records),
        'selected_samples': [{'sequence': r['sequence'], 'annotation_index': r['annotation_index'],
                              't_end_us': r['t_end_us']} for r in selected],
        'cache': {'opt_in': True, 'max_event_files': 2, 'max_rectify_maps': 2,
                  'default_dataset_path_unchanged': True, 'inputs_assumed_immutable_during_lifetime': True},
        'measurement_policy': {
            'os_file_cache': 'NOT_CONTROLLED_OR_MEASURED',
            'first_pass': 'Application cache starts empty once; later same-file samples can hit it.',
            'request_order': 'Alternating reopened/cached order by sample and cycle; seeded permutations after first pass.',
            'parity': 'Exact arrays, dtypes, rectification stats and float32 Event Frames compared outside timing.',
            'timed_scope': 'No annotation read, target construction, device transfer, model or postprocessing.',
            'interpretation': 'A separate local CPU preprocessing comparison; no extrapolation to T4 or replacement of historical end-to-end latency.',
        },
        'hardware': {'platform': platform.platform(), 'processor': platform.processor(),
                     'logical_cpus': os.cpu_count(), 'python': platform.python_version()},
        'new_training': False, 'official_test_read': False,
    }
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':metadata['status'],'equal_pairs':equal_pairs,'requests':len(records),
                      'output':str(args.output)},indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/derived/dsec_mod/manifest.json')
    parser.add_argument('--sample-count', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, default=ROOT/'results/metrics/priority_io_cache_20261114')
    run(parser.parse_args())
