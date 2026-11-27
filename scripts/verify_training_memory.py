"""Verify recorded training memory against original exports without loading a model."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    'ssdlite_seed42_lr0p005_trial01': 'outputs-20261110T162440Z-1-001.zip',
    'ssdlite_seed42_lr0p001_trial02': 'ssdlite_seed42_lr0p001_trial02-20261110T180701Z-1-001.zip',
    'fasterrcnn_seed42_lr0p005_trial01': 'fasterrcnn_seed42_lr0p005_trial01-20261112T140600Z-1-001.zip',
    'fasterrcnn_seed42_lr0p001_trial02': 'fasterrcnn_seed42_lr0p001_trial02-20261112T154545Z-1-001.zip',
}
COUNTERS = ('training_peak_gpu_allocated_bytes', 'epoch_peak_gpu_allocated_bytes', 'epoch_peak_gpu_reserved_bytes')


def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def verify(archive_dir):
    config = json.loads((ROOT / 'configs/phase4_final_evaluation.json').read_bytes())
    selected = {row['run']: row for row in config['detectors']}
    evidence = []
    for run, name in ARCHIVES.items():
        path = archive_dir / name
        archive_sha = digest(path)
        if run in selected and archive_sha != selected[run]['archive_sha256']:
            raise ValueError(f'Selected archive hash differs: {run}')
        with ZipFile(path) as archive:
            matches = [member for member in archive.namelist() if member.endswith(f'{run}/epochs.csv')]
            if len(matches) != 1:
                raise ValueError('Expected exactly one epoch log per run')
            prefix = matches[0].rsplit('/', 1)[0]
            raw = archive.read(matches[0])
            metadata_raw = archive.read(f'{prefix}/run_metadata.json')
        directory = ROOT / 'results/metrics' / run
        if raw != (directory / 'epochs.csv').read_bytes() or metadata_raw != (directory / 'run_metadata.json').read_bytes():
            raise ValueError(f'Local epoch log or metadata differs from the original archive: {run}')
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        metadata = json.loads(metadata_raw)
        counters = [tuple(int(row[key]) for key in COUNTERS) for row in rows]
        if (len(rows) != 5 or [int(row['epoch']) for row in rows] != list(range(1, 6))
                or any(not 0 < train <= allocated <= reserved for train, allocated, reserved in counters)):
            raise ValueError(f'Invalid complete epoch memory counters: {run}')
        evidence.append({'run': run, 'selected': run in selected, 'archive': str(path),
                         'archive_sha256': archive_sha, 'epochs_csv_sha256': sha256(raw).hexdigest(),
                         'run_signature': metadata['run_signature'], 'recorded_epochs': len(rows),
                         **{key: max(row[i] for row in counters) for i, key in enumerate(COUNTERS)}})
    duel_path = ROOT / 'results/metrics/phase5_detector_duel.csv'
    with duel_path.open(encoding='utf-8-sig', newline='') as stream:
        duel = list(csv.DictReader(stream))
    for row in duel:
        original = next(item for item in evidence if item['run'] == row['run'])
        for column, counter in zip(('training_peak_allocated_bytes', 'epoch_peak_allocated_bytes',
                                    'epoch_peak_reserved_bytes'), COUNTERS, strict=True):
            if int(row[column]) != original[counter]:
                raise ValueError('Consolidated memory does not equal the recorded maximum')
        if (row['training_peak_status'] != 'MEASURED_PYTORCH_ALLOCATED'
                or row['training_logs_verification'] != 'VERIFIED_SELECTED_ARCHIVE_BYTES'):
            raise ValueError('Consolidated memory status differs')
    return {'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'scope': 'Original epoch counters; no checkpoint deserialization, inference or training',
            'training_scope': 'PyTorch allocated memory peak over completed training epochs, before validation; '
                              'includes resident tensors, not total device/driver usage. Epoch reserved peak includes validation.',
            'runs': evidence, 'consolidated_duel_sha256': digest(duel_path),
            'script_sha256': digest(__file__)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, default=Path.home() / 'Downloads/Compressed')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reports/project_deep_audit_training_memory.json')
    args = parser.parse_args()
    result = verify(args.archive_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'verified_runs': len(result['runs']), 'output': str(args.output)}))
