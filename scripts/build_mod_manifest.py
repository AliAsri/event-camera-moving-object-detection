"""Bind local MOD annotation IDs to verified official global image timestamps."""

import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import hdf5plugin
import h5py
import numpy as np
import yaml


def _sequence_partitions(split_config, sequences):
    """Keep the official test directory held out and partition the train directory."""
    partitions = {}
    for split in ("train", "validation", "test"):
        for sequence in split_config[f"{split}_sequences"]:
            if sequence in partitions:
                raise ValueError(f"Each sequence must occur only once in the split config: {sequence}")
            partitions[sequence] = split

    official = {item["sequence"]: item["directory_split"] for item in sequences}
    if len(official) != len(sequences):
        raise ValueError("The dataset inventory contains duplicate sequence names.")
    if partitions.keys() != official.keys():
        raise ValueError("The split config and dataset inventory must contain the same sequences.")
    for sequence, split in partitions.items():
        directory = "official_test_directory" if split == "test" else "official_train_directory"
        if official[sequence] != directory:
            raise ValueError(f"The configured split does not match the official dataset directories: {sequence}")
    return partitions


def load_verified_reference(root: Path, sequence: str) -> tuple[bytes, bytes, bytes]:
    """Return checked official image timestamps, exposure timestamps and calibration YAML."""
    report_path = root / f"results/reports/dsec_rgb_reference_{sequence}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("sequence") != sequence:
        raise ValueError(f"Reference report sequence differs from requested sequence: {sequence}")
    hashes = {entry["local_file"]: entry["sha256"] for entry in report["metadata"]}
    folder = root / "data/DSEC/alignment_reference" / sequence

    def checked_bytes(name):
        path = folder / name
        data = path.read_bytes()
        if hashes.get(path.relative_to(root).as_posix()) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Official reference SHA-256 mismatch for {sequence}/{name}")
        return data

    timestamps = checked_bytes("timestamps.txt")
    exposures = checked_bytes("exposure_timestamps_left.txt")
    with ZipFile(BytesIO(checked_bytes("calibration.zip"))) as archive:
        matches = [name for name in archive.namelist() if name.endswith("cam_to_cam.yaml")]
        if len(matches) != 1:
            raise ValueError(f"Expected one official cam_to_cam.yaml for {sequence}")
        calibration = archive.read(matches[0])
    if (folder / "cam_to_cam.yaml").read_bytes() != calibration:
        raise ValueError(f"Extracted cam_to_cam.yaml differs from the official archive for {sequence}")
    return timestamps, exposures, calibration


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from pfe_events.mod_alignment import camera_matrix
    checkpoint = json.loads((root/'docs/CHECKPOINT_3.json').read_text())
    if checkpoint.get('usage_verification_status') != 'STUDENT_APPROVED_LOCAL_ACADEMIC_USE':
        raise RuntimeError('Explicit local academic usage decision is required.')
    alignment_path = root/'results/reports/dsec_mod_temporal_alignment.json'
    alignment = json.loads(alignment_path.read_text())
    if alignment['all_sequences_verified'] is not True:
        raise RuntimeError('Every sequence needs verified registration before manifest creation.')
    inventory = json.loads((root/'results/reports/dsec_mod_local_inventory.json').read_text())
    config = json.loads((root/'configs/phase4_detection.json').read_text())
    window_us = config['event_representation']['window_us']
    partitions = _sequence_partitions(config['split'], inventory['sequences'])
    rows, sequences = [], []
    for item in inventory['sequences']:
        name, folder = item['sequence'], Path(item['path'])
        checks = next(value for value in alignment['sequence_checks'] if value['sequence'] == name)
        if checks['verified'] is not True:
            raise RuntimeError(f'Unverified sequence: {name}')
        labels = sorted((folder/'gt_bb').glob('*.txt'))
        expected_ids = list(range(1, len(labels)+1))
        if ([int(path.stem) for path in labels] != expected_ids
                or sorted(int(path.stem) for path in (folder/'rgb_calib').glob('*.png')) != expected_ids):
            raise RuntimeError(f'Nonconsecutive or unmatched annotation/RGB IDs: {name}')
        timestamp_bytes, exposure_bytes, calibration_bytes = load_verified_reference(root, name)
        times = np.loadtxt(BytesIO(timestamp_bytes), dtype=np.int64, ndmin=1)
        exposures = np.loadtxt(BytesIO(exposure_bytes), delimiter=',', dtype=np.int64, ndmin=2)
        if len(times) != len(labels)+2 or exposures.shape != (len(times),2) or np.any(np.diff(times)<=0):
            raise RuntimeError(f'Unexpected official image timestamp structure: {name}')
        with h5py.File(folder/'events/left/events.h5','r') as handle:
            offset = int(handle['t_offset'][()])
            first, last = int(handle['events/t'][0])+offset, int(handle['events/t'][-1])+offset
        calibration = yaml.safe_load(calibration_bytes)
        xs, ys = np.meshgrid(np.r_[np.arange(0,640,40),639], np.r_[np.arange(0,480,40),479])
        raw_points = np.stack((xs,ys),axis=-1).astype(np.float64)
        k0 = camera_matrix(calibration['intrinsics']['cam0']['camera_matrix'])
        kr = camera_matrix(calibration['intrinsics']['camRect0']['camera_matrix'])
        expected = cv2.undistortPoints(raw_points.reshape(-1,1,2), k0,
                                      np.array(calibration['intrinsics']['cam0']['distortion_coeffs']),
                                      R=np.array(calibration['extrinsics']['R_rect0']), P=kr)[:,0]
        with h5py.File(folder/'events/left/rectify_map.h5','r') as handle:
            actual = np.asarray(handle['rectify_map'])[ys,xs].reshape(-1,2)
        residual = np.linalg.norm(actual-expected,axis=1)
        if not np.isfinite(residual).all() or float(residual.max())>.05:
            raise RuntimeError(f'Provided rectification map does not match camRect0 calibration: {name}')
        for path in labels:
            index = int(path.stem)
            end = int(times[index])
            if end-window_us < first or end > last+1:
                raise RuntimeError(f'Incomplete event history for {name}/{path.name}')
            rows.append({'sequence':name,'split':partitions[name],'annotation_index':index,
                         'annotation_path':str(path),'event_path':str(folder/'events/left/events.h5'),
                         'rectify_map_path':str(folder/'events/left/rectify_map.h5'),
                         'rgb_path':str(folder/'rgb_calib'/f'{index:06d}.png'),
                         'original_image_index':index,'t_end_us':end,
                         'exposure_start_us':int(exposures[index,0]),'exposure_end_us':int(exposures[index,1]),
                         'temporal_verified':True,'coordinates_verified':True,
                         'coordinate_frame':'event_left_rectified',
                         'temporal_provenance_ref':'results/reports/dsec_mod_temporal_alignment.json',
                         'temporal_verification_scope':'Empirical sequence rule checked on first/middle/last anchors; not every image pixel-compared'})
        sequences.append({'sequence':name,'split':partitions[name],'annotations':len(labels),
                          'original_image_count':len(times),'original_nonretained_indices':[0,len(times)-1],
                          'first_mod_index':1,'last_mod_index':len(labels),
                          'first_mod_t_end_us':int(times[1]),'last_mod_t_end_us':int(times[-2]),
                          'event_t_offset_us':offset,'event_global_first_us':first,'event_global_last_us':last,
                          'rectification_map_sample_count':len(residual),'rectification_map_max_error_px':float(residual.max()),
                          'official_timestamps_sha256':hashlib.sha256(timestamp_bytes).hexdigest(),
                          'calibration_sha256':hashlib.sha256(calibration_bytes).hexdigest()})
    manifest = {'source_status':'DSEC_MOD_REAL_VERIFIED_SEQUENCE_MAPPING',
                'created_utc':datetime.now(timezone.utc).isoformat(),
                'usage_basis':'Student-approved local academic use, 2026-11-06; not a newly discovered author licence.',
                'alignment_report_sha256':hashlib.sha256(alignment_path.read_bytes()).hexdigest(),
                'timestamp_rule':'t_end_us = official_image_timestamps[annotation_index]; no offset added to image times',
                'event_window_rule':'[t_end_us-window_us,t_end_us); read_dsec_window applies event t_offset once',
                'box_rule':'Preserve supplied xyxy edges as continuous coordinates; clip to 640x480, no +1 convention added',
                'coordinate_frame':'event_left_rectified','rows':rows}
    path = root/'data/derived/dsec_mod/manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(manifest,indent=1)+'\n',encoding='utf-8')
    csv_path = root/'results/reports/dsec_mod_timestamp_mapping.csv'
    fields = ['sequence','split','annotation_index','original_image_index','t_end_us','exposure_start_us','exposure_end_us','coordinate_frame']
    with csv_path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    summary = {'source_status':manifest['source_status'],'manifest':path.relative_to(root).as_posix(),
               'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(rows),'sequences':sequences,
               'split_rows':{split:sum(row['split']==split for row in rows) for split in ('train','validation','test')},
               'timestamp_mapping_csv':csv_path.relative_to(root).as_posix(),'training_enabled':False,
               'raw_files_modified':False,'optimizer_updates':0,'backward_calls':0}
    (root/'results/reports/dsec_mod_manifest_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'rows':len(rows),'split_rows':summary['split_rows'],
                      'maximum_map_calibration_residual_px':max(item['rectification_map_max_error_px'] for item in sequences),
                      'manifest_sha256':summary['manifest_sha256']},indent=2))


if __name__=='__main__':
    main()
