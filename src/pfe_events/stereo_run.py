"""Run the DSEC event-SGBM case study with explicit coverage and provenance."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess

import cv2
import h5py
import hdf5plugin
import numpy as np

from .depth import disparity_to_depth, load_event_calibration
from .io import load_disparity_timeline, load_rectify_map, read_dsec_window
from .rectification import rectify_events
from .stereo import compute_sgbm, decode_gt_disparity, stereo_image
from .stereo_metrics import depth_metrics, disparity_metrics


def aggregate_metrics(records, *, depth=False):
    """Aggregate additive counts/sums; never average per-frame error means."""
    if not records:
        raise ValueError("Cannot aggregate an experiment without records.")
    keys = ['pixel_count', 'gt_valid_count', 'pred_valid_count', 'intersection_count',
            'gt_without_valid_pred_count', 'sum_abs_error', 'sum_squared_error']
    result = {key: sum(record[key] for record in records) for key in keys}
    n = result['intersection_count']
    unit = 'm' if depth else 'px'
    result[f'mae_{unit}'] = result['sum_abs_error']/n if n else None
    result[f'rmse_{unit}'] = float(np.sqrt(result['sum_squared_error']/n)) if n else None
    for name, numerator, denominator in (
        ('gt_valid_pct', 'gt_valid_count', 'pixel_count'),
        ('pred_valid_pct', 'pred_valid_count', 'pixel_count'),
        ('intersection_pct', 'intersection_count', 'pixel_count'),
        ('pred_valid_on_gt_pct', 'intersection_count', 'gt_valid_count'),
    ):
        result[name] = 100*result[numerator]/result[denominator] if result[denominator] else None
    if not depth:
        for threshold in (1, 2, 3):
            bad = sum(record[f'bad{threshold}_count'] for record in records)
            result[f'bad{threshold}_count'] = bad
            result[f'{threshold}pe_pct'] = 100*bad/n if n else None
    return result


def aggregate_depth_bin(records):
    """Aggregate one GT-depth bin with its full-image context denominators.

    global_pixel_count/global_pred_valid_count/global_pred_valid_pct repeat
    the same full-image context across bins. global_gt_valid_pct and
    global_intersection_pct instead have bin-specific numerators over that
    image denominator; these percentages add across disjoint exhaustive bins.
    Preserve the historical CSV names and numeric definitions explicitly.
    """
    metrics = aggregate_metrics(records, depth=True)
    for key in ('pixel_count', 'pred_valid_count', 'pred_valid_pct', 'gt_valid_pct', 'intersection_pct'):
        metrics[f'global_{key}'] = metrics.pop(key)
    return metrics


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')


def _load_gt_timeline(sequence):
    paths, timestamps, _, _ = load_disparity_timeline(sequence)
    return paths, timestamps


def _gt_depth_statistics(paths, indices, Q, sgbm):
    gt_depth_values = []
    gt_out_of_range = 0
    search_min = sgbm['min_disparity']
    search_end = search_min + sgbm['num_disparities']
    for index in indices:
        raw = cv2.imread(str(paths[index]), cv2.IMREAD_UNCHANGED)
        gt, gt_valid = decode_gt_disparity(raw)
        depth_gt, depth_gt_valid = disparity_to_depth(gt, Q, gt_valid)
        gt_depth_values.append(depth_gt[depth_gt_valid])
        gt_out_of_range += int(np.count_nonzero(gt_valid & ((gt < search_min) | (gt >= search_end))))
    depth_samples = np.concatenate(gt_depth_values)
    if not depth_samples.size:
        raise ValueError('No valid GT depths are available for depth tertiles.')
    return np.quantile(depth_samples, [1/3, 2/3]).tolist(), gt_out_of_range


def _plot_preview(preview, directory, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    views = [preview['left_u8'], preview['right_u8'], np.ma.masked_where(~preview['gt_valid'], preview['gt']),
             np.ma.masked_where(~preview['pred_valid'], preview['pred']),
             np.ma.masked_where(~preview['intersection'], np.abs(preview['pred']-preview['gt'])),
             np.ma.masked_where(~preview['depth_valid'], preview['depth'])]
    names = ['Gauche : time-surface uint8', 'Droite : time-surface uint8',
             'GT disparité (px)', 'SGBM disparité (px)', 'Erreur absolue (px), intersection valide',
             f"Profondeur Z (m), affichage 0–{config['depth_display_max_m']:g} m"]
    maxima = [255, 255, config['sgbm']['num_disparities'], config['sgbm']['num_disparities'], 20,
              config['depth_display_max_m']]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), layout='constrained')
    for index, (axis, values, title, maximum) in enumerate(zip(axes.flat, views, names, maxima)):
        cmap = plt.get_cmap('gray' if index<2 else 'magma' if index==4 else 'viridis').copy()
        cmap.set_bad('black')
        image = axis.imshow(values, cmap=cmap, vmin=0, vmax=maximum)
        axis.set_title(title, fontsize=10)
        axis.set_axis_off()
        fig.colorbar(image, ax=axis, shrink=0.7)
    fig.suptitle(f"DSEC réel — {config['sequence']} — SGBM événementiel, étude de cas\n"
                 f"Fenêtre {preview['window_us']/1000:g} ms ; fin {preview['end_us']} µs ; saturation d'affichage uniquement")
    main = directory/'phase3_stereo_depth_real.png'
    fig.savefig(main, dpi=120)
    plt.close(fig)
    masks = [preview['gt_valid'], preview['pred_valid'], preview['intersection'],
             preview['gt_valid'] & ~preview['pred_valid']]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), layout='constrained')
    for axis, mask, title in zip(axes.flat, masks, ['GT valide', 'SGBM valide', 'Intersection valide', 'GT valide sans SGBM valide']):
        axis.imshow(mask, cmap='gray', vmin=0, vmax=1)
        axis.set_title(title)
        axis.set_axis_off()
    fig.suptitle('DSEC réel — masques explicites ; blanc = vrai')
    mask_path = directory/'phase3_validity_masks_real.png'
    fig.savefig(mask_path, dpi=120)
    plt.close(fig)
    return [main, mask_path]


def run_stereo(project_root, config_path=None, output_root=None):
    """Run the case study; defaults reproduce the historical zurich_city_04_e outputs.

    config_path selects another sequence configuration. output_root, when given,
    receives metrics/, reports/ and figures/ so that another sequence never
    overwrites the historical prototype files. preview_gt_index=None picks the
    middle evaluated timestamp.
    """
    root = Path(project_root).resolve()
    config_path = root/'configs/phase3_stereo.json' if config_path is None else Path(config_path).resolve()
    output = None if output_root is None else Path(output_root).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    cv2.setRNGSeed(config['seed'])
    cv2.setNumThreads(config['opencv_threads'])
    sequence = root/'data/DSEC/train'/config['sequence']
    calibration_path = sequence/'calibration/cam_to_cam.yaml'
    calibration = load_event_calibration(calibration_path)
    Q = calibration['Q']
    paths, timestamps = _load_gt_timeline(sequence)
    maps, event_paths, ranges = {}, {}, {}
    for side in ('left', 'right'):
        event_paths[side] = sequence/f'events/{side}/events.h5'
        maps[side] = load_rectify_map(sequence/f'events/{side}/rectify_map.h5')
        with h5py.File(event_paths[side], 'r') as handle:
            offset = int(handle['t_offset'][()])
            ranges[side] = {'t_offset_us':offset, 'first_us':int(handle['events/t'][0])+offset,
                            'last_us':int(handle['events/t'][-1])+offset}
    common_start = max(value['first_us'] for value in ranges.values())
    common_end = min(value['last_us'] for value in ranges.values())+1
    largest_window = max(config['windows_us'])
    indices = [index for index,end in enumerate(timestamps)
               if int(end)-largest_window>=common_start and int(end)<=common_end]
    if not indices:
        raise ValueError('No timestamp has enough common stereo history.')
    if config.get('preview_gt_index') is None:
        config['preview_gt_index'] = indices[len(indices)//2]
    if config['preview_gt_index'] not in indices or config['preview_window_us'] not in config['windows_us']:
        raise ValueError('Configured preview timestamp or window is outside the evaluated subset.')
    excluded = [{'gt_index':index,'end_us':int(end),'reason':'insufficient common event history or coverage'}
                for index,end in enumerate(timestamps) if index not in indices]
    quantiles, gt_out_of_range = _gt_depth_statistics(paths, indices, Q, config['sgbm'])
    bounds = [(0.0,quantiles[0]),(quantiles[0],quantiles[1]),(quantiles[1],None)]
    per_frame, stats, depth_stats, binned = [], {}, {}, {}
    preview = None
    report_directory = root/'results/reports' if output is None else output/'reports'
    report_directory.mkdir(parents=True, exist_ok=True)
    for duration in config['windows_us']:
        stats[duration], depth_stats[duration] = [], []
        for bin_index in range(3):
            binned[duration,bin_index] = []
        for number,index in enumerate(indices,1):
            end = int(timestamps[index])
            images, event_info = {}, {}
            for side in ('left','right'):
                raw_events = read_dsec_window(event_paths[side],end-duration,end)
                events, rejection = rectify_events(raw_events,maps[side])
                images[side] = stereo_image(events,end,tau_us=config['tau_us'])
                event_info[f'{side}_events_raw'] = rejection['input_count']
                event_info[f'{side}_events_rectified'] = rejection['kept_count']
                event_info[f'{side}_events_rejected'] = rejection['dropped_count']
            pred, pred_valid = compute_sgbm(images['left'],images['right'],config['sgbm'])
            gt, gt_valid = decode_gt_disparity(cv2.imread(str(paths[index]),cv2.IMREAD_UNCHANGED))
            depth_pred, depth_valid = disparity_to_depth(pred,Q,pred_valid)
            depth_gt, depth_gt_valid = disparity_to_depth(gt,Q,gt_valid)
            metric = disparity_metrics(pred,gt,pred_valid,gt_valid)
            depth_metric = depth_metrics(depth_pred,depth_gt,depth_valid,depth_gt_valid)
            stats[duration].append(metric)
            depth_stats[duration].append(depth_metric)
            common = {'source_status':'DSEC_OFFICIAL_REAL_DATA','sequence':config['sequence'],
                      'method':'event_time_surface_SGBM','window_us':duration,'gt_index':index,
                      'gt_png_id':int(paths[index].stem),'start_us':end-duration,'end_us':end,
                      'gt_time_delta_us':0,'tau_us':config['tau_us'],'seed':config['seed'],
                      'metadata_ref':'../reports/phase3_metadata.json','config_ref':'../reports/phase3_config.json'}
            per_frame.append({**common,**event_info,**metric,**{f'depth_{key}':value for key,value in depth_metric.items()}})
            for bin_index,(lower,upper) in enumerate(bounds):
                mask = depth_gt_valid & (depth_gt>=lower)
                if upper is not None:
                    mask &= depth_gt<upper
                binned[duration,bin_index].append(depth_metrics(depth_pred,depth_gt,depth_valid,mask))
            if index==config['preview_gt_index'] and duration==config['preview_window_us']:
                preview = {'left_u8':images['left'],'right_u8':images['right'],'gt':gt,'gt_valid':gt_valid,
                           'pred':pred,'pred_valid':pred_valid,'intersection':gt_valid & pred_valid,
                           'depth':depth_pred,'depth_valid':depth_valid,'depth_gt':depth_gt,
                           'window_us':duration,'end_us':end}
            if number%20==0 or number==len(indices):
                print(f"SGBM {duration//1000} ms: {number}/{len(indices)} GT",flush=True)
                (report_directory/'phase3_run_progress.json').write_text(json.dumps({'window_us':duration,'frames_done':number,'frames_per_window':len(indices),'status':'RUNNING'}),encoding='utf-8')
    summaries, depth_bins = [], []
    for duration in config['windows_us']:
        common = {'source_status':'DSEC_OFFICIAL_REAL_DATA','sequence':config['sequence'],
                  'method':'event_time_surface_SGBM','window_us':duration,'evaluated_frames':len(indices),
                  'seed':config['seed'],'tau_us':config['tau_us'],
                  'metadata_ref':'../reports/phase3_metadata.json','config_ref':'../reports/phase3_config.json'}
        summaries.append({**common,**aggregate_metrics(stats[duration]),
                          **{f'depth_{key}':value for key,value in aggregate_metrics(depth_stats[duration],depth=True).items()}})
        for bin_index,(lower,upper) in enumerate(bounds):
            metrics = aggregate_depth_bin(binned[duration,bin_index])
            depth_bins.append({**common,'depth_bin':bin_index+1,'lower_m_inclusive':lower,
                               'upper_m_exclusive':upper,**metrics})
    metrics_directory = root/'results/metrics' if output is None else output/'metrics'
    _write_csv(metrics_directory/'phase3_per_timestamp.csv',per_frame)
    _write_csv(metrics_directory/'phase3_sequence_metrics.csv',summaries)
    _write_csv(metrics_directory/'phase3_depth_bins.csv',depth_bins)
    derived = root/'data/derived'/config['sequence']/'phase3'
    derived.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(derived/'preview_50ms.npz',**preview)
    figures = _plot_preview(preview,root/'results/figures' if output is None else output/'figures',config)
    git = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=False) if shutil.which('git') else None
    metadata = {'source_status':'DSEC_OFFICIAL_REAL_DATA','created_utc':datetime.now(timezone.utc).isoformat(),
                'sequence':config['sequence'],'config':config,'seed':config['seed'],
                'git_hash':git.stdout.strip() if git and git.returncode==0 else 'not_available',
                'python':platform.python_version(),'platform':platform.platform(),'logical_cpus':os.cpu_count(),
                'cpu_processor':platform.processor(),
                'gpu':'not_used','ram':'not_measured','opencv_threads':cv2.getNumThreads(),
                'versions':{**{name:importlib.metadata.version(name) for name in ('numpy','h5py','hdf5plugin','PyYAML','matplotlib')},
                            'opencv':cv2.__version__},
                'calibration':calibration,'calibration_sha256':hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                'download_manifest':config.get('download_manifest','results/reports/dsec_download_manifest.json'),
                'event_time_ranges':ranges,
                'available_gt_maps':len(paths),'evaluated_gt_indices':indices,'excluded_gt':excluded,
                'depth_tertile_boundaries_m':quantiles,'gt_disparity_outside_search_count':gt_out_of_range,
                'metric_policy':config['metric_policy'],'summary_rows':summaries,
                'figures':[path.relative_to(root).as_posix() for path in figures],
                'preview_arrays':(derived/'preview_50ms.npz').relative_to(root).as_posix(),
                'epipolar_checks_reference':'results/reports/phase3_epipolar_checks.json',
                'depth_gt_note':'Reference Z is derived from disparity GT with the same event-camera Q; no independent depth sensor evaluation.',
                'depth_bins_column_policy':
                    'global_pixel_count/global_pred_valid_count/global_pred_valid_pct repeat full-image context; '
                    'global_gt_valid_pct/global_intersection_pct use bin-specific numerators over full-image pixels '
                    'and add across disjoint exhaustive bins; GT/intersection counts and errors are bin-specific.',
                'scope_note':'One training sequence case study; fixed parameters, no claim of general performance; no timing benchmark.'}
    (report_directory/'phase3_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False,default=_json_default)+'\n',encoding='utf-8')
    (report_directory/'phase3_config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    (report_directory/'phase3_run_progress.json').write_text(json.dumps({'status':'COMPLETE','evaluated_predictions':len(per_frame),'frames_per_window':len(indices)}),encoding='utf-8')
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Run the event SGBM case study on the approved DSEC prototype.')
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--config',type=Path,help='Sequence configuration (default: configs/phase3_stereo.json)')
    parser.add_argument('--output-root',type=Path,help='Separate output folder for another sequence')
    args=parser.parse_args()
    report=run_stereo(args.root,args.config,args.output_root)
    print(json.dumps({'sequence':report['sequence'],'frames_per_window':len(report['evaluated_gt_indices']),
                      'windows_us':report['config']['windows_us'],'figures':report['figures']},indent=2))
