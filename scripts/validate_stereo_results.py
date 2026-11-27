"""Check the completed stereo artifacts independently of the estimation run."""

import ast
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def frames_match_ground_truth(frames, windows, indices, gt_times, gt_png_ids):
    expected = {(window, index) for window in windows for index in indices}
    if len(gt_times) != len(gt_png_ids) or len(frames) != len(expected):
        return False
    seen = set()
    for row in frames:
        window, index = int(row['window_us']), int(row['gt_index'])
        key = (window, index)
        if key not in expected or key in seen or not 0 <= index < len(gt_times):
            return False
        end = int(row['end_us'])
        if (end != int(gt_times[index]) or int(row['gt_png_id']) != gt_png_ids[index]
                or end - int(row['start_us']) != window or int(row['gt_time_delta_us']) != 0):
            return False
        seen.add(key)
    return True


def main(output=None):
    root=Path(__file__).resolve().parents[1]
    destination = Path(output) if output is not None else root/'results/reports/phase3_validation.json'
    report={'source_status':'DSEC_OFFICIAL_REAL_DATA','created_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'ARTIFACT_CONSISTENCY_AND_NUMERICAL_CHECKS','checks':[]}
    def check(name,ok,details):
        report['checks'].append({'check':name,'status':'PASS' if ok else 'FAIL','details':details})
    def rows(name):
        with (root/'results/metrics'/name).open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    def close(a,b):
        return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-8)
    meta=json.loads((root/'results/reports/phase3_metadata.json').read_text(encoding='utf-8'))
    frames=rows('phase3_per_timestamp.csv')
    summaries=rows('phase3_sequence_metrics.csv')
    bins=rows('phase3_depth_bins.csv')
    windows=meta['config']['windows_us']
    indices=meta['evaluated_gt_indices']
    check('completed_run',json.loads((root/'results/reports/phase3_run_progress.json').read_text())['status']=='COMPLETE'
          and len(frames)==len(indices)*len(windows)==402 and len(summaries)==3 and len(bins)==9,
          {'predictions':len(frames),'timestamps_per_window':len(indices),'windows_us':windows})
    sequence=root/'data/DSEC/train'/meta['sequence']
    gt_times=np.loadtxt(sequence/'disparity/timestamps.txt',dtype=np.int64,ndmin=1)
    gt_png_ids=[int(path.stem) for path in sorted((sequence/'disparity/event').glob('*.png'))]
    check('common_subset_and_clock',frames_match_ground_truth(frames,windows,indices,gt_times,gt_png_ids),
          'All windows share the same GT subset; PNG IDs and endpoints agree with the DSEC source at exact window durations.')
    additive=['pixel_count','gt_valid_count','pred_valid_count','intersection_count',
              'gt_without_valid_pred_count','sum_abs_error','sum_squared_error']
    aggregation=True
    for summary in summaries:
        subset=[r for r in frames if r['window_us']==summary['window_us']]
        for prefix in ('','depth_'):
            for key in additive:
                aggregation &= close(summary[prefix+key],sum(float(r[prefix+key]) for r in subset))
            count=float(summary[prefix+'intersection_count'])
            aggregation &= close(summary[prefix+('mae_m' if prefix else 'mae_px')],float(summary[prefix+'sum_abs_error'])/count)
            aggregation &= close(summary[prefix+('rmse_m' if prefix else 'rmse_px')],math.sqrt(float(summary[prefix+'sum_squared_error'])/count))
        for threshold in (1,2,3):
            total=sum(int(r[f'bad{threshold}_count']) for r in subset)
            aggregation &= int(summary[f'bad{threshold}_count'])==total
            aggregation &= close(summary[f'{threshold}pe_pct'],100*total/int(summary['intersection_count']))
    check('pixel_weighted_aggregation',aggregation,'Counts and sums reproduce all sequence disparity/depth errors and PE rates.')
    accounting=all(int(r['gt_valid_count'])==int(r['intersection_count'])+int(r['gt_without_valid_pred_count'])
                   and int(r['intersection_count'])<=min(int(r['gt_valid_count']),int(r['pred_valid_count']))
                   and close(r['pred_valid_on_gt_pct'],100*int(r['intersection_count'])/int(r['gt_valid_count'])) for r in frames)
    check('validity_accounting',accounting,'Missing predictions counted; valid intersection cannot exceed GT or prediction support.')
    bin_conservation=True
    for summary in summaries:
        subset=[r for r in bins if r['window_us']==summary['window_us']]
        for key in ['gt_valid_count','intersection_count','gt_without_valid_pred_count','sum_abs_error','sum_squared_error']:
            bin_conservation &= close(sum(float(r[key]) for r in subset),summary['depth_'+key])
        bin_conservation &= all(close(r['global_pred_valid_count'],summary['depth_pred_valid_count']) for r in subset)
    check('depth_bins',bin_conservation,'Bin-specific counts/errors conserve totals; global context is explicitly prefixed and not added across bins.')
    with np.load(root/meta['preview_arrays'],allow_pickle=False) as preview:
        expected_z=meta['calibration']['focal_px']*meta['calibration']['baseline_m']/preview['pred'][preview['depth_valid']]
        depth_ok=np.allclose(preview['depth'][preview['depth_valid']],expected_z,rtol=1e-5,atol=1e-5)
        check('preview_units_and_depth',preview['left_u8'].dtype==np.uint8 and preview['right_u8'].dtype==np.uint8 and depth_ok,
              'Single-channel uint8 stereo inputs; full-Q Z agrees with canonical fB/d for this verified Q.')
        check('no_metric_display_clipping',np.nanmax(preview['depth'])>meta['config']['depth_display_max_m']
              and meta['config']['display_clipping_changes_metrics'] is False,
              'Depth above the display cap remains in saved numeric arrays.')
    epi=json.loads((root/'results/reports/phase3_epipolar_checks.json').read_text(encoding='utf-8'))
    measure=epi['measurement']
    consensus=measure['fundamental_consensus']
    check('epipolar_transparency',measure['geometry_filter']=='NONE' and len(measure['matches'])==measure['match_count']
          and consensus['horizontal_epipolar_constraint_imposed'] is False,
          {'raw_matches':measure['match_count'],'general_F_inliers':consensus['inlier_count'],'no_calibration_acceptance_threshold':True})
    suite=ET.parse(root/'results/reports/phase3_pytest.xml').getroot().find('testsuite')
    counts={key:int(suite.attrib[key]) for key in ('tests','errors','failures','skipped')}
    check('synthetic_tests',counts=={'tests':165,'errors':0,'failures':0,'skipped':0},counts)
    executed=True
    for name in ['02_stereo_sgbm','03_disparity_to_depth']:
        notebook=json.loads((root/'notebooks'/f'{name}.ipynb').read_text(encoding='utf-8'))
        code=[cell for cell in notebook['cells'] if cell['cell_type']=='code']
        executed &= notebook['nbformat']==4 and len(code)==5 and all(cell['execution_count'] is not None for cell in code)
        executed &= not any(output['output_type']=='error' for cell in code for output in cell['outputs'])
    check('notebooks_executed',executed,'Two notebooks, five executed code cells each, no errors; Colab execution itself not claimed.')
    figure_paths=meta['figures']+[epi['figure']]
    for relative in figure_paths:
        with Image.open(root/relative) as image: image.verify()
    check('figure_files',True,figure_paths)
    missing=[]
    for path in list(root.glob('*.md'))+list((root/'docs').glob('*.md'))+list((root/'results/reports').glob('*.md')):
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text(encoding='utf-8-sig')):
            if '://' not in target and not target.startswith('#') and not (path.parent/target.split('#',1)[0]).exists():
                missing.append(f'{path.relative_to(root)}: {target}')
    check('documentation_links',not missing,missing or 'All local links resolve.')
    for path in list((root/'src').rglob('*.py'))+list((root/'scripts').glob('*.py')):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    check('source_syntax',True,'Source and artifact scripts parse.')
    status=(root/'STATUS.md').read_text(encoding='utf-8')
    check('phase_3_completion','| 3 | PROMPT_03 stéréo / profondeur | TERMINÉE |' in status,
          'Phase 3 is complete; later phases can progress without invalidating these historical stereo artifacts.')
    report['overall_status']='PASS' if all(item['status']=='PASS' for item in report['checks']) else 'FAIL'
    destination.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'overall_status':report['overall_status'],'checks':len(report['checks']),
                      'failures':[item for item in report['checks'] if item['status']=='FAIL']},ensure_ascii=True,indent=2))
    if report['overall_status']!='PASS': raise SystemExit(1)


if __name__=='__main__':
    main()
