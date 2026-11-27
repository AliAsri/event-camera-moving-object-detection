"""Verify the concrete Checkpoint 3 preparation without approving or training it."""

import ast
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


TIMESTAMP_FIELDS = (
    'sequence', 'split', 'annotation_index', 'original_image_index', 't_end_us',
    'exposure_start_us', 'exposure_end_us', 'coordinate_frame',
)


def timestamp_csv_matches(manifest_rows, csv_rows):
    return len(manifest_rows) == len(csv_rows) and all(
        record.get(field) == str(row[field])
        for row, record in zip(manifest_rows, csv_rows)
        for field in TIMESTAMP_FIELDS
    )


def main(output=None):
    root=Path(__file__).resolve().parents[1]
    output = Path(output) if output is not None else root/'results/reports/phase4_validation.json'
    sys.path.insert(0,str(root/'src'))
    from build_mod_manifest import load_verified_reference
    from pfe_events.detection_training import require_checkpoint3
    from pfe_events.mod_data import load_mod_boxes
    def read(relative): return json.loads((root/relative).read_text(encoding='utf-8'))
    def digest(relative): return hashlib.sha256((root/relative).read_bytes()).hexdigest()
    report={'source_status':'REAL_MOD_PREPARATION_AND_SYNTHETIC_MODEL_CHECKS',
            'created_utc':datetime.now(timezone.utc).isoformat(),'checks':[]}
    def check(name,ok,details):
        report['checks'].append({'check':name,'status':'PASS' if ok else 'FAIL','details':details})
    config=read('configs/phase4_detection.json')
    checkpoint=read('docs/CHECKPOINT_3.json')
    pending = (checkpoint['status'] == 'READY_FOR_REVIEW'
               and checkpoint['approved_by'] is checkpoint['approved_at'] is None)
    approved = (checkpoint['status'] == 'APPROVED' and checkpoint['approved_by'] == 'student'
                and bool(checkpoint['approved_at']) and checkpoint['real_gt_overlays_verified'] is True)
    check('checkpoint_workflow', checkpoint['status'] == config['checkpoint_3'] and (pending or approved)
          and checkpoint['training_enabled'] is config['training_enabled'] is False,
          'The review status matches the student approval record and local training stays disabled.')
    check('local_academic_use_decision', checkpoint['data_license_resolved'] is True
          and checkpoint['usage_verification_status']=='STUDENT_APPROVED_LOCAL_ACADEMIC_USE'
          and checkpoint['local_academic_use_approval']['approved_by']=='student'
          and checkpoint['formal_dataset_license']=='NOT_IDENTIFIED_IN_PUBLIC_OR_LOCAL_SOURCES',
          'Student local-use decision is distinct from an author licence and from Checkpoint 3 approval.')
    refused=False
    try: require_checkpoint3(root/'docs/CHECKPOINT_3.json')
    except RuntimeError: refused=True
    check('training_guard',refused,'The local checkpoint is rejected before any model or optimizer call.')
    alignment=read('results/reports/dsec_mod_temporal_alignment.json')
    anchors=[anchor for item in alignment['sequence_checks'] for anchor in item['anchors']]
    check('empirical_index_and_coordinate_registration', alignment['all_sequences_verified'] is True
          and len(alignment['sequence_checks'])==16 and len(anchors)==48
          and all(anchor['temporal_verified'] and anchor['coordinates_verified']
                  and anchor['best_original_index']==anchor['mod_index'] for anchor in anchors),
          '48 first/middle/last anchors across 16 sequences; not a pixel comparison of every frame.')
    summary=read('results/reports/dsec_mod_manifest_summary.json')
    manifest=read(summary['manifest'])
    rows=manifest['rows']
    check('manifest_integrity',summary['manifest_sha256']==digest(summary['manifest'])
          and len(rows)==summary['rows']==13314
          and manifest['alignment_report_sha256']==digest('results/reports/dsec_mod_temporal_alignment.json'),
          {'rows':len(rows),'manifest_sha256':summary['manifest_sha256']})
    split_names = ('train', 'validation', 'test')
    partitions = [set(config['split'][f'{name}_sequences']) for name in split_names]
    expected_splits = {sequence: name for name, partition in zip(split_names, partitions) for sequence in partition}
    split_counts={name:sum(row['split']==name for row in rows) for name in ('train','validation','test')}
    check('sequence_split', [len(part) for part in partitions]==[10,1,5]
          and not any(partitions[i]&partitions[j] for i in range(3) for j in range(i+1,3))
          and split_counts=={'train':9558,'validation':937,'test':2819}
          and all(expected_splits.get(row['sequence']) == row['split'] for row in rows)
          and len({(row['sequence'],row['annotation_index']) for row in rows})==len(rows),split_counts)
    time_ok=True
    for sequence in summary['sequences']:
        timestamp_bytes, exposure_bytes, calibration_bytes = load_verified_reference(root, sequence['sequence'])
        times = np.loadtxt(BytesIO(timestamp_bytes), dtype=np.int64, ndmin=1)
        exposures = np.loadtxt(BytesIO(exposure_bytes), delimiter=',', dtype=np.int64, ndmin=2)
        selected=[row for row in rows if row['sequence']==sequence['sequence']]
        time_ok &= (len(times) == len(selected) + 2 and exposures.shape == (len(times), 2)
                    and hashlib.sha256(timestamp_bytes).hexdigest() == sequence['official_timestamps_sha256']
                    and hashlib.sha256(calibration_bytes).hexdigest() == sequence['calibration_sha256'])
        time_ok &= [row['annotation_index'] for row in selected]==list(range(1,len(selected)+1))
        time_ok &= all(row['original_image_index']==row['annotation_index']
                       and 0 <= row['original_image_index'] < min(len(times), len(exposures))
                       and row['t_end_us']==int(times[row['original_image_index']])
                       and (row['exposure_start_us'], row['exposure_end_us'])
                           == tuple(exposures[row['original_image_index']])
                       and row['t_end_us']-config['event_representation']['window_us']>=sequence['event_global_first_us']
                       and row['t_end_us']<=sequence['event_global_last_us']+1 for row in selected)
    with (root/summary['timestamp_mapping_csv']).open(encoding='utf-8',newline='') as stream:
        csv_rows=list(csv.DictReader(stream))
    check('all_timestamp_bindings',time_ok and timestamp_csv_matches(rows, csv_rows),
          'Every CSV row matches the manifest, official image timestamp, exposure interval and image index.')
    check('rectification_calibration',all(item['rectification_map_max_error_px']<.05 for item in summary['sequences'])
          and all(row['temporal_verified'] is True and row['coordinates_verified'] is True
                  and row['coordinate_frame']=='event_left_rectified' for row in rows),
          {'max_map_residual_px':max(item['rectification_map_max_error_px'] for item in summary['sequences'])})
    normalization=read('results/reports/dsec_mod_train_normalization.json')
    selected=normalization['selected_samples']
    check('train_only_fixed_normalization',normalization['manifest_sha256']==summary['manifest_sha256']
          and normalization['fit_split']=='train' and len(selected)==30
          and set(normalization['fit_sequences'])==partitions[0]
          and all(item['split']=='train' and item['sequence'] in partitions[0] for item in selected)
          and config['event_representation']['c_max']==normalization['c_max']==12.0
          and checkpoint['normalization_fitted_on']=='train',
          '99.5th percentile, higher; three predetermined windows in every train sequence, no held-out fit.')
    bins=read('results/reports/dsec_mod_train_area_bins.json')
    check('train_only_area_bins',bins['fit_split']=='train' and bins['held_out_gt_used'] is False
          and bins['manifest_sha256']==summary['manifest_sha256'] and bins['thresholds']==[253.0,918.0],bins)
    real=read('results/reports/phase4_real_preparation.json')
    snapshot=read(real['config_snapshot_ref'])
    check('real_preparation_provenance',real['manifest_sha256']==summary['manifest_sha256']
          and real['config_sha256']==digest(real['config_snapshot_ref'])
          and snapshot['event_representation']==config['event_representation']
          and snapshot['baseline']==config['baseline'] and real['actual_detection_benchmark']=='NOT_RUN',
          'Exact preprocessing config snapshot retained; review status can subsequently change without altering inputs.')
    examples_ok=True
    for example in real['examples']:
        row=next(row for row in rows if row['sequence']==example['sequence'] and row['annotation_index']==example['annotation_index'])
        boxes=load_mod_boxes(row['annotation_path'])
        examples_ok &= np.array_equal(np.asarray(example['boxes'],dtype=np.float32).reshape(-1,4),boxes)
        examples_ok &= example['end_us']==row['t_end_us'] and example['end_us']-example['start_us']==10000
        examples_ok &= example['frame_shape']==[3,480,640] and example['frame_dtype']=='torch.float32'
        examples_ok &= 0<=example['frame_min']<=example['frame_max']<=1
    with np.load(root/real['preview_arrays'],allow_pickle=False) as preview:
        examples_ok &= preview['frame'].dtype==np.float32 and preview['frame'].shape==(3,480,640)
        examples_ok &= np.isfinite(preview['frame']).all() and preview['labels'].dtype==np.int64
    check('real_examples_and_empty_target',examples_ok and len(real['examples'])==4
          and any(len(example['boxes'])==0 for example in real['examples']),
          'Four genuine RGB/GT/event-frame examples, including an empty annotation; native-coordinate boxes preserved.')
    profiles=read('results/reports/phase4_pretrained_model_checks.json')
    expected={'ssdlite320_mobilenet_v3_large':3708680,'fasterrcnn_mobilenet_v3_large_fpn':18930229}
    check('model_configuration_profiles',snapshot['models'] == config['models'] and profiles['seed'] == config['seed']
          and all(item['num_parameters']==expected[item['name']] and item['pretrained_backbone'] is True
                  and item['num_classes']==2 and item['empty_target_included'] is True
                  and item['postprocess']['score_thresh'] == config['evaluation']['ap_score_threshold']
                  and item['trainable_backbone_layers_requested']==3 for item in profiles['models'])
          and digest(profiles['backbone']['cache_file'])==profiles['backbone']['sha256'],
          'Native two-class ImageNet-backbone configurations, three trainable stages; cached official backbone hash verified.')
    resources=read('results/reports/phase4_resource_plan.json')
    check('resource_probe_without_learning',resources['optimizer_updates']==resources['backward_calls']==0
          and all(item['all_parameters_unchanged'] is True and item['all_parameter_gradients_none'] is True
                  and item['gpu_epoch_training_duration']=='NOT_MEASURED'
                  and item['partial_fp32_sgd_memory_estimate_bytes']>0 for item in resources['models']),
          'CPU forward and tensor-size estimates only; full GPU training duration/peak not measured.')
    check('zero_optimization_in_preparation',all(record['optimizer_updates']==record['backward_calls']==0
          for record in (real,profiles,resources)) and real['detector_training_started'] is False,
          'No optimizer update, backward or detector training in the delivered preparation.')
    notebook=read('notebooks/04_detection_preparation.ipynb')
    code=[cell for cell in notebook['cells'] if cell['cell_type']=='code']
    execution=read('results/reports/phase4_notebook_execution.json')
    check('executed_notebook',execution['status']=='PASS' and execution['errors']==0
          and execution['executed_code_cells']==len(code) and all(cell['execution_count'] is not None for cell in code)
          and not any(output['output_type']=='error' for cell in code for output in cell['outputs'])
          and execution['colab_execution']=='NOT_RUN',execution)
    suite=ET.parse(root/'results/reports/phase4_pytest.xml').getroot().find('testsuite')
    counts={key:int(suite.attrib[key]) for key in ('tests','errors','failures','skipped')}
    check('tests',counts['tests']>=337 and all(counts[key]==0 for key in ('errors','failures','skipped')),counts)
    for relative in (real['figure'],'results/figures/phase4_baseline_synthetic.png'):
        with Image.open(root/relative) as picture: picture.verify()
    check('figures',True,'Real GT figure and explicitly marked synthetic demonstration are readable.')
    missing=[]
    for path in list(root.glob('*.md'))+list((root/'docs').glob('*.md')):
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text(encoding='utf-8-sig')):
            if '://' not in target and not target.startswith('#') and not (path.parent/target.split('#',1)[0]).exists():
                missing.append(f'{path.relative_to(root)}: {target}')
    check('documentation_links',not missing,missing or 'All local Markdown file targets resolve.')
    for path in list((root/'src').rglob('*.py'))+list((root/'scripts').glob('*.py')):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    check('source_syntax',True,'Source and artifact scripts parse.')
    report['checkpoint_3']=checkpoint['status']
    report['training_enabled']=False
    report['overall_status']='PASS' if all(item['status']=='PASS' for item in report['checks']) else 'FAIL'
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'overall_status':report['overall_status'],'checks':len(report['checks']),
                      'checkpoint_3':checkpoint['status'],'training_enabled':False,
                      'failures':[item for item in report['checks'] if item['status']=='FAIL']},indent=2))
    if report['overall_status']!='PASS': raise SystemExit(1)


if __name__=='__main__':
    main()
