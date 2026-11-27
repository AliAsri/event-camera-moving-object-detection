"""Join one verified train-frame detection with archived stereo Z; never train."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from colab_setup import sha256_file
from predict_mod_detector import load_selected_model
from pfe_events.depth import box_depth_statistics, disparity_to_depth, load_event_calibration
from pfe_events.io import load_disparity_timeline
from pfe_events.mod_data import ModFrameDataset, load_mod_boxes
from pfe_events.stereo import decode_gt_disparity


def verify_correspondence(root, manifest, preview_path):
    """Prove image/timestamp/frame/calibration and archived-array correspondence."""
    root,preview_path=Path(root),Path(preview_path)
    with np.load(preview_path,allow_pickle=False) as z:
        arrays={key:z[key].copy() for key in z.files}
    sequence=root/'data/DSEC/train/zurich_city_04_e'
    end=int(arrays['end_us'])
    candidates=[r for r in manifest['rows'] if r['sequence']=='zurich_city_04_e' and r['t_end_us']==end]
    if len(candidates)!=1:
        raise ValueError('Preview must have exactly one manifest annotation at the same global timestamp.')
    row=candidates[0]
    if (row['split']!='train' or row.get('temporal_verified') is not True
            or row.get('coordinates_verified') is not True
            or row.get('coordinate_frame')!='event_left_rectified'):
        raise ValueError('Demo requires verified train-only left-rectified MOD coordinates.')
    paths,timestamps,_,png_ids=load_disparity_timeline(sequence)
    where=np.flatnonzero(timestamps==end)
    if len(where)!=1 or int(png_ids[where[0]])!=row['original_image_index']:
        raise ValueError('Disparity timestamp/image index differs from the MOD annotation.')
    gt_path=paths[int(where[0])]
    gt,gt_valid=decode_gt_disparity(cv2.imread(str(gt_path),cv2.IMREAD_UNCHANGED))
    if not np.array_equal(gt,arrays['gt'],equal_nan=True) or not np.array_equal(gt_valid,arrays['gt_valid']):
        raise ValueError('Archived GT differs from the official disparity PNG.')
    pair_hashes={}
    for key,name in (('event_path','events.h5'),('rectify_map_path','rectify_map.h5')):
        original=sequence/'events/left'/name
        original_sha=sha256_file(original);mod_sha=sha256_file(Path(row[key]))
        if original_sha!=mod_sha:
            raise ValueError('MOD and DSEC original left events/maps differ for the prototype.')
        pair_hashes[key]={'DSEC_original_sha256':original_sha,'MOD_sha256':mod_sha}
    calibration_path=sequence/'calibration/cam_to_cam.yaml'
    calibration=load_event_calibration(calibration_path)
    predicted,pv=disparity_to_depth(arrays['pred'],calibration['Q'],arrays['pred_valid'])
    reference,gv=disparity_to_depth(arrays['gt'],calibration['Q'],arrays['gt_valid'])
    if (not np.array_equal(pv,arrays['depth_valid'])
            or not np.array_equal(predicted,arrays['depth'],equal_nan=True)
            or not np.array_equal(reference,arrays['depth_gt'],equal_nan=True)):
        raise ValueError('Archived metric Z is not reproduced with the event-camera Q.')
    arrays['depth_gt_valid']=gv
    return row,arrays,{'sequence':'zurich_city_04_e','split':'train','end_us':end,
        'original_image_index':row['original_image_index'],'annotation_index':row['annotation_index'],
        'disparity_gt_index':int(where[0]),'GT_image_index':int(png_ids[where[0]]),
        'coordinate_frame':'event_left_rectified_camRect0','timestamp_equality_exact':True,
        'calibration_sha256':sha256_file(calibration_path),'Q':calibration['Q'].tolist(),
        'q_key':calibration['q_key'],'length_unit':calibration['length_unit'],
        'original_and_MOD_left_inputs':pair_hashes,'official_GT_png_sha256':sha256_file(gt_path)}


def run(root,archive_path,output,minimum_pixels=10):
    root,output=Path(root),Path(output)
    if output.exists():raise FileExistsError('Choose a new output directory; existing artifacts are preserved.')
    config_path=root/'configs/phase4_final_evaluation.json'
    config=json.loads(config_path.read_text(encoding='utf-8'))
    if sha256_file(config_path)!='34ba2ece90ca8873b877815325c7decc2f40ecdad295ac2f4c264245061af387':
        raise ValueError('Frozen detector selection changed.')
    manifest_path=root/config['manifest']
    if sha256_file(manifest_path)!=config['source_manifest_sha256']:
        raise ValueError('Frozen manifest changed.')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    preview=root/'data/derived/zurich_city_04_e/phase3/preview_50ms.npz'
    row,arrays,correspondence=verify_correspondence(root,manifest,preview)
    descriptor=next(d for d in config['detectors'] if d['model']=='fasterrcnn_mobilenet_v3_large_fpn')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model,provenance=load_selected_model(root,archive_path,descriptor,'cpu')
    dataset=ModFrameDataset(manifest_path,'train',c_max=12,window_us=10000,tau_us=10000,require_rgb=False)
    index=next(i for i,r in enumerate(dataset.rows) if r['sequence']==row['sequence'] and r['annotation_index']==row['annotation_index'])
    frame,_=dataset[index]
    with torch.inference_mode():prediction=model([frame])[0]
    selected=(prediction['scores']>=descriptor['score_threshold'])
    boxes=prediction['boxes'][selected].cpu().numpy();scores=prediction['scores'][selected].cpu().numpy()
    gt_boxes=load_mod_boxes(row['annotation_path'])
    reports=[]
    for kind,values in (('detector',boxes),('annotation',gt_boxes)):
        stats=box_depth_statistics(values,arrays['depth'],arrays['depth_valid'],arrays['depth_gt'],
                                   arrays['depth_gt_valid'],minimum_pixels=minimum_pixels)
        for i,stat in enumerate(stats):
            reports.append({'roi_origin':kind,'roi_index':i,'score':float(scores[i]) if kind=='detector' else None,**stat})
    output.mkdir(parents=True,exist_ok=False)
    (output/'rois.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (output/'rois.csv').open('x',encoding='utf-8',newline='') as stream:
        if reports:
            writer=csv.DictWriter(stream,fieldnames=list(reports[0]));writer.writeheader();writer.writerows(reports)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    axes[0].imshow(frame.numpy().transpose(1,2,0))
    image=axes[1].imshow(np.where(arrays['depth_valid'],arrays['depth'],np.nan),cmap='turbo_r',vmin=0,vmax=100)
    fig.colorbar(image,ax=axes[1],label='Z (m), display only: 0–100')
    for stat in reports:
        x1,y1,x2,y2=stat['box_xyxy'];kind=stat['roi_origin']
        color='lime' if kind=='annotation' else 'orange'
        z=stat['pred_median_z_m'];label=('G' if kind=='annotation' else 'P')+str(stat['roi_index'])
        label+=': '+(f'{z:.1f} m' if z is not None else 'Z undefined')
        for ax in axes:
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linewidth=1))
            ax.text(x1,y1,label,color=color,fontsize=7,backgroundcolor=(0,0,0,.6))
    axes[0].set_title('Events 10 ms · annotations green / detections orange')
    axes[1].set_title('Archived stereo 50 ms · same endpoint and left frame')
    for ax in axes:ax.set_xlim(0,640);ax.set_ylim(480,0);ax.set_axis_off()
    fig.suptitle('TRAIN prototype · zurich_city_04_e · '+str(correspondence['end_us'])+' µs')
    fig.savefig(output/'demo_box_depth.png',dpi=150);plt.close(fig)
    report={'status':'COMPLETE_SINGLE_TRAIN_FRAME_PROTOTYPE','created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Single training-frame demonstrator; not held-out detection/depth performance.',
        'correspondence':correspondence,'selected_detector':provenance,'detector_frames':1,
        'detection_window_us':10000,'stereo_window_us':int(arrays['window_us']),
        'score_threshold':descriptor['score_threshold'],'predicted_box_count':len(boxes),'GT_box_count':len(gt_boxes),
        'same_roi_depth_comparison':True,'minimum_valid_pixels':minimum_pixels,'ROI_pixel_rule':'half-open box contains pixel centers x+.5,y+.5',
        'depth_reference':'Derived from disparity GT with same Q, not independent sensor Z',
        'foreground_segmentation':False,'new_training':False,'official_test_evaluated':False,
        'source_sha256':{str(p.relative_to(root)):sha256_file(p) for p in (preview,config_path,manifest_path,root/'src/pfe_events/depth.py',Path(__file__))},
        'output_sha256':{p.name:sha256_file(p) for p in output.iterdir() if p.is_file()}}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'detections':len(boxes),'GT_boxes':len(gt_boxes)}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--archive',type=Path,default=Path('archives/fasterrcnn_trial.zip'))
    parser.add_argument('--output',type=Path,default=ROOT/'results/metrics/priority_box_depth_20261116')
    parser.add_argument('--minimum-pixels',type=int,default=10)
    args=parser.parse_args();run(args.root,args.archive,args.output,args.minimum_pixels)
