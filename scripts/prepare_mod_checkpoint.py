"""Fit train-only preprocessing and draw real MOD checkpoint examples, no training."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    from pfe_events.mod_data import ModFrameDataset, fit_c_max, load_mod_boxes
    from pfe_events.io import read_dsec_window, load_rectify_map
    from pfe_events.rectification import rectify_events
    from pfe_events.representations import event_counts
    from pfe_events.detection_baseline import detect_active_regions

    config_path=root/'configs/phase4_detection.json'
    config=json.loads(config_path.read_text())
    if config['training_enabled'] is not False:
        raise RuntimeError('Checkpoint preparation requires training_enabled=false')
    manifest_path=root/'data/derived/dsec_mod/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    window=config['event_representation']['window_us']
    normalization=fit_c_max(manifest_path,percentile=99.5,samples_per_sequence=3,window_us=window)
    normalization['scope_note']='Estimate from three predetermined windows in each of the ten train sequences; not all train frames.'
    (root/'results/reports/dsec_mod_train_normalization.json').write_text(json.dumps(normalization,indent=2)+'\n')
    print(json.dumps({'stage':'train_normalization','c_max':normalization['c_max'],
                      'windows':len(normalization['selected_samples']),'fit_sequences':normalization['fit_sequences']}),flush=True)
    areas=[]
    first_empty=None
    for row in manifest['rows']:
        if row['split']!='train':
            continue
        boxes=load_mod_boxes(row['annotation_path'])
        if not len(boxes) and first_empty is None:
            first_empty=row
        areas.extend(np.prod(boxes[:,2:]-boxes[:,:2],axis=1).tolist())
    if not areas:
        raise RuntimeError('Training GT areas are empty')
    thresholds=np.percentile(areas,[100/3,200/3],method='higher')
    area_bins={'source_status':'REAL_TRAIN_GT_ONLY','manifest_sha256':manifest_sha,
               'fit_split':'train','units':'native_rectified_event_pixels_squared',
               'quantiles':[1/3,2/3],'method':'higher','thresholds':thresholds.tolist(),
               'train_gt_box_count':len(areas),
               'intervals':['small: area<=q1','medium: q1<area<=q2','large: area>q2'],
               'held_out_gt_used':False}
    (root/'results/reports/dsec_mod_train_area_bins.json').write_text(json.dumps(area_bins,indent=2)+'\n')
    config['event_representation'].update(c_max=normalization['c_max'],c_max_status='FIXED_FROM_TRAIN_ONLY_30_PREDECLARED_WINDOWS',
                                         normalization_evidence_ref='results/reports/dsec_mod_train_normalization.json')
    config.update(real_data_status='PREPARED_FROM_LOCAL_STUDENT_APPROVED_COPY',
                  raw_dataset_reader='pfe_events.mod_data.ModFrameDataset',
                  manifest='data/derived/dsec_mod/manifest.json',
                  temporal_alignment_ref='results/reports/dsec_mod_temporal_alignment.json')
    config['evaluation']['box_size_bins']={'train_area_tertiles_px2':thresholds.tolist(),
                                          'provenance_ref':'results/reports/dsec_mod_train_area_bins.json'}
    config_path.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    config_snapshot=root/'results/reports/phase4_preparation_config_snapshot.json'
    config_snapshot.write_bytes(config_path.read_bytes())

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    requested=[('zurich_city_04_e',134),('zurich_city_01_e',995),('zurich_city_00_a',469)]
    if first_empty is not None:
        requested.append((first_empty['sequence'],first_empty['annotation_index']))
    datasets={split:ModFrameDataset(manifest_path,split,c_max=normalization['c_max'],window_us=window,
                                     tau_us=config['event_representation']['tau_us']) for split in ('train','validation','test')}
    figure,axes=plt.subplots(len(requested),3,figsize=(15,4.1*len(requested)),layout='constrained')
    examples=[]
    def rectangles(axis,boxes,color,style='-'):
        for x1,y1,x2,y2 in boxes:
            axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linestyle=style,linewidth=1.1))
    for plot_row,(name,index) in enumerate(requested):
        row=next(value for value in manifest['rows'] if value['sequence']==name and value['annotation_index']==index)
        dataset=datasets[row['split']]
        position=next(i for i,value in enumerate(dataset.rows) if value['sequence']==name and value['annotation_index']==index)
        image,target=dataset[position]
        frame=image.numpy()
        boxes=target['boxes'].numpy()
        events=read_dsec_window(row['event_path'],row['t_end_us']-window,row['t_end_us'])
        events,stats=rectify_events(events,load_rectify_map(row['rectify_map_path']))
        counts=event_counts(events)
        active=detect_active_regions(counts,**{key:config['baseline'][key] for key in ('min_count','min_area','morph_kernel')})
        rgb=np.asarray(Image.open(row['rgb_path']).convert('RGB'))
        axes[plot_row,0].imshow(rgb)
        rectangles(axes[plot_row,0],boxes,'lime')
        event_rgb=np.stack((frame[0],frame[2]*.35,frame[1]),axis=-1)
        axes[plot_row,1].imshow(event_rgb)
        rectangles(axes[plot_row,1],boxes,'lime')
        axes[plot_row,2].imshow(counts.sum(axis=0),cmap='gray',vmin=0,vmax=normalization['c_max'])
        rectangles(axes[plot_row,2],boxes,'lime')
        rectangles(axes[plot_row,2],active['boxes'],'orange','--')
        axes[plot_row,0].set_title(f'{name}/{index:06d} — {row["split"]}\nRGB MOD + GT ({len(boxes)} boîtes)')
        axes[plot_row,1].set_title(f'Event Frame rectifié + même GT\n[{row["t_end_us"]-window}, {row["t_end_us"]}) µs')
        axes[plot_row,2].set_title(f'GT vert / régions actives orange\n{len(active["boxes"])} propositions, paramètres provisoires')
        for axis in axes[plot_row]:
            axis.set_xlim(0,640);axis.set_ylim(480,0);axis.set_xlabel('x (px)');axis.set_ylabel('y (px)')
        examples.append({'sequence':name,'split':row['split'],'annotation_index':index,
                         'original_image_index':row['original_image_index'],'start_us':row['t_end_us']-window,
                         'end_us':row['t_end_us'],'event_count':len(events['t']),'rectification':stats,
                         'boxes':boxes.tolist(),'labels':target['labels'].tolist(),'boxes_dtype':str(target['boxes'].dtype),
                         'labels_dtype':str(target['labels'].dtype),'frame_shape':list(image.shape),'frame_dtype':str(image.dtype),
                         'frame_min':float(image.min()),'frame_max':float(image.max()),
                         'active_region_proposals':len(active['boxes'])})
    figure.suptitle(f'DSEC-MOD RÉEL — Checkpoint 3 avant entraînement\n'
                    f'Fenêtre {window/1000:g} ms ; c_max={normalization["c_max"]:g} fixé sur train ; tau={config["event_representation"]["tau_us"]:g} µs ; aucun modèle DL entraîné',fontsize=14)
    output=root/'results/figures/phase4_gt_event_frames_real.png'
    figure.savefig(output,dpi=125);plt.close(figure)
    # Save only a few representative normalized frames, never the whole dataset.
    preview=root/'data/derived/dsec_mod/checkpoint_examples.npz'
    representative=examples[0]
    dataset=datasets['train']
    position=next(i for i,value in enumerate(dataset.rows) if value['sequence']==representative['sequence'] and value['annotation_index']==representative['annotation_index'])
    frame,target=dataset[position]
    np.savez_compressed(preview,frame=frame.numpy(),boxes=target['boxes'].numpy(),labels=target['labels'].numpy())
    report={'source_status':'DSEC_MOD_REAL_CHECKPOINT_PREPARATION_NOT_TRAINING',
            'created_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':manifest_sha,
            'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'config_snapshot_ref':'results/reports/phase4_preparation_config_snapshot.json',
            'normalization_ref':'results/reports/dsec_mod_train_normalization.json',
            'area_bins_ref':'results/reports/dsec_mod_train_area_bins.json',
            'dataset_rows':{split:len(dataset) for split,dataset in datasets.items()},
            'figure':output.relative_to(root).as_posix(),'examples':examples,
            'preview_arrays':preview.relative_to(root).as_posix(),
            'optimizer_updates':0,'backward_calls':0,'detector_training_started':False,
            'actual_detection_benchmark':'NOT_RUN',
            'note':'Real GT/event-frame preparation and fixed-parameter active-region illustrations only. No detection AP or trained-model predictions are reported.'}
    (root/'results/reports/phase4_real_preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'stage':'complete','figure':report['figure'],'examples':len(examples),
                      'area_thresholds_px2':thresholds.tolist(),'optimizer_updates':0}),flush=True)


if __name__=='__main__':
    main()
