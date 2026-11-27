"""Render the saved box-depth prototype with readable zooms; no detector forward."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from colab_setup import sha256_file
from pfe_events.mod_data import ModFrameDataset


def plot(folder):
    folder=Path(folder)
    destination=folder/'demo_box_depth_zoom.png'
    if destination.exists():raise FileExistsError('Choose a fresh prototype output folder.')
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    rows=json.loads((folder/'rois.json').read_text(encoding='utf-8'))
    config=json.loads((ROOT/'configs/phase4_final_evaluation.json').read_text(encoding='utf-8'))
    manifest=ROOT/config['manifest']
    if sha256_file(manifest)!=config['source_manifest_sha256']:raise ValueError('Manifest differs.')
    dataset=ModFrameDataset(manifest,'train',c_max=12,window_us=10000,tau_us=10000,require_rgb=False)
    info=report['correspondence']
    index=next(i for i,r in enumerate(dataset.rows) if r['sequence']==info['sequence'] and r['annotation_index']==info['annotation_index'] and r['t_end_us']==info['end_us'])
    image=dataset[index][0].numpy().transpose(1,2,0)
    with np.load(ROOT/'data/derived/zurich_city_04_e/phase3/preview_50ms.npz',allow_pickle=False) as z:
        if int(z['end_us'])!=info['end_us']:raise ValueError('Preview timestamp differs.')
        depth=np.where(z['depth_valid'],z['depth'],np.nan)
    boxes=np.asarray([r['box_xyxy'] for r in rows])
    x0=max(0,int(np.floor(boxes[:,0].min()))-40);x1=min(640,int(np.ceil(boxes[:,2].max()))+40)
    y0=max(0,int(np.floor(boxes[:,1].min()))-35);y1=min(480,int(np.ceil(boxes[:,3].max()))+35)
    fig=plt.figure(figsize=(15,7),layout='constrained')
    grid=fig.add_gridspec(2,3,height_ratios=[4,1.35])
    axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
    axes[0].imshow(image,extent=(0,640,480,0));axes[0].set_title('10 ms events · full left view')
    axes[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='white',linestyle='--'))
    axes[1].imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0));axes[1].set_title('Same event frame · box zoom')
    heat=axes[2].imshow(depth[y0:y1,x0:x1],extent=(x0,x1,y1,y0),cmap='turbo_r',vmin=0,vmax=100)
    axes[2].set_title('50 ms stereo Z · identical endpoint')
    fig.colorbar(heat,ax=axes[2],label='Z (m); display clipped at 100')
    for row in rows:
        x,y,xx,yy=row['box_xyxy'];name=('P' if row['roi_origin']=='detector' else 'G')+str(row['roi_index'])
        color='#ff9f1c' if row['roi_origin']=='detector' else '#42ed6a'
        for ax in axes:
            ax.add_patch(Rectangle((x,y),xx-x,yy-y,fill=False,edgecolor=color,linewidth=1.4))
        # Leaders keep labels away from the three neighboring boxes.
        anchor=(xx,y) if row['roi_origin']=='detector' else (x,y)
        tx=x1-5 if row['roi_origin']=='detector' else x0+5
        ty=y0+15+row['roi_index']*19
        for ax in axes[1:]:
            ax.annotate(name,xy=anchor,xytext=(tx,ty),color=color,fontsize=10,
                        ha='right' if row['roi_origin']=='detector' else 'left',
                        arrowprops={'arrowstyle':'-','color':color,'lw':.8},
                        bbox={'facecolor':'black','alpha':.7,'pad':2,'edgecolor':'none'})
    for ax in axes:ax.set_axis_off()
    table_ax=fig.add_subplot(grid[1,:]);table_ax.axis('off')
    def number(x):return 'undefined' if x is None else f'{x:.2f}'
    data=[]
    for row in rows:
        name=('P' if row['roi_origin']=='detector' else 'G')+str(row['roi_index'])
        data.append([name,row['roi_origin'],number(row['pred_median_z_m']),number(row['pred_valid_roi_pct'])+'%',
                     str(row['common_valid_count']),number(row['common_mae_z_m'])])
    table_ax.table(cellText=data,colLabels=['ROI','Source','Predicted median Z (m)','Predicted support / ROI','Paired pixels','Same-ROI depth MAE (m)'],loc='center',cellLoc='center',bbox=[0,.05,1,.9])
    fig.suptitle('TRAIN prototype · zurich_city_04_e · t_end='+str(info['end_us'])+' µs\nOrange: detection · green: annotations · GT depth derived from disparity; no held-out performance',fontsize=12)
    fig.savefig(destination,dpi=150);plt.close(fig)
    proof={'status':'RENDERED_FROM_ARCHIVED_ROIS','source_report_sha256':sha256_file(folder/'report.json'),
           'rois_sha256':sha256_file(folder/'rois.json'),'figure_sha256':sha256_file(destination),
           'script_sha256':sha256_file(Path(__file__)),'new_detector_forward':False,'training_executed':False}
    (folder/'figure_verification.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'results/metrics/priority_box_depth_20261116')
    plot(parser.parse_args().folder)
