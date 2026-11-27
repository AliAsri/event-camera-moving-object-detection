"""Offline synthetic preparation checks, never a DSEC-MOD experiment."""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

from .detection_baseline import detect_active_regions
from .detection_data import make_target
from .detection_metrics import evaluate_detection
from .detection_models import build_detector, detector_info
from .representations import quantize_uint8


STATUS='SYNTHETIC_TEST_ONLY'


def synthetic_fixture(c_max=5.0):
    """Build canonical arrays with explicit artificial boxes, not MOD columns."""
    counts=np.zeros((2,480,640),dtype=np.float32)
    boxes=np.array([[80,100,145,165],[360,220,450,300]],dtype=np.float32)
    counts[0,100:165,80:145]=4
    counts[1,100:165,80:145]=1
    counts[0,220:300,360:450]=1
    counts[1,220:300,360:450]=4
    counts[0,30:50,240:270]=3  # Artificial active region without a GT box.
    if not np.isfinite(c_max) or c_max<=0:
        raise ValueError('Synthetic c_max must be finite and positive.')
    frame=np.concatenate((np.minimum(counts,c_max)/c_max,
                          (counts.sum(axis=0)>0).astype(np.float32)[None]*np.float32(0.8)),axis=0)
    return counts,frame,boxes


def _render_baseline(root,counts,frame,boxes,prediction):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    axes[0].imshow(counts[0],cmap='Reds',vmin=0,vmax=5)
    axes[0].set_title('Comptes positifs synthétiques')
    axes[1].imshow(counts[1],cmap='Blues',vmin=0,vmax=5)
    axes[1].set_title('Comptes négatifs synthétiques')
    rgb=np.stack((frame[0],np.zeros_like(frame[0]),frame[1]),axis=-1)
    axes[2].imshow(quantize_uint8(rgb))
    for group,color,style in [(boxes,'lime','-'),(prediction['boxes'],'orange','--')]:
        for x1,y1,x2,y2 in group:
            axes[2].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,
                                       linewidth=1.6,linestyle=style))
    axes[2].set_title('GT synthétique vert / régions actives orange')
    for axis in axes:
        axis.set_xlim(0,639);axis.set_ylim(479,0)
        axis.set_xlabel('x (pixel)');axis.set_ylabel('y (pixel)')
    figure.suptitle(f'{STATUS} — préparation logicielle, AUCUNE donnée DSEC-MOD\n'
                    'Boîtes artificielles ; région active supplémentaire non annotée ; aucun détecteur DL entraîné')
    path=root/'results/figures/phase4_baseline_synthetic.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(path,dpi=120)
    plt.close(figure)
    return path


def run_pretraining_checks(project_root):
    """Check baseline and native detector forwards with zero optimizer steps."""
    root=Path(project_root).resolve()
    config_bytes=(root/'configs/phase4_detection.json').read_bytes()
    config=json.loads(config_bytes)
    if config['training_enabled'] is not False:
        raise RuntimeError('This preparation runner requires training_enabled=false.')
    seed=config['seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    counts,frame,boxes=synthetic_fixture(config['synthetic_smoke']['c_max'])
    baseline=detect_active_regions(counts,**{key:config['baseline'][key] for key in ('min_count','min_area','morph_kernel')})
    metrics=evaluate_detection(
        [baseline],[{'boxes':boxes}],
        score_threshold=config['synthetic_smoke']['operational_score_threshold'],
        ap_score_threshold=config['evaluation']['ap_score_threshold'],
        iou_threshold=config['evaluation']['iou_threshold'],
    )
    figure=_render_baseline(root,counts,frame,boxes,baseline)
    profiles=[]
    for name in ('ssdlite320','fasterrcnn_mobilenet_v3_large_fpn'):
        torch.manual_seed(seed)
        started=time.perf_counter()
        model=build_detector(name,pretrained_backbone=False,
                             score_thresh=config['models'][name]['ap_score_threshold']).cpu()
        info=detector_info(model)
        image=torch.from_numpy(frame.copy())
        empty=torch.zeros_like(image)
        targets=[make_target(boxes),make_target([])]
        model.eval()
        with torch.inference_mode():
            transformed,_=model.transform([image],[make_target(boxes)])
            outputs=model([image])
        model.train()
        with torch.no_grad():
            losses=model([image,empty],targets)
        if not all(bool(torch.isfinite(value)) for value in losses.values()):
            raise ValueError('Nonfinite synthetic detector losses.')
        prediction=outputs[0]
        output_boxes=prediction['boxes']
        if (output_boxes.ndim!=2 or output_boxes.shape[1]!=4
                or not bool(torch.isfinite(output_boxes).all())
                or bool((output_boxes<0).any())
                or bool((output_boxes[:,0::2]>640).any())
                or bool((output_boxes[:,1::2]>480).any())):
            raise ValueError('Predictions must remain in native 640x480 coordinates.')
        profiles.append({
            'source_status':STATUS,'model':name,**info,
            'input_shape':[3,480,640],'transform_tensor_shape':list(transformed.tensors.shape),
            'transform_image_sizes':[list(size) for size in transformed.image_sizes],
            'eval_batch_size':1,'train_forward_batch_size':2,
            'train_forward_targets':['two_artificial_boxes','empty_boxes_(0,4)'],
            'losses':{key:float(value.detach()) for key,value in losses.items()},
            'eval_prediction_count':len(output_boxes),'eval_boxes_native_coordinates':True,
            'optimizer_updates':0,'backward_calls':0,'weights_downloaded':False,
            'smoke_elapsed_seconds':time.perf_counter()-started,
            'timing_scope':'diagnostic entire smoke run; not latency benchmark or training-duration estimate',
            'future_pretrained_parameter_count':'NOT_MEASURED',
            'future_gpu_epoch_duration':'NOT_ESTIMABLE_WITHOUT_REAL_DATA_AND_COLAB_GPU',
            'future_gpu_peak_memory':'NOT_MEASURED',
        })
        del model,outputs,losses,transformed
        gc.collect()
    report={
        'source_status':STATUS,'created_utc':datetime.now(timezone.utc).isoformat(),
        'real_dsec_mod_data_status':'NOT_RUN','checkpoint_3':config['checkpoint_3'],'training_enabled':False,
        'seed':seed,'git_hash':'not_available','python':platform.python_version(),
        'platform':platform.platform(),'cpu_processor':platform.processor(),'device':'cpu',
        'versions':{**{key:importlib.metadata.version(key) for key in ('numpy','torch','torchvision','pycocotools')},
                    'opencv':cv2.__version__},
        'config_ref':'configs/phase4_detection.json',
        'config_sha256':hashlib.sha256(config_bytes).hexdigest(),'models':profiles,
        'evaluation_thresholds':{
            'synthetic_operational':config['synthetic_smoke']['operational_score_threshold'],
            'AP50':config['evaluation']['ap_score_threshold'],
            'IoU_operational':config['evaluation']['iou_threshold'],
        },
        'synthetic_baseline':{'boxes':baseline['boxes'].tolist(),'scores':baseline['scores'].tolist(),
                              'labels':baseline['labels'].tolist(),'metric_example':metrics},
        'synthetic_annotation_example':{'schema':'INTERNAL_CANONICAL_NOT_A_MOD_CONVERSION',
                                        'boxes':boxes.tolist(),'labels':[1,1],'empty_boxes_shape':[0,4]},
        'figures':[figure.relative_to(root).as_posix()],
        'optimizer_updates':0,'backward_calls':0,
        'real_split':config['split']['status'],
        'real_split_usage':'NOT_USED_FOR_SYNTHETIC_CHECKS',
        'real_c_max':config['event_representation']['c_max'],
        'real_gt_overlays':('PREPARED_IN_SEPARATE_REAL_REPORT' if (root/'results/reports/phase4_real_preparation.json').is_file() else 'NOT_AVAILABLE'),
        'raw_mod_reader':config['raw_dataset_reader'],
        'note':'All boxes/losses/AP examples in this report are synthetic software checks, not DSEC-MOD results. Offline architecture counts can differ from the future pretrained-backbone models.'
    }
    output=root/'results/reports'
    output.mkdir(parents=True,exist_ok=True)
    (output/'phase4_pretraining_checks.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Run SYNTHETIC_TEST_ONLY detector preparation without training.')
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args=parser.parse_args()
    result=run_pretraining_checks(args.root)
    print(json.dumps({'source_status':STATUS,'checkpoint_3':result['checkpoint_3'],
                      'optimizer_updates':0,'models':[{'name':item['model'],'offline_num_parameters':item['num_parameters']} for item in result['models']],
                      'figures':result['figures']},indent=2))
