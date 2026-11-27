"""Stage an approved detector trial and verify a real Colab CUDA runtime."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import zipfile


CHUNK_BYTES = 8 * 1024**2
PATH_KEYS = ("annotation_path", "event_path", "rectify_map_path", "rgb_path")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_destination(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise ValueError("Expected a portable relative POSIX path")
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts or relative != path.as_posix():
        raise ValueError("Archive path must be canonical and stay inside the data root")
    root = Path(root).resolve()
    destination = root.joinpath(*path.parts).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Destination escapes the data root")
    return destination


def _check_cached_input(destination, item):
    if not destination.is_file() or destination.stat().st_size != item["bytes"]:
        raise ValueError(f"Existing input has a different type or size: {destination}")
    if sha256_file(destination) != item["sha256"]:
        raise ValueError(f"Existing input differs from its verified SHA256: {destination}")


def _extract_input(archive, info, destination, item):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    digest = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".pfe-", suffix=".partial",
                                         delete=False) as output:
            temporary = Path(output.name)
            with archive.open(info) as source:
                for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                    digest.update(block)
                    output.write(block)
        if temporary.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f'Input checksum mismatch: {item["path"]}')
        try:
            # Windows rename already refuses to overwrite an existing file.
            if os.name == "nt":
                temporary.rename(destination)
            else:
                os.link(temporary, destination)
        except FileExistsError:
            _check_cached_input(destination, item)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stage_data(archive_path, data_root, file_manifest, *, reserve_bytes=2 * 1024**3):
    """Extract exactly the listed inputs, checking sizes and SHA256, ZIP64-safe."""
    archive_path = Path(archive_path)
    data_root = Path(data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    entries = file_manifest["files"]
    destinations = {item["path"]: safe_destination(data_root, item["path"]) for item in entries}
    if len(set(destinations.values())) != len(entries):
        raise ValueError("Duplicate data manifest destinations")
    pending = []
    for item in entries:
        destination = destinations[item["path"]]
        if destination.exists():
            _check_cached_input(destination, item)
        else:
            pending.append(item)
    needed = sum(item["bytes"] for item in pending) + reserve_bytes
    if shutil.disk_usage(data_root).free < needed:
        raise RuntimeError(f"Not enough local disk: need {needed:,} additional bytes")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(entries) or set(names) != destinations.keys():
            raise ValueError("Data ZIP members do not match the explicit file manifest")
        for item in entries:
            info = archive.getinfo(item["path"])
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Only regular files are accepted")
            if info.file_size != item["bytes"]:
                raise ValueError(f"ZIP member size differs from manifest: {info.filename}")
        for number, item in enumerate(pending, 1):
            name = item["path"]
            info = archive.getinfo(name)
            _extract_input(archive, info, destinations[name], item)
            if number % 500 == 0 or info.file_size > 1024**3:
                print(f"Staged {number}/{len(pending)} new files: {name}", flush=True)
    return {
        "files": len(entries),
        "verified_bytes": sum(item["bytes"] for item in entries),
        "archive_path": str(archive_path.resolve()),
        "data_root": str(data_root),
        "file_manifest_sha256": hashlib.sha256(json.dumps(file_manifest, sort_keys=True).encode()).hexdigest(),
    }


def rebase_manifest(portable,data_root,destination,*,allowed_splits=('train','validation')):
    if (not isinstance(allowed_splits, (tuple, list)) or not allowed_splits
            or not set(allowed_splits).issubset({'train', 'validation', 'test'})):
        raise ValueError('Expected an explicit nonempty list of supported splits')
    rows=[]
    for original in portable['rows']:
        if original['split'] not in allowed_splits:
            raise ValueError('Manifest contains a split outside the requested staging scope')
        row=dict(original)
        for key in PATH_KEYS:
            row[key]=str(safe_destination(data_root,row[key]))
        rows.append(row)
    manifest={**portable,'path_style':'absolute_runtime_paths','rows':rows}
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(manifest,indent=1)+'\n',encoding='utf-8')
    return manifest


def prepare_runtime(root,data_zip,data_root,run_dir,*,model="ssdlite320",learning_rate=0.005):
    root=Path(root).resolve()
    runtime = root / 'runtime'
    runtime.mkdir(exist_ok=True)
    config_path = runtime / 'config.json'
    approval_path = runtime / 'checkpoint3.json'
    # Invalidate a previous preflight even if reading settings or importing fails.
    config_path.unlink(missing_ok=True)
    approval_path.unlink(missing_ok=True)
    config = json.loads((root / 'configs/phase4_detection.json').read_text(encoding='utf-8'))
    approval = json.loads((root / 'docs/CHECKPOINT_3.json').read_text(encoding='utf-8'))
    config.update(training_enabled=False, gpu_resources_verified=False)
    approval.update(training_enabled=False, gpu_resources_verified=False)
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    approval_path.write_text(json.dumps(approval, indent=2) + '\n', encoding='utf-8')
    faster_rcnn = model != "ssdlite320"
    if not faster_rcnn:
        if learning_rate not in (0.005, 0.001):
            raise ValueError('The authorized SSDLite learning rates are 0.005 and 0.001')
        if learning_rate == 0.001:
            planned = config.get('planned_training', {}).get('second_trial')
            authorized = approval.get('training_authorization', {}).get('second_trial', {})
            if (not planned or planned.get('learning_rate') != learning_rate
                    or authorized.get('authorized_by') != 'student' or not authorized.get('client_date')
                    or authorized.get('settings') != planned):
                raise RuntimeError('Explicit student authorization is required for the 0.001 trial')

    sys.path.insert(0,str(root/'src'))
    if faster_rcnn:
        from pfe_events.detection_training import FASTER_RCNN, require_fasterrcnn_trial

        if model != FASTER_RCNN:
            raise ValueError(f"Expected model ssdlite320 or {FASTER_RCNN}")
        require_fasterrcnn_trial(config, approval, learning_rate)

    import torch
    import torchvision
    from pycocotools import mask as coco_mask
    from torchvision.ops import nms
    from pfe_events.detection_models import build_detector
    from pfe_events.mod_data import ModFrameDataset

    # Fail before copying eleven GB if this session has no working CUDA GPU.
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime in Colab before this cell')
    if not callable(coco_mask.iou):
        raise RuntimeError('pycocotools is required for validation AP50')
    device=torch.device('cuda')
    boxes=torch.tensor([[0.,0.,10.,10.]],device=device)
    if nms(boxes,torch.tensor([.5],device=device),.5).tolist()!=[0]:
        raise RuntimeError('torchvision CUDA NMS is not functional; preserve a compatible torch/torchvision pair')
    if approval['status']!='APPROVED' or approval['approved_by']!='student':
        raise RuntimeError('Student Checkpoint 3 approval is required')
    file_manifest=json.loads((root/'data_files_manifest.json').read_text())
    portable=json.loads((root/'portable_manifest.json').read_text())
    if file_manifest['source_manifest_sha256'] != portable['upstream_manifest_sha256']:
        raise ValueError('The data and portable manifest refer to different source inputs')
    output = Path(run_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    minimum_output_mib = 512 if faster_rcnn else 256
    if shutil.disk_usage(output.parent).free < minimum_output_mib * 1024**2:
        raise RuntimeError(f'The mounted output filesystem needs at least {minimum_output_mib} MiB of reported free space')
    staging=stage_data(data_zip,data_root,file_manifest)
    manifest_path=runtime/'manifest.json'
    rebase_manifest(portable,data_root,manifest_path)
    config['dataset_root']=str(Path(data_root).resolve())
    config['manifest']=str(manifest_path)
    dataset=ModFrameDataset(manifest_path,'train',c_max=config['event_representation']['c_max'],
                            window_us=config['event_representation']['window_us'],
                            tau_us=config['event_representation']['tau_us'],require_rgb=False)
    image,target=dataset[0]
    if image.shape!=(3,480,640) or not bool(torch.isfinite(image).all()):
        raise RuntimeError('Real HDF5 decoding/event-frame check failed')
    config['backbone_cache'] = str(root / 'model_cache')
    torch.hub.set_dir(config['backbone_cache'])
    weights=json.loads((root/'weights_info.json').read_text())
    weight_path=root/weights['cache_file']
    if sha256_file(weight_path)!=weights['sha256']: raise RuntimeError('Official backbone cache checksum mismatch')
    torch.manual_seed(config['seed'])
    model_config = config['models'][model]
    detector=build_detector(model,pretrained_backbone=True,
                            trainable_backbone_layers=model_config['planned_trainable_backbone_layers'],
                            score_thresh=model_config['ap_score_threshold']).to(device)
    if faster_rcnn and (tuple(detector.transform.min_size) != (480,) or detector.transform.max_size != 640
                        or detector.transform.fixed_size is not None):
        raise RuntimeError('Faster R-CNN must preserve the 480x640 event-frame resolution')
    detector.train()
    images=[image.to(device),torch.zeros_like(image,device=device)]
    targets=[{key:value.to(device) for key,value in target.items()},
             {'boxes':torch.empty((0,4),device=device),'labels':torch.empty((0,),dtype=torch.int64,device=device)}]
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): losses=detector(images,targets)
    torch.cuda.synchronize()
    if not losses or not all(value.is_cuda and bool(torch.isfinite(value)) for value in losses.values()):
        raise RuntimeError('Real CUDA detector forward did not return finite CUDA losses')
    eval_probe = {}
    peak_scope = 'batch2 no-grad forward only; not a full training peak'
    if faster_rcnn:
        detector.eval()
        with torch.inference_mode():
            prediction, = detector([images[0]])
        pred_boxes, scores, labels = (prediction[key] for key in ('boxes', 'scores', 'labels'))
        bounds = pred_boxes.new_tensor([640, 480, 640, 480])
        if (pred_boxes.shape != (len(scores), 4) or scores.shape != labels.shape
                or not all(value.is_cuda and bool(torch.isfinite(value).all()) for value in prediction.values())
                or not bool(((pred_boxes >= 0) & (pred_boxes <= bounds)).all())):
            raise RuntimeError('Faster R-CNN CUDA eval forward returned invalid native predictions')
        torch.cuda.synchronize()
        eval_probe = {'cuda_eval_forward_ok': True, 'eval_prediction_count': len(scores)}
        peak_scope = 'batch 2 train-mode and batch 1 eval-mode forward peak without gradients'
        del prediction, pred_boxes, scores, labels, bounds
    free,total=torch.cuda.mem_get_info()
    probe={'source_status':'REAL_COLAB_GPU_AND_DATA_PREFLIGHT','created_utc':datetime.now(timezone.utc).isoformat(),
           'model':model,'model_input_size':model_config['effective_resolution'],
           'gpu_name':torch.cuda.get_device_name(),'gpu_total_bytes':total,'gpu_free_after_probe_bytes':free,
           'forward_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
           'forward_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
           'peak_scope':peak_scope,
           'torch':torch.__version__,'torchvision':torchvision.__version__,'compiled_cuda':torch.version.cuda,
           'cuda_nms_ok':True,'real_hdf5_window_ok':True,'finite_cuda_losses':True,
           'local_disk_free_bytes':shutil.disk_usage(data_root).free,'staging':staging,
           'manifest_sha256':sha256_file(manifest_path),'learning_rate':learning_rate,
           'optimizer_updates':0,'backward_calls':0,**eval_probe}
    del detector,images,targets,losses
    torch.cuda.empty_cache()
    probe['drive_disk_free_bytes_reported_by_runtime']=shutil.disk_usage(output.parent).free
    probe['drive_disk_minimum_bytes']=minimum_output_mib * 1024**2
    probe['drive_space_scope']='Filesystem report from mounted Drive; not proof of account quota'
    if probe['drive_disk_free_bytes_reported_by_runtime'] < probe['drive_disk_minimum_bytes']:
        raise RuntimeError(f'The mounted output filesystem needs at least {minimum_output_mib} MiB of reported free space')
    evidence_path = output.parent / f'{output.name}_gpu_preflight.json'
    evidence_path.write_text(json.dumps(probe,indent=2)+'\n')
    approval.update(training_enabled=True, gpu_resources_verified=True,
                    gpu_evidence_ref=str(evidence_path), gpu_manifest_sha256=probe['manifest_sha256'],
                    gpu_model=model, gpu_learning_rate=learning_rate, blocking_items=[])
    config['training_enabled']=True
    config['gpu_resources_verified']=True
    approval_path.write_text(json.dumps(approval, indent=2) + '\n', encoding='utf-8')
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key:probe[key] for key in ('model','gpu_name','gpu_total_bytes','gpu_free_after_probe_bytes',
                                              'forward_peak_allocated_bytes','local_disk_free_bytes')},indent=2))
    return probe


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data-zip',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=Path('/content/dsec_mod'))
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--model', default='ssdlite320',
                        help='ssdlite320 or fasterrcnn_mobilenet_v3_large_fpn')
    parser.add_argument('--lr', type=float, choices=(0.005, 0.001), default=0.005)
    args=parser.parse_args()
    prepare_runtime(args.root,args.data_zip,args.data_root,args.run_dir,model=args.model,learning_rate=args.lr)
