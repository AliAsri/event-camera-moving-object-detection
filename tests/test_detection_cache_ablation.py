"""SYNTHETIC_TEST_ONLY: paired cache timing and provenance guards, no model weights."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def module(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("cache_pipeline_test", scripts/"benchmark_detection_cache_ablation.py")
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def records(module):
    return [{"method":"synthetic_detector", "device":"cpu", "mode":mode, "split":"validation",
             "sequence":"synthetic", "annotation_index":index, "cycle":cycle, "window_us":10000,
             "parity_sha256":f"pair-{index}-{cycle}", **{stage:1. for stage in module.STAGES}}
            for index in range(2) for cycle in range(1,3) for mode in module.MODES]


def test_summary_pools_complete_request_totals_not_stage_quantiles(module):
    rows=records(module)
    for row in rows:
        row['total_calc_ms']=4. if row['annotation_index']==0 else 8.
    summary=module.summarize(rows,2,2,10)
    totals=[r for r in summary if r['stage']=='total_calc_ms']
    assert len(totals)==2 and all(r['median_ms']==6. and r['p95_ms']==8. for r in totals)
    assert all(r['measurement_count']==4 for r in summary)


@pytest.mark.parametrize('defect',['missing','duplicate','mismatched_pair','test','window','nan','zero','bool_cycle'])
def test_incomplete_or_invalid_measurements_never_get_complete_summary(module,defect):
    rows=records(module)
    if defect=='missing':rows.pop()
    elif defect=='duplicate':rows[-1]=deepcopy(rows[0])
    elif defect=='mismatched_pair':rows[-1]['parity_sha256']='different'
    elif defect=='test':rows[-1]['split']='test'
    elif defect=='window':rows[-1]['window_us']=20000
    elif defect=='nan':rows[-1]['model_ms']=float('nan')
    elif defect=='zero':rows[-1]['model_ms']=0
    else:rows[0]['cycle']=True
    with pytest.raises(ValueError):module.summarize(rows,2,2,10)


def test_exact_arrays_dtypes_and_predictions_are_required(module):
    events={'x':np.array([0],dtype=np.uint16),'y':np.array([0],dtype=np.uint16),
            't':np.array([99],dtype=np.int64),'p':np.array([1],dtype=np.uint8)}
    prediction={'boxes':np.array([[0,0,1,1]],dtype=np.float32),'scores':np.array([.8],dtype=np.float32),
                'labels':np.array([1],dtype=np.int64)}
    result=(events,deepcopy(events),np.ones((3,2,2),dtype=np.float32),prediction,{'dropped_count':0})
    copy=deepcopy(result)
    module.require_equal(result,copy)
    assert module.parity_signature(result)==module.parity_signature(copy)
    copy[3]['scores'][0]=.7
    with pytest.raises(ValueError):module.require_equal(result,copy)
    copy=deepcopy(result);copy[0]['x']=copy[0]['x'].astype(np.int64)
    with pytest.raises(ValueError):module.require_equal(result,copy)


def test_same_native_representation_and_predictions_with_and_without_reader(module,monkeypatch):
    raw={'x':np.array([1,1],dtype=np.uint16),'y':np.array([1,1],dtype=np.uint16),
         't':np.array([91,99],dtype=np.int64),'p':np.array([0,1],dtype=np.uint8)}
    y,x=np.indices((3,4));mapping=np.stack((x,y),axis=-1).astype(np.float32)
    monkeypatch.setattr(module,'read_dsec_window',lambda *a:deepcopy(raw))
    monkeypatch.setattr(module,'load_rectify_map',lambda *a:mapping.copy())
    reader=SimpleNamespace(read_window=lambda *a:deepcopy(raw),load_map=lambda *a:mapping.copy())
    seen=[]
    def model(images):
        seen.append(images[0].clone())
        return [{'boxes':torch.tensor([[0.,0.,2.,2.]]),'scores':torch.tensor([.8]),'labels':torch.tensor([1])}]
    config={'image_size':[3,4],'event_representation':{'window_us':10,'c_max':12,'tau_us':10},
            'detectors':[{'model':'synthetic','score_threshold':.5}]}
    row={'event_path':'synthetic.h5','rectify_map_path':'synthetic_map.h5','t_end_us':100}
    left,plain=module.measure_pipeline(row,config,'synthetic',model,'cpu')
    right,cached=module.measure_pipeline(row,config,'synthetic',model,'cpu',reader)
    module.require_equal(left,right)
    assert torch.equal(seen[0],seen[1])
    assert plain['raw_event_count']==cached['raw_event_count']==2
    assert set(module.STAGES).issubset(plain)
    assert plain['estimated_effective_ms']==pytest.approx(plain['total_calc_ms']+.01)


def test_existing_output_refused_before_data_or_model_access(module,tmp_path,monkeypatch):
    monkeypatch.setattr(module,'load_inputs',lambda args:pytest.fail('Must preserve before any data access'))
    args=SimpleNamespace(sample_count=30,repeats=3,warmup=10,threads=2,methods=['ssdlite320'],output_dir=tmp_path)
    (tmp_path/'keep.txt').write_text('keep')
    with pytest.raises(FileExistsError):module.run(args)
    assert (tmp_path/'keep.txt').read_text()=='keep'


def test_changed_frozen_config_refused_before_dataset_read(module,tmp_path):
    config=tmp_path/'changed.json';config.write_text('{}')
    args=SimpleNamespace(root=tmp_path,config=config)
    with pytest.raises(ValueError,match='exact frozen'):module.load_inputs(args)


def test_sampling_rejects_any_held_out_row(module):
    with pytest.raises(ValueError,match='validation'):
        module.native.select_samples([{'split':'test'}],1,1,42)


def test_colab_notebook_uses_paired_script_parser_and_no_training(module,monkeypatch,tmp_path):
    import ast
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('cache_notebook_builder',scripts/'build_colab_cache_latency.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    notebook=builder.build_notebook()
    code=[]
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            text=''.join(cell['source']);ast.parse(text);code.append(text)
            assert cell['execution_count'] is None and cell['outputs']==[]
    commands=[]
    namespace={'sys':SimpleNamespace(executable='python'),'PROJECT':tmp_path,
               'config_path':tmp_path/'config.json','manifest_path':tmp_path/'manifest.json',
               'inventory_path':tmp_path/'inventory.json','DATA_ROOT':tmp_path/'data',
               'DRIVE_FOLDER':tmp_path/'drive','OUTPUT_DIR':tmp_path/'outputs/gpu',
               'CPU_OUTPUT_DIR':tmp_path/'outputs/cpu','RUN_CPU_MODELS':True,
               'run_logged':lambda command,log:commands.append(command)}
    exec(next(s for s in code if 'common_command = [' in s),namespace)
    exec(next(s for s in code if s.startswith('if RUN_CPU_MODELS:')),namespace)
    assert len(commands)==2
    for command in commands:
        args=module.build_parser().parse_args(command[3:])
        assert args.methods==['ssdlite320','fasterrcnn_mobilenet_v3_large_fpn']
        assert args.sample_count==30 and args.repeats==3 and args.warmup==10
        assert command[2].endswith('benchmark_detection_cache_ablation.py')
    joined='\n'.join(code)
    assert 'RUN_CPU_MODELS = False' in joined
    assert 'train_detection.py' not in joined and '--train' not in joined
