"""SYNTHETIC_TEST_ONLY: variant-aware validation and independent-seed summaries."""

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


@pytest.fixture
def evaluator():
    return module("controlled_validation_test", "evaluate_controlled_validation.py")


@pytest.fixture
def run_case(tmp_path, monkeypatch, evaluator):
    run = tmp_path / "run"; run.mkdir()
    trial, registry_sha = evaluator.controlled.load_trial(ROOT/"configs/controlled_detection_trials.json", "faster_small_anchors")
    config = {"dataset_root": "/content/dsec_mod", "backbone_cache": "/content/model_cache"}
    config_path = run / "run_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    weights = {"cache_file": "model_cache/checkpoints/synthetic.pth", "sha256": "b"*64}
    monkeypatch.setattr(evaluator.controlled, "approved_asset", lambda name: deepcopy(weights))
    payload = {"trial_id": "faster_small_anchors", "settings": trial,
               "registry_sha256": registry_sha, "config_sha256": evaluator.digest(config_path),
               "manifest_sha256": "m"*64, "upstream_manifest_sha256": evaluator.controlled.UPSTREAM_MANIFEST_SHA256,
               "embedded_asset_sha256": evaluator.controlled.EMBEDDED_SHA256,
               "backbone": {"filename": "synthetic.pth", "sha256": weights["sha256"]},
               "checkpoint3_sha256": "c"*64, "versions": {"torch": "SYNTHETIC_TEST_ONLY"},
               "code_sha256": {name:evaluator.digest(ROOT/name) for name in evaluator.TRAIN_CODE}}
    signature = sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    history = [{"epoch": i, "validation_AP50": ap, "selected_as_best": i in (1,2)}
               for i,ap in enumerate((.1,.3,.2,.25,.3),1)]
    state = {"format_version": 1, "run_signature": signature, "settings": trial, "completed_epoch": 5,
             "best_ap50": .3, "history": history, "model_state": {"weight":torch.tensor([1.])},
             "optimizer_state": {}, "rng_state": {}, "test_evaluation":"NOT_RUN"}
    torch.save(state, run/"last.pt")
    torch.save({**state,"completed_epoch":2,"history":history[:2]},run/"best.pt")
    with (run/"epochs.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    metadata={"source_status":"REAL_CONTROLLED_DSEC_MOD_TRAINING","run_signature":signature,
              **payload,"model":{"name":"SYNTHETIC_TEST_ONLY","controlled_variant":trial["variant"]},
              "test_evaluation":"NOT_RUN","sessions":[{"hardware":{"gpu_name":"SYNTHETIC_TEST_ONLY"}}]}
    (run/"run_metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    return run, metadata, state


def resign(run, metadata):
    payload={key:metadata[key] for key in module("resign_only", "evaluate_controlled_validation.py").PAYLOAD_KEYS}
    metadata["run_signature"]=sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    (run/"run_metadata.json").write_text(json.dumps(metadata),encoding="utf-8")


def test_complete_pair_selects_first_best_epoch_without_model_forward(run_case,evaluator):
    run,metadata,_=run_case
    loaded,_,best=evaluator.validate_run(run,ROOT/"configs/controlled_detection_trials.json")
    assert loaded==metadata and best["completed_epoch"]==2


@pytest.mark.parametrize("defect",["signature","settings","code","config","best","history","test","incomplete"])
def test_bad_run_evidence_rejected_before_model_build(run_case,evaluator,defect):
    run,metadata,state=run_case
    if defect=="signature":
        metadata["run_signature"]="wrong"
        (run/"run_metadata.json").write_text(json.dumps(metadata))
    elif defect=="settings":
        metadata["settings"]=deepcopy(metadata["settings"]);metadata["settings"]["seed"]=123
        resign(run,metadata)
    elif defect=="code":
        metadata["code_sha256"]=dict(metadata["code_sha256"]);metadata["code_sha256"]["src/pfe_events/detection_models.py"]="0"*64
        resign(run,metadata)
    elif defect=="config":(run/"run_config.json").write_text('{}')
    elif defect=="best":torch.save({**state,"completed_epoch":4,"history":state["history"][:4]},run/"best.pt")
    elif defect=="history":(run/"epochs.csv").write_text('epoch\n1\n')
    elif defect=="test":
        metadata["test_evaluation"]="RUN";(run/"run_metadata.json").write_text(json.dumps(metadata))
    elif defect=="incomplete":torch.save({**state,"completed_epoch":4,"history":state["history"][:4]},run/"last.pt")
    with pytest.raises(ValueError):evaluator.validate_run(run,ROOT/"configs/controlled_detection_trials.json")


def test_model_rebuild_uses_variant_and_strict_model_info(evaluator,monkeypatch,tmp_path):
    trial=evaluator.controlled.expected_trials()["faster_small_anchors"]
    model=torch.nn.Linear(1,1)
    metadata={"source_status":"REAL_CONTROLLED_DSEC_MOD_TRAINING","settings":trial,"backbone":{"sha256":"SYNTHETIC_TEST_ONLY"},
              "model":{"controlled_variant":trial["variant"]}}
    builder=Mock(return_value=model)
    monkeypatch.setattr(evaluator.controlled,"build_trial_model",builder)
    monkeypatch.setattr(evaluator.controlled,"backbone_provenance",lambda config:metadata["backbone"])
    monkeypatch.setattr(evaluator,"detector_info",lambda model:metadata["model"])
    checkpoint={"model_state":model.state_dict()}
    loaded,_=evaluator.load_variant_model(metadata,checkpoint,tmp_path,"cpu")
    builder.assert_called_once_with(trial)
    assert loaded is model and model.training is False
    monkeypatch.setattr(evaluator,"detector_info",lambda model:{"controlled_variant":{}})
    with pytest.raises(ValueError,match="anchors or transform"):
        evaluator.load_variant_model(metadata,checkpoint,tmp_path,"cpu")


def portable_fixture():
    rows=[]
    for i in (1,2):
        rows.append({"sequence":"zurich_city_00_a","split":"validation","annotation_index":i,"t_end_us":i*10000,
                     "annotation_path":f"seq/gt/{i}.txt","event_path":"seq/events.h5",
                     "rectify_map_path":"seq/map.h5","rgb_path":f"seq/rgb/{i}.png"})
    return {"source_status":"SYNTHETIC_TEST_ONLY","upstream_manifest_sha256":"upstream","rows":rows}


def test_manifest_rebase_preserves_source_identity_and_refuses_test(evaluator,tmp_path,monkeypatch):
    portable=portable_fixture()
    monkeypatch.setattr(evaluator,"EXPECTED_VALIDATION",2)
    monkeypatch.setattr(evaluator.controlled,"UPSTREAM_MANIFEST_SHA256","upstream")
    monkeypatch.setattr(evaluator.controlled,"approved_asset",lambda name:deepcopy(portable))
    expected=deepcopy(portable);expected["path_style"]="absolute_runtime_paths"
    for row in expected["rows"]:
        for key in ("annotation_path","event_path","rectify_map_path","rgb_path"):
            row[key]="/content/dsec_mod/"+row[key]
    source=tmp_path/"source.json";source.write_text(json.dumps(expected),encoding="utf-8")
    metadata={"manifest_sha256":evaluator.digest(source)}
    replay,rows=evaluator.validation_manifest(source,metadata,{"dataset_root":"/content/dsec_mod"},tmp_path/"data")
    assert all(str(tmp_path/"data") in row["annotation_path"] for row in rows)
    assert rows[0]["t_end_us"]==10000 and replay["source_status"]=="SYNTHETIC_TEST_ONLY"
    expected["rows"][0]["split"]="test";source.write_text(json.dumps(expected))
    metadata["manifest_sha256"]=evaluator.digest(source)
    with pytest.raises(ValueError,match="canonical train/validation"):
        evaluator.validation_manifest(source,metadata,{"dataset_root":"/content/dsec_mod"},tmp_path/"data")


def test_validation_metrics_have_fixed_thresholds_and_native_size_groups(evaluator,monkeypatch):
    monkeypatch.setattr(evaluator,"EXPECTED_VALIDATION",2)
    rows=portable_fixture()["rows"]
    predictions=[{"boxes":[[0,0,10,10]],"scores":[.9]}, {"boxes":[],"scores":[]}]
    targets=[{"boxes":[[0,0,10,10]]},{"boxes":[[0,0,20,20]]}]
    metrics,protocol,ids=evaluator.evaluate_records(predictions,targets,rows,evaluator.controlled.FASTER)
    assert (metrics["TP"],metrics["FP"],metrics["FN"])==(1,0,1)
    assert metrics["by_area"]["small"]["recall"]==1 and protocol["score_threshold"]==.5
    assert ids[1][-1]==20000
    rows[1]["split"]="test"
    with pytest.raises(ValueError,match="validation identities"):
        evaluator.evaluate_records(predictions,targets,rows,evaluator.controlled.FASTER)


def test_existing_validation_output_refused_before_reading_run(evaluator,tmp_path):
    with pytest.raises(FileExistsError):evaluator.run(argparse.Namespace(output_dir=tmp_path))


def seed_report(seed):
    s=module("seed_summary_fixture","summarize_controlled_trials.py")
    trial_id="faster_reference" if seed==42 else f"faster_seed{seed}"
    return {"status":"COMPLETE_CONTROLLED_VALIDATION","source_kind":"CONTROLLED_TRIAL","trial_id":trial_id,
            "settings":deepcopy(s.controlled.expected_trials()[trial_id]),"official_test_evaluated":False,
            "new_training":False,"validation_examples":937,"run_signature":f"synthetic_run_{seed}",
            "training_versions":{"torch":"SYNTHETIC_TEST_ONLY"},"evaluation_versions":{"torch":"SYNTHETIC_TEST_ONLY"},
            "training_code_sha256":{"file":"SYNTHETIC_TEST_ONLY"},"registry_sha256":"SYNTHETIC_TEST_ONLY",
            "backbone":{"sha256":"SYNTHETIC_TEST_ONLY"},"upstream_manifest_sha256":"SYNTHETIC_TEST_ONLY",
            "validation_identity_sha256":"SYNTHETIC_TEST_ONLY","protocol":{**s.PROTOCOL,"score_threshold":.5},
            "training_gpu_names":["SYNTHETIC_TEST_ONLY"],"evaluation_device":"cpu",
            "metrics":{"AP50":.2,"precision":.5,"recall":.25,"F1":1/3,"by_area":{"small":{"recall":.1}}}}


def test_seed_mean_and_sample_sd_never_impute_missing_seeds():
    s=module("seed_summary_test","summarize_controlled_trials.py")
    one=s.summarize([seed_report(42)])
    assert one["seed_count"]==1 and one["metrics"]["AP50"]["sample_standard_deviation"] is None
    second=seed_report(7);second["metrics"]["AP50"]=.4
    result=s.summarize([seed_report(42),second])
    assert result["seeds"]==[7,42] and result["metrics"]["AP50"]["mean"]==pytest.approx(.3)
    assert result["metrics"]["AP50"]["sample_standard_deviation"]==pytest.approx(2**.5*.1)


@pytest.mark.parametrize("defect",["seed","variant","versions","protocol","test","metric"])
def test_seed_summary_refuses_nonindependent_or_incomparable_runs(defect):
    s=module("seed_summary_guard_test","summarize_controlled_trials.py")
    first,second=seed_report(42),seed_report(7)
    if defect=="seed":second=deepcopy(first)
    elif defect=="variant":
        second["trial_id"]="faster_small_anchors";second["settings"]=deepcopy(s.controlled.expected_trials()["faster_small_anchors"])
    elif defect=="versions":second["training_versions"]={"torch":"other"}
    elif defect=="protocol":second["protocol"]["score_threshold"]=.1
    elif defect=="test":second["official_test_evaluated"]=True
    elif defect=="metric":second["metrics"]["AP50"]=float('nan')
    with pytest.raises(ValueError):s.summarize([first,second])


def test_existing_summary_output_is_preserved(tmp_path):
    s=module("seed_summary_output_test","summarize_controlled_trials.py")
    path=tmp_path/"summary.json";path.write_text("keep")
    with pytest.raises(FileExistsError):s.run([tmp_path/"not_read.json"],path)
    assert path.read_text()=="keep"


@pytest.mark.parametrize("defect",[None,"checkpoint","population","order"])
def test_summary_binds_cache_checkpoint_and_complete_validation_identities(defect):
    s=module("seed_cache_guard_test","summarize_controlled_trials.py")
    report=seed_report(42)
    samples=[{"sequence":"zurich_city_00_a","annotation_index":i,"t_end_us":i*10000,"split":"validation"}
             for i in range(1,938)]
    identities=[(r["sequence"],r["annotation_index"],r["t_end_us"]) for r in samples]
    report.update(selected_epoch=3,source_sha256={"best.pt":"synthetic_checkpoint"},model={"name":"SYNTHETIC_TEST_ONLY"},
                  validation_identity_sha256=sha256(json.dumps(identities).encode()).hexdigest())
    cache={key:deepcopy(report[key]) for key in ("run_signature","trial_id","settings","selected_epoch","model","upstream_manifest_sha256")}
    cache.update(split="validation",official_test_evaluated=False,checkpoint_sha256="synthetic_checkpoint",
                 samples=samples,predictions=[{}]*937)
    if defect=="checkpoint":cache["checkpoint_sha256"]="another_checkpoint"
    elif defect=="population":cache["samples"]=samples[:-1]
    elif defect=="order":cache["samples"]=list(reversed(samples))
    if defect:
        with pytest.raises(ValueError,match="cache identities"):
            s.validate_cached_export(report,cache)
    else:s.validate_cached_export(report,cache)


def extension_case(tmp_path, evaluator, best_epoch=5):
    run=tmp_path/'extension';run.mkdir()
    config=json.loads((ROOT/'configs/phase4_detection.json').read_text(encoding='utf-8'))
    config['dataset_root']='/content/dsec_mod';config['backbone_cache']='/content/model_cache'
    plan={"source_run":evaluator.EXTENSION_SOURCE['source_run'],
          "source_last_sha256":evaluator.EXTENSION_SOURCE['source_last_sha256'],
          "source_best_sha256":evaluator.EXTENSION_SOURCE['source_best_sha256'],
          "source_epochs":5,"total_epochs":15,"model":evaluator.controlled.FASTER,"learning_rate":.001,
          "authorized_by":"student","client_date":"SYNTHETIC_TEST_ONLY"}
    config['training_extension']=plan
    (run/'run_config.json').write_text(json.dumps(config),encoding='utf-8')
    settings={"model":evaluator.controlled.FASTER,"epochs":15,"lr":.001,"seed":42,"batch_size":2,
              "drop_last":True,"optimizer":"SGD","momentum":.9,"weight_decay":.0005,"c_max":12.,
              "window_us":10000,"tau_us":10000.,"ap_score_threshold":.001,"trainable_backbone_layers":3,
              "test_evaluation":"NOT_RUN"}
    lineage={"source_run":evaluator.EXTENSION_SOURCE['source_run'],
             "source_run_signature":evaluator.EXTENSION_SOURCE['source_run_signature'],
             "source_completed_epoch":5,"source_best_epoch":5,"total_epochs":15,
             "authorized_by":"student","client_date":"SYNTHETIC_TEST_ONLY",
             "source_file_sha256":{"last.pt":plan['source_last_sha256'],"best.pt":plan['source_best_sha256']}}
    payload={"settings":settings,"config_sha256":evaluator.digest(run/'run_config.json'),
             "manifest_sha256":"m"*64,"versions":{"torch":"SYNTHETIC_TEST_ONLY"}}
    signature=sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    best=.0; records=[]
    for epoch in range(1,16):
        ap=epoch*.05 if epoch<=5 else .24
        if epoch==best_epoch and best_epoch>5:ap=.4
        selected=ap>best
        if selected:best=ap
        records.append({"epoch":epoch,"validation_AP50":ap,"selected_as_best":selected})
    state={"format_version":1,"run_signature":signature,"settings":settings,"completed_epoch":15,
           "best_ap50":best,"history":records,"model_state":{"weight":torch.tensor([1.])},
           "optimizer_state":{},"rng_state":{},"test_evaluation":"NOT_RUN",
           "extension_lineage":lineage,"inherited_through_epoch":5}
    torch.save(state,run/'last.pt')
    torch.save({**state,"completed_epoch":best_epoch,"history":records[:best_epoch]},run/'best.pt')
    with (run/'epochs.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    metadata={"source_status":"DSEC_MOD_REAL_TRAINING","run_signature":signature,**payload,
              "extension_lineage":lineage,"test_evaluation":"NOT_RUN",
              "model":{"name":"SYNTHETIC_TEST_ONLY"},"sessions":[{"hardware":{"gpu_name":"SYNTHETIC_TEST_ONLY"}}]}
    (run/'run_metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    return run,metadata,config,state


@pytest.mark.parametrize('best_epoch',[5,8])
def test_extension_validation_accepts_inherited_or_later_selected_best(evaluator,tmp_path,best_epoch):
    run,metadata,_,_=extension_case(tmp_path,evaluator,best_epoch)
    loaded,_,selected=evaluator.validate_run(run,ROOT/'configs/controlled_detection_trials.json')
    assert loaded==metadata and selected['completed_epoch']==best_epoch
    assert evaluator.run_kind(loaded)=='FASTER_EXTENSION15' and 'code_sha256' not in loaded


@pytest.mark.parametrize('defect',['parent_hash','checkpoint_lineage','budget','geometry'])
def test_extension_rejects_foreign_parent_or_changed_science(evaluator,tmp_path,defect):
    run,metadata,config,state=extension_case(tmp_path,evaluator)
    if defect=='parent_hash':
        metadata['extension_lineage']['source_file_sha256']['best.pt']='foreign'
        (run/'run_metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    elif defect=='checkpoint_lineage':
        state['extension_lineage']={};torch.save(state,run/'last.pt')
    elif defect=='budget':
        state['completed_epoch']=14;state['history']=state['history'][:14];torch.save(state,run/'last.pt')
    else:
        config['models'][evaluator.controlled.FASTER]['min_size']=320
        (run/'run_config.json').write_text(json.dumps(config),encoding='utf-8')
        metadata['config_sha256']=evaluator.digest(run/'run_config.json')
        payload={k:metadata[k] for k in ('settings','config_sha256','manifest_sha256','versions')}
        metadata['run_signature']=sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        (run/'run_metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    with pytest.raises(ValueError):evaluator.validate_run(run,ROOT/'configs/controlled_detection_trials.json')


def test_optional_manifest_reconstruction_requires_exact_original_sha(evaluator,tmp_path,monkeypatch):
    portable=portable_fixture()
    monkeypatch.setattr(evaluator,'EXPECTED_VALIDATION',2)
    monkeypatch.setattr(evaluator.controlled,'UPSTREAM_MANIFEST_SHA256','upstream')
    monkeypatch.setattr(evaluator.controlled,'approved_asset',lambda name:deepcopy(portable))
    canonical=deepcopy(portable);canonical['path_style']='absolute_runtime_paths'
    for row in canonical['rows']:
        for key in ('annotation_path','event_path','rectify_map_path','rgb_path'):
            row[key]='/content/dsec_mod/'+row[key]
    expected=sha256((json.dumps(canonical,indent=1)+'\n').encode()).hexdigest()
    replay,rows=evaluator.validation_manifest(None,{'manifest_sha256':expected},{'dataset_root':'/content/dsec_mod'},tmp_path/'data')
    assert len(rows)==2 and replay['partition_counts']=={'validation':2}
    with pytest.raises(ValueError,match='canonical reconstruction'):
        evaluator.validation_manifest(None,{'manifest_sha256':'wrong'},{'dataset_root':'/content/dsec_mod'},tmp_path/'data')


def test_extension_model_rebuild_remains_native_and_is_not_a_seed_replica(evaluator,monkeypatch,tmp_path):
    _,metadata,_,state=extension_case(tmp_path,evaluator)
    model=torch.nn.Linear(1,1)
    state['model_state']=model.state_dict()
    builder=Mock(return_value=model)
    monkeypatch.setattr(evaluator.history,'build_detector',builder)
    monkeypatch.setattr(evaluator.controlled,'build_trial_model',Mock(side_effect=AssertionError('No anchor variant for extension')))
    monkeypatch.setattr(evaluator.controlled,'backbone_provenance',lambda config:{'sha256':'SYNTHETIC_TEST_ONLY'})
    monkeypatch.setattr(evaluator,'detector_info',lambda model:metadata['model'])
    evaluator.load_variant_model(metadata,state,tmp_path,'cpu')
    builder.assert_called_once_with(evaluator.controlled.FASTER,pretrained_backbone=True,trainable_backbone_layers=3,score_thresh=.001)
    summary=module('extension_seed_reject','summarize_controlled_trials.py')
    record=seed_report(42);record['source_kind']='FASTER_EXTENSION15'
    with pytest.raises(ValueError):summary.summarize([record])
