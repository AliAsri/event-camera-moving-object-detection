"""Check the unexecuted single-trial notebook and archive extraction guards."""

import ast
import importlib.util
import json
from pathlib import Path
import stat
import sys
from types import SimpleNamespace
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("controlled_colab", ROOT / "scripts/build_colab_controlled_trials.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def code_cells():
    return ["".join(c["source"]) for c in MODULE.make_notebook()["cells"] if c["cell_type"] == "code"]


def test_notebook_is_unexecuted_and_uses_distinct_trial_paths():
    nb = MODULE.make_notebook()
    assert nb["nbformat"] == 4
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            assert c["execution_count"] is None and c["outputs"] == []
    code = "\n".join(code_cells())
    assert "TRIAL_ID = 'faster_small_anchors'" in code
    assert "PROJECT = Path('/content/pfe_controlled_detection') / TRIAL_ID" in code
    assert "'controlled_' + TRIAL_ID + '_v1'" in code
    assert "for trial" not in code


def test_stale_approval_is_invalidated_before_file_checks():
    first = code_cells()[0]
    assert first.index("runtime =") < first.index("unlink(missing_ok=True)")
    assert first.index("unlink(missing_ok=True)") < first.index("if not path.is_file()")
    staging = code_cells()[1]
    assert staging.index("unlink(missing_ok=True)") < staging.index("'pip', 'install'")


def test_selected_variant_preflight_precedes_separate_training():
    cells = code_cells()
    joined = "\n".join(cells)
    preflight = next(i for i,c in enumerate(cells) if "['--preflight-only']" in c)
    training = next(i for i,c in enumerate(cells) if "['--train']" in c)
    assert preflight < training
    assert "'--trial', TRIAL_ID" in joined
    assert "'--preflight-file', str(PREFLIGHT)" in joined
    assert "prepare_runtime(" not in joined
    assert "evaluate_mod_test" not in joined and "SOURCE_RUN" not in joined
    assert "--resume" in joined
    assert "gpu_resources_verified=False" in joined
    assert "'manifest_sha256': sha256_file(runtime / 'manifest.json')" in joined


def test_trainval_staging_does_not_accept_test_rows():
    staging = code_cells()[1]
    assert "row['split'] not in ('train', 'validation')" in staging
    assert staging.index("row['split'] not in") < staging.index("stage_data(DATA_ZIP")


@pytest.mark.parametrize("member", ["../outside.py", "/absolute.py", "dir\\bad.py", "C:/bad.py"])
def test_invalid_code_archive_is_rejected_before_extracting_any_member(tmp_path, member):
    archive = tmp_path / "code.zip"
    with zipfile.ZipFile(archive,"w") as stream:
        stream.writestr("valid.py", "safe")
        info = zipfile.ZipInfo("placeholder")
        info.filename = member  # Preserve external ZIP bytes despite Windows normalization.
        stream.writestr(info, "unsafe")
    output=tmp_path / "project"
    with pytest.raises(ValueError, match="Invalid"):
        MODULE.extract_code(archive, output)
    assert not output.exists()


def test_symlink_and_duplicate_archive_members_are_rejected(tmp_path):
    archive=tmp_path / "links.zip"
    link=zipfile.ZipInfo("link")
    link.create_system=3
    link.external_attr=(stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive,"w") as stream:
        stream.writestr(link, "../elsewhere")
    with pytest.raises(ValueError, match="Invalid"):
        MODULE.extract_code(archive,tmp_path / "out")
    archive=tmp_path / "duplicates.zip"
    with zipfile.ZipFile(archive,"w") as stream:
        stream.writestr("same.py","one")
        with pytest.warns(UserWarning):
            stream.writestr("same.py","two")
    with pytest.raises(ValueError, match="Duplicate"):
        MODULE.extract_code(archive,tmp_path / "out")


def test_regular_code_archive_extracts_bytes(tmp_path):
    archive=tmp_path / "valid.zip"
    with zipfile.ZipFile(archive,"w") as stream:
        stream.writestr("src/example.py",b"print('ok')\n")
    MODULE.extract_code(archive,tmp_path / "project")
    assert (tmp_path / "project/src/example.py").read_bytes()==b"print('ok')\n"


def test_builder_refuses_replacing_a_previous_kit(tmp_path,monkeypatch):
    monkeypatch.setattr(MODULE,"ROOT",tmp_path)
    output=tmp_path / "deliverables/existing"
    output.mkdir(parents=True)
    existing=output / "old.zip"
    existing.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        MODULE.build(output)
    assert existing.read_bytes()==b"previous"


def test_generated_commands_parse_with_the_real_runner_without_executing_it(tmp_path):
    spec=importlib.util.spec_from_file_location("controlled_colab_runner_api",ROOT / "scripts/train_controlled_detection.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    proof=tmp_path / "proof.json"
    seen=[]

    def simulated_run(command, **kwargs):
        assert command[0:2]==[sys.executable,"-u"]
        args=runner.build_parser().parse_args(command[3:])
        seen.append(args)
        if args.preflight_only:
            proof.write_text(json.dumps({"status":"SYNTHETIC_TEST_ONLY"}),encoding="utf-8")
        return SimpleNamespace(returncode=0,stderr="")

    scope={"sys":sys,"json":json,"PROJECT":tmp_path,"TRIAL_ID":"faster_small_anchors",
           "REGISTRY":ROOT / MODULE.REGISTRY_NAME,"runtime":tmp_path,
           "RUN_DIR":tmp_path / "output","PREFLIGHT":proof,"RESUME":False,
           "subprocess":SimpleNamespace(PIPE=-1,run=simulated_run)}
    cells=code_cells()
    exec(next(c for c in cells if "['--preflight-only']" in c),scope)
    exec(next(c for c in cells if "['--train']" in c),scope)
    assert len(seen)==2 and seen[0].preflight_only and seen[1].train
    assert all(a.trial=="faster_small_anchors" and a.preflight_file==proof for a in seen)


def test_training_cell_preserves_native_child_error_in_a_sibling_log(tmp_path):
    scope={"base_command":["python","script"],"RESUME":False,"RUN_DIR":tmp_path / "new_run",
           "PROJECT":tmp_path,"subprocess":SimpleNamespace(PIPE=-1,run=lambda *a,**k:
               SimpleNamespace(returncode=1,stderr="CUDA native diagnostic"))}
    cell=next(c for c in code_cells() if "['--train']" in c)
    with pytest.raises(RuntimeError,match="CUDA native diagnostic"):
        exec(cell,scope)
    assert (tmp_path / "new_run_stderr.log").read_text(encoding="utf-8")=="CUDA native diagnostic\n"
    assert not (tmp_path / "new_run").exists()
