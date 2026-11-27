"""SYNTHETIC_TEST_ONLY: fixed witnesses and non-destructive official-image staging."""

import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import pytest

SPEC = importlib.util.spec_from_file_location("expand_alignment",
          Path(__file__).resolve().parents[1]/"scripts/expand_mod_alignment.py")
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


def test_twenty_unique_reproducible_witnesses_keep_old_anchors():
    a = MODULE.choose_anchors("zurich_city_00_a",937)
    b = MODULE.choose_anchors("zurich_city_00_a",937)
    assert a == b and len(a)==len(set(a))==20
    assert {1,469,937} <= set(a)
    assert min(a)==1 and max(a)==937
    assert MODULE.choose_anchors("zurich_city_00_b",937) != a


@pytest.mark.parametrize("sequence,count,witnesses", [("../../evil",937,20),
 ("zurich_city_00_a",10,20),("zurich_city_00_a",937,True),("zurich_city_00_a",937,2)])
def test_invalid_sampling_is_refused(sequence,count,witnesses):
    with pytest.raises(ValueError): MODULE.choose_anchors(sequence,count,witnesses=witnesses)


def test_existing_image_is_never_overwritten(tmp_path):
    path=tmp_path/"000001.png"; path.write_bytes(b"original")
    replacement=b"different"
    with pytest.raises(FileExistsError):
        MODULE.publish_new_image(path,replacement,crc32=zlib.crc32(replacement)&0xffffffff,expected_size=len(replacement))
    assert path.read_bytes()==b"original"


def test_bad_crc_never_publishes_partial_image(tmp_path):
    path=tmp_path/"000001.png"
    with pytest.raises(ValueError,match="CRC"):
        MODULE.publish_new_image(path,b"png",crc32=0,expected_size=3)
    assert not path.exists()
    assert list(tmp_path.iterdir())==[]


def test_new_image_is_atomic_and_same_bytes_idempotent(tmp_path):
    path=tmp_path/"images"/"000001.png"; data=b"synthetic image bytes"
    crc=zlib.crc32(data)&0xffffffff
    assert MODULE.publish_new_image(path,data,crc32=crc,expected_size=len(data)) is True
    assert MODULE.publish_new_image(path,data,crc32=crc,expected_size=len(data)) is False
    assert list(path.parent.iterdir())==[path]


def test_missing_images_are_not_reported_verified(tmp_path):
    plan={"sequences":[{"sequence":"zurich_city_00_a","required_original_indices":[1,2,3]}]}
    result=MODULE.verify(plan,tmp_path)
    assert result["status"]=="NOT_RUN_MISSING_INPUTS" and result["witnesses_actually_verified"]==0
    assert result["historical_witnesses_remain"]==48


def test_existing_publish_guard_is_respected(tmp_path):
    path=tmp_path/"000001.png"; guard=tmp_path/".000001.png.publish";guard.write_text("otherwriter")
    data=b"png"
    with pytest.raises(FileExistsError):
        MODULE.publish_new_image(path,data,crc32=zlib.crc32(data)&0xffffffff,expected_size=3)
    assert not path.exists() and guard.read_text()=="otherwriter"


def test_parallel_workers_use_independent_seek_and_transfer_state(monkeypatch):
    original=SimpleNamespace(position=99,transferred=7,url="https://official.invalid/zip",etag="same",size=1000)
    def download(private, info):
        private.position=info
        private.transferred+=3
        return b"png"
    monkeypatch.setattr(MODULE,"member_bytes",download)
    assert MODULE.fetch_one(original,10)==(b"png",3,None)
    assert MODULE.fetch_one(original,20)==(b"png",3,None)
    assert original.position==99 and original.transferred==7


def test_resume_retains_verified_png_without_network_or_overwrite(tmp_path,monkeypatch):
    sequence="zurich_city_00_a"
    image=tmp_path/"data/DSEC/alignment_reference"/sequence/"images_left/000001.png"
    image.parent.mkdir(parents=True);image.write_bytes(b"previous official bytes")
    report=tmp_path/f"results/reports/{MODULE.PREFIX}_downloads_serial_attempt.json"
    report.parent.mkdir(parents=True)
    entry={"sequence":sequence,"index":1,"sha256":sha256(image.read_bytes()).hexdigest(),"bytes":len(image.read_bytes())}
    report.write_text(json.dumps({"new_images":[entry],"planned_compressed_bytes":100}),encoding="utf-8")
    monkeypatch.setattr(MODULE,"RangeFile",lambda *a:pytest.fail("Existing verified PNG must not be downloaded again"))
    plan={"sequences":[{"sequence":sequence,"missing_original_indices":[1]}]}
    result=MODULE.fetch_missing(plan,tmp_path)
    assert result["status"]=="COMPLETE" and result["range_bytes_transferred"]==0
    assert result["new_images"][0]["retained_from_previous_attempt"] is True
    assert image.read_bytes()==b"previous official bytes"


def test_resume_refuses_changed_retained_image(tmp_path):
    sequence="zurich_city_00_a"
    image=tmp_path/"data/DSEC/alignment_reference"/sequence/"images_left/000001.png"
    image.parent.mkdir(parents=True);image.write_bytes(b"changed")
    report=tmp_path/f"results/reports/{MODULE.PREFIX}_downloads_serial_attempt.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"new_images":[{"sequence":sequence,"index":1,"sha256":"incorrect"}],
                                 "planned_compressed_bytes":100}),encoding="utf-8")
    with pytest.raises(ValueError,match="changed"):
        MODULE.fetch_missing({"sequences":[{"sequence":sequence,"missing_original_indices":[1]}]},tmp_path)
    assert image.read_bytes()==b"changed"
