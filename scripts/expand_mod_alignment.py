"""Expand MOD/DSEC correspondence witnesses with additive official-image fetches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import zipfile
import zlib

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_dsec_alignment_reference import RangeFile, member_bytes
from pfe_events.mod_alignment import compare_rgb_pair, sift_features

PREFIX = "priority_alignment_20261116"
MAX_TRANSFER_BYTES = 2 * 1024**3


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".alignment-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8"))
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def choose_anchors(sequence, count, *, witnesses=20, seed=42):
    if not re.fullmatch(r"zurich_city_\d\d_[a-z]", sequence):
        raise ValueError("Invalid DSEC sequence.")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (count, witnesses, seed)):
        raise ValueError("Count, witnesses and seed must be integers.")
    if not 3 <= witnesses <= count or seed < 0:
        raise ValueError("Require 3 <= witnesses <= annotation count and a nonnegative seed.")
    previous = {1, (count+1)//2, count}
    remaining = [i for i in range(1, count+1) if i not in previous]
    selected = random.Random(f"{seed}:{sequence}").sample(remaining, witnesses-len(previous))
    return sorted(previous | set(selected))


def create_plan(root=ROOT):
    root = Path(root)
    inventory_path = root / "results/reports/dsec_mod_local_inventory.json"
    protocol_path = root / "configs/mod_alignment.json"
    historical_path = root / "results/reports/dsec_mod_temporal_alignment.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    records = []
    estimated_new_bytes = 0
    for item in sorted(inventory["sequences"], key=lambda row: row["sequence"]):
        sequence = item["sequence"]
        anchors = choose_anchors(sequence, item["annotations"])
        reference_path = root / f"results/reports/dsec_rgb_reference_{sequence}.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if reference["archive_directory_image_count"] != item["annotations"]+2:
            raise ValueError("Original directory count differs from the verified N=M+2 relation.")
        if reference["official_dsec_split"] not in ("train", "test"):
            raise ValueError("Invalid official DSEC split.")
        url = (f"https://download.ifi.uzh.ch/rpg/DSEC/{reference['official_dsec_split']}/"
               f"{sequence}/{sequence}_images_rectified_left.zip")
        if reference["archive_url"] != url:
            raise ValueError("Reference URL differs from the official fixed endpoint.")
        folder = root / "data/DSEC/alignment_reference" / sequence
        indices = sorted({anchor+delta for anchor in anchors for delta in protocol["neighbour_image_indices"]})
        if min(indices) < 0 or max(indices) >= reference["archive_directory_image_count"]:
            raise ValueError("A neighbour image lies outside the original sequence.")
        missing = [index for index in indices if not (folder/"images_left"/f"{index:06d}.png").is_file()]
        image_bytes = [row["bytes"] for row in reference["images"]]
        estimated_new_bytes += int(np.mean(image_bytes) * len(missing))
        records.append({"sequence": sequence, "annotation_count": item["annotations"],
                        "mod_folder": item["path"], "official_dsec_split": reference["official_dsec_split"],
                        "anchors": anchors, "previous_anchors": [1, (item["annotations"]+1)//2, item["annotations"]],
                        "required_original_indices": indices, "missing_original_indices": missing,
                        "archive_url": url, "archive_etag": reference.get("archive_etag"),
                        "archive_size": reference["archive_bytes_not_fully_downloaded"],
                        "reference_path": reference_path.relative_to(root).as_posix(),
                        "reference_sha256": digest(reference_path)})
    return {"status": "PLANNED_NOT_VERIFIED", "created_utc": datetime.now(timezone.utc).isoformat(),
            "witnesses_per_sequence": 20, "sequence_count": len(records),
            "total_witnesses": sum(len(r["anchors"]) for r in records),
            "missing_image_count": sum(len(r["missing_original_indices"]) for r in records),
            "estimated_new_image_bytes_from_previous_sample": estimated_new_bytes,
            "sampling": "Keep first/middle/last; sample remaining 17 unique indices with Random('42:sequence').",
            "seed": 42, "protocol": protocol, "inventory_sha256": digest(inventory_path),
            "protocol_sha256": digest(protocol_path), "historical_alignment_sha256": digest(historical_path),
            "sequences": records, "training_executed": False,
            "test_usage": "Image identity/coordinate integrity only, never detector performance or tuning."}


def publish_new_image(destination, data, *, crc32, expected_size):
    destination = Path(destination)
    if len(data) != expected_size or (zlib.crc32(data) & 0xffffffff) != crc32:
        raise ValueError("Official ZIP member size/CRC mismatch.")
    if destination.exists():
        if destination.read_bytes() != data:
            raise FileExistsError("An existing image differs; it is preserved.")
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    guard = destination.with_name("."+destination.name+".publish")
    temporary = None
    guard.open("x", encoding="utf-8").close()
    try:
        if destination.exists():
            raise FileExistsError("Image appeared during publication; it is preserved.")
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".official-", delete=False) as stream:
            temporary = Path(stream.name); stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        guard.unlink(missing_ok=True)
    return True


def fetch_one(source, info):
    """Independent seek state per worker; immutable URL/size/ETag remain shared values."""
    private = copy(source)
    private.transferred = 0
    try:
        return member_bytes(private, info), private.transferred, None
    except Exception as error:
        return None, private.transferred, error


def fetch_missing(plan, root=ROOT, *, budget=MAX_TRANSFER_BYTES):
    root = Path(root)
    catalogues = []
    projected_compressed = projected_disk = 0
    journal = {"status": "FETCHING", "created_utc": datetime.now(timezone.utc).isoformat(),
               "max_transfer_bytes": budget, "new_images": [], "archives": [], "download_workers": 4}
    report_path = root / f"results/reports/{PREFIX}_downloads.json"
    serial_path = root / f"results/reports/{PREFIX}_downloads_serial_attempt.json"
    serial = json.loads(serial_path.read_text(encoding="utf-8")) if serial_path.is_file() else None
    previous_run = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    prior_entries = (serial["new_images"] if serial else []) + previous_run.get("new_images", [])
    prior = {(entry["sequence"],entry["index"]):entry for entry in prior_entries}
    try:
        for record in plan["sequences"]:
            if not record["missing_original_indices"]:
                continue
            pending = []
            for index in record["missing_original_indices"]:
                path = root/"data/DSEC/alignment_reference"/record["sequence"]/"images_left"/f"{index:06d}.png"
                known = prior.get((record["sequence"],index))
                if path.is_file() and known is not None:
                    if digest(path) != known["sha256"]:
                        raise ValueError("A previously downloaded image changed; it is preserved.")
                    journal["new_images"].append({**known, "new_file": False, "retained_from_previous_attempt": True})
                else:
                    pending.append(index)
            if not pending:
                continue
            source = RangeFile(record["archive_url"])
            if (source.size != record["archive_size"] or (record["archive_etag"] is not None
                    and source.etag != record["archive_etag"])):
                raise ValueError("Official archive changed since the verified reference.")
            with zipfile.ZipFile(source) as archive:
                infos = {int(Path(info.filename).stem): info for info in archive.infolist()
                         if re.fullmatch(r"\d{6}\.png", Path(info.filename).name)}
            expected = set(range(record["annotation_count"]+2))
            if set(infos) != expected:
                raise ValueError("Official image directory does not match the complete expected indices.")
            for index in pending:
                info = infos[index]
                if (info.file_size > 8*1024**2 or info.compress_size > 8*1024**2
                        or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("Unexpectedly large or unsupported official image member.")
                projected_compressed += info.compress_size+30
                projected_disk += info.file_size
            catalogues.append(({**record,"pending_indices":pending}, source, infos))
            print(json.dumps({"stage": "official_directory", "sequence": record["sequence"],
                              "planned_disk_bytes": projected_disk}), flush=True)
        directory_bytes = sum(source.transferred for _, source, _ in catalogues)
        if projected_compressed+directory_bytes > budget or projected_disk > budget:
            raise RuntimeError(f"Planned image transfer/storage exceeds the {budget}-byte cap; no image fetched.")
        if serial is not None:
            # The old full transfer plan bounds the already completed and remaining
            # image ranges. Add new directory reads and one interrupted 8-MiB read.
            if previous_run.get("cumulative_transfer_upper_bound_bytes") is not None:
                cumulative_upper = previous_run["cumulative_transfer_upper_bound_bytes"]+projected_compressed+directory_bytes
            else:
                cumulative_upper = serial["planned_compressed_bytes"]+directory_bytes+8*1024**2
            if cumulative_upper > budget:
                raise RuntimeError("Cumulative interrupted/restarted transfer could exceed the cap.")
            journal["cumulative_transfer_upper_bound_bytes"] = cumulative_upper
            journal["previous_attempt_exact_inflight_bytes"] = "NOT_RECORDED"
            journal["previous_attempt_report_sha256"] = digest(serial_path)
        if shutil.disk_usage(root).free < projected_disk+2*1024**3:
            raise RuntimeError("Insufficient local storage reserve; no image fetched.")
        journal.update(planned_compressed_bytes=projected_compressed+directory_bytes,
                       planned_new_disk_bytes=projected_disk)
        atomic_json(report_path, journal)
        for record, source, infos in catalogues:
            errors = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                for index, (data, transferred, error) in zip(record["pending_indices"],
                        pool.map(lambda i:fetch_one(source,infos[i]),record["pending_indices"])):
                    source.transferred += transferred
                    if error is not None:
                        errors.append(error)
                        continue
                    if sum(s.transferred for _,s,_ in catalogues) > budget:
                        raise RuntimeError("Transfer cap reached.")
                    info = infos[index]
                    path = root/"data/DSEC/alignment_reference"/record["sequence"]/"images_left"/f"{index:06d}.png"
                    added = publish_new_image(path, data, crc32=info.CRC, expected_size=info.file_size)
                    journal["new_images"].append({"sequence": record["sequence"], "index": index,
                        "file": path.relative_to(root).as_posix(), "sha256": sha256(data).hexdigest(),
                        "bytes": len(data), "zip_member": info.filename, "zip_crc32": info.CRC, "new_file": added})
                    atomic_json(report_path, journal)
            if errors:
                raise errors[0]
            journal["archives"].append({"sequence": record["sequence"], "url": record["archive_url"],
                                        "archive_etag": source.etag, "range_bytes": source.transferred})
            print(json.dumps({"stage": "fetched_sequence", "sequence": record["sequence"],
                              "images_recorded": len(journal["new_images"])}), flush=True)
        journal.update(status="COMPLETE", range_bytes_transferred=sum(s.transferred for _,s,_ in catalogues))
    except Exception as error:
        journal.update(status="FAILED_OR_UNAVAILABLE", error_type=type(error).__name__, error=str(error),
                       range_bytes_transferred=sum(s.transferred for _,s,_ in catalogues))
        atomic_json(report_path, journal)
        raise
    atomic_json(report_path, journal)
    return journal


def compare_anchor(anchor, folder, mod_folder, calibration, config, cache):
    target_path = Path(mod_folder)/"rgb_calib"/f"{anchor:06d}.png"
    target = cv2.imread(str(target_path))
    if target is None:
        raise FileNotFoundError(target_path)
    target_features = sift_features(target)
    candidates = []
    for index in [anchor+d for d in config["neighbour_image_indices"]]:
        if index not in cache:
            original_path = folder/"images_left"/f"{index:06d}.png"
            original = cv2.imread(str(original_path))
            if original is None:
                raise FileNotFoundError(original_path)
            cache[index] = original, sift_features(original, half_resolution=True)
        original, features = cache[index]
        values = compare_rgb_pair(original, target, calibration, features, target_features)
        if not all(np.isfinite(values[key]) for key in (
                "photometric_rmse_u8", "fitted_median_error_px", "calibrated_rectified_median_error_px",
                "calibrated_raw_median_error_px", "inlier_fraction")):
            raise ValueError("Nonfinite image-registration result.")
        candidates.append({"original_index": index, **values})
    ordered = sorted(candidates, key=lambda r:r["photometric_rmse_u8"])
    best, next_best = ordered[:2]
    ratio = best["photometric_rmse_u8"]/next_best["photometric_rmse_u8"] if next_best["photometric_rmse_u8"] > 0 else None
    temporal = (ratio is not None and best["original_index"] == anchor
                and best["homography_inliers"] >= config["minimum_inliers"]
                and best["inlier_fraction"] >= config["minimum_inlier_fraction"]
                and best["fitted_median_error_px"] <= config["maximum_fitted_median_error_px"]
                and ratio <= config["maximum_best_to_next_rmse_ratio"])
    coordinates = (best["calibrated_rectified_median_error_px"] <= config["maximum_calibrated_rectified_median_error_px"]
                   and best["calibrated_raw_median_error_px"]-best["calibrated_rectified_median_error_px"]
                   >= config["minimum_raw_minus_rectified_median_error_px"])
    return {"mod_index": anchor, "best_original_index": best["original_index"],
            "best_to_next_rmse_ratio": ratio, "temporal_verified": bool(temporal),
            "coordinates_verified": bool(coordinates), "mod_image_sha256": digest(target_path), "candidates": candidates}


def verify(plan, root=ROOT):
    root = Path(root)
    missing = [(r["sequence"],i) for r in plan["sequences"] for i in r["required_original_indices"]
               if not (root/"data/DSEC/alignment_reference"/r["sequence"]/"images_left"/f"{i:06d}.png").is_file()]
    destination = root / f"results/reports/{PREFIX}_verification.json"
    if missing:
        report = {"status": "NOT_RUN_MISSING_INPUTS", "missing_original_images": len(missing),
                  "missing": missing, "witnesses_actually_verified": 0,
                  "historical_witnesses_remain": 48, "training_executed": False}
        atomic_json(destination, report)
        return report
    cv2.setNumThreads(1)
    records = []
    for item in plan["sequences"]:
        sequence = item["sequence"]
        folder = root/"data/DSEC/alignment_reference"/sequence
        timestamps = np.loadtxt(folder/"timestamps.txt", dtype=np.int64, ndmin=1)
        calibration = yaml.safe_load((folder/"cam_to_cam.yaml").read_text(encoding="utf-8"))
        if len(timestamps) != item["annotation_count"]+2:
            raise ValueError("Timestamp population differs from the original verified count.")
        cache, checks = {}, []
        for anchor in item["anchors"]:
            try:
                result = compare_anchor(anchor, folder, item["mod_folder"], calibration, plan["protocol"], cache)
                result["timestamp_us"] = int(timestamps[anchor])
                result["comparison_completed"] = True
            except (ValueError, FileNotFoundError, cv2.error) as error:
                result = {"mod_index": anchor, "comparison_completed": False, "temporal_verified": False,
                          "coordinates_verified": False, "error_type": type(error).__name__, "error": str(error)}
            checks.append(result)
            if len(checks) % 5 == 0:
                print(json.dumps({"stage":"alignment", "sequence":sequence, "completed":len(checks),
                                  "total":len(item["anchors"])}), flush=True)
        records.append({"sequence": sequence, "annotation_count": item["annotation_count"],
                        "original_image_count": len(timestamps), "anchors": checks,
                        "verified": all(r["temporal_verified"] and r["coordinates_verified"] for r in checks),
                        "original_image_sha256": {str(i):digest(folder/"images_left"/f"{i:06d}.png")
                                                  for i in item["required_original_indices"]},
                        "calibration_sha256": digest(folder/"cam_to_cam.yaml"),
                        "timestamps_sha256": digest(folder/"timestamps.txt")})
        atomic_json(root/f"results/reports/{PREFIX}_progress.json", {"status":"RUNNING", "sequences": records})
    completed = sum(r["comparison_completed"] for s in records for r in s["anchors"])
    passed = sum(r["temporal_verified"] and r["coordinates_verified"] for s in records for r in s["anchors"])
    report = {"status": "COMPLETE_ALL_CHECKS_PASS" if passed == plan["total_witnesses"] else "COMPLETE_WITH_FAILED_CHECKS",
              "created_utc": datetime.now(timezone.utc).isoformat(), "planned_witnesses": plan["total_witnesses"],
              "witnesses_compared": completed, "witnesses_passing": passed, "sequence_checks": records,
              "protocol": plan["protocol"], "plan_sha256": digest(root/f"results/reports/{PREFIX}_plan.json"),
              "script_sha256": digest(__file__), "historical_alignment_sha256": plan["historical_alignment_sha256"],
              "scope": "Image identity and coordinate integrity, including official-test images only for integrity; no detector tuning.",
              "limitations": ["Sampled image registration, not exhaustive verification of all 13314 images.",
                              "Rotation-only RGB warp does not remove physical RGB/event parallax."],
              "training_executed": False, "optimizer_updates": 0, "backward_calls": 0}
    atomic_json(destination, report)
    atomic_json(root/f"results/reports/{PREFIX}_progress.json", {"status": report["status"],
                                                               "witnesses_compared": completed, "witnesses_passing": passed})
    if digest(root/"results/reports/dsec_mod_temporal_alignment.json") != plan["historical_alignment_sha256"]:
        raise RuntimeError("Historical report changed unexpectedly.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing official PNG members, capped at 2 GiB.")
    parser.add_argument("--verify", action="store_true", help="Compare all 320 predeclared witnesses when images are present.")
    args = parser.parse_args()
    plan = create_plan()
    plan_path = ROOT/f"results/reports/{PREFIX}_plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        if previous["inventory_sha256"] != plan["inventory_sha256"] or previous["protocol_sha256"] != plan["protocol_sha256"]:
            raise ValueError("Existing plan uses different source inputs.")
        # Keep the original predeclared sample and its fingerprint stable after fetches.
        plan = previous
    else:
        atomic_json(plan_path, plan)
    print(json.dumps({key:plan[key] for key in ("total_witnesses", "missing_image_count",
                     "estimated_new_image_bytes_from_previous_sample")}), flush=True)
    if args.fetch:
        fetch_missing(plan)
    if args.verify:
        result = verify(plan)
        print(json.dumps({k:result[k] for k in ("status", "witnesses_compared", "witnesses_passing") if k in result}), flush=True)


if __name__ == "__main__":
    main()
