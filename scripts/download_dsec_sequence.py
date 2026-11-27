"""Download the individual official DSEC files of ONE train sequence for event stereo.

Same procedure as the zurich_city_04_e download (docs/DATA_DOWNLOAD.md): eight
individual files from the official catalogue (never the 125 GB archive), each
written to a .part file, size-checked against Content-Length, SHA-256 computed
while streaming, ZIP CRC checked, then extracted without overwriting into
data/DSEC/train/<sequence>/ with the layout used by the stereo runner.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://download.ifi.uzh.ch/rpg/DSEC/train/{sequence}/{sequence}_{name}"
CATALOG = "https://dsec.ifi.uzh.ch/dsec-datasets/download/"
FILES = {  # remote suffix -> destination inside the sequence folder (ZIPs: extraction folder)
    "calibration.zip": "calibration",
    "disparity_event.zip": "disparity/event",
    "disparity_timestamps.txt": "disparity/timestamps.txt",
    "events_left.zip": "events/left",
    "events_right.zip": "events/right",
    "image_timestamps.txt": "images/timestamps.txt",
    "image_exposure_timestamps_left.txt": "images/exposure_timestamps_left.txt",
    "image_exposure_timestamps_right.txt": "images/exposure_timestamps_right.txt",
}
HEADERS = {"User-Agent": "dsec-download-client"}


def fetch(url, target):
    """Stream to target.part, require the announced size, return (bytes, sha256)."""
    partial = target.with_name(target.name + ".part")
    digest, size = sha256(), 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as response:
        expected = int(response.headers["Content-Length"])
        with partial.open("wb") as stream:
            for block in iter(lambda: response.read(8 * 1024**2), b""):
                stream.write(block)
                digest.update(block)
                size += len(block)
    if size != expected:
        partial.unlink(missing_ok=True)
        raise IOError(f"Incomplete download {url}: {size} of {expected} bytes")
    partial.replace(target)
    return size, digest.hexdigest()


def safe_extract(archive_path, destination):
    """Extract regular members only, never outside destination, never overwriting."""
    destination.mkdir(parents=True, exist_ok=True)
    extracted = []
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"ZIP CRC failure: {archive_path}")
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
            target = destination / Path(*relative.parts)
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 8 * 1024**2)
            extracted.append({"path": target.relative_to(ROOT).as_posix(), "bytes": target.stat().st_size})
    return extracted


def download(sequence):
    downloads = ROOT / "data/DSEC/downloads" / sequence
    folder = ROOT / "data/DSEC/train" / sequence
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; previous data are preserved")
    downloads.mkdir(parents=True, exist_ok=True)
    files, extracted = [], []
    for name, destination in FILES.items():
        url = BASE.format(sequence=sequence, name=name)
        local = downloads / f"{sequence}_{name}"
        size, digest = fetch(url, local)
        files.append({"url": url, "local_file": local.relative_to(ROOT).as_posix(), "bytes": size, "sha256": digest})
        print(f"{name}: {size} bytes", flush=True)
        if name.endswith(".zip"):
            extracted += safe_extract(local, folder / destination)
        else:
            target = folder / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, target)
            extracted.append({"path": target.relative_to(ROOT).as_posix(), "bytes": target.stat().st_size})
    manifest = {"source_status": "DSEC_OFFICIAL_REAL_DATA", "sequence": sequence,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(), "source_catalog": CATALOG,
                "dataset_license": "CC BY-SA 4.0 (announced on https://dsec.ifi.uzh.ch/)",
                "checksum_note": "Local SHA-256 computed while streaming; no official checksum found in the catalogue.",
                "files": files, "total_bytes": sum(f["bytes"] for f in files), "zip_crc_check": "PASS",
                "sequence_directory": folder.relative_to(ROOT).as_posix(), "extracted_files": len(extracted),
                "extracted_total_bytes": sum(f["bytes"] for f in extracted)}
    path = ROOT / f"results/reports/dsec_download_manifest_{sequence}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True)
    args = parser.parse_args()
    result = download(args.sequence)
    print(json.dumps({k: result[k] for k in ("sequence", "total_bytes", "extracted_files")}, indent=2))
