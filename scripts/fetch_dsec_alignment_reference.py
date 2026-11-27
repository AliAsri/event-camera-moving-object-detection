"""Fetch selected official RGB images by ZIP byte ranges for temporal checks."""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen
import zipfile
import zlib


class RangeFile:
    """Minimal seekable HTTP source for Python's standard ZIP directory reader."""
    def __init__(self, url):
        self.url, self.position, self.transferred = url, 0, 0
        with urlopen(Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position
    def tell(self):
        return self.position
    def seekable(self):
        return True
    def read(self, amount=-1):
        amount = self.size - self.position if amount < 0 else min(amount, self.size - self.position)
        if amount <= 0:
            return b""
        if amount > 16*1024*1024:
            raise RuntimeError("Refusing a large read: use individual ZIP members only.")
        start, end = self.position, self.position + amount - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Range"] = self.etag
        with urlopen(Request(self.url, headers=headers), timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise RuntimeError("Server did not honor the exact byte range; full archive transfer cancelled.")
            if self.etag and response.headers.get("ETag") != self.etag:
                raise RuntimeError("Remote ZIP changed during the read.")
            data = response.read(amount + 1)
        if len(data) != amount:
            raise RuntimeError("Incomplete or oversized HTTP range response.")
        self.position += amount
        self.transferred += amount
        return data


def member_bytes(source, info):
    """Fetch one member and delegate decompression/CRC conventions to zipfile/zlib."""
    source.seek(info.header_offset)
    header = source.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    filename_length, extra_length = struct.unpack_from("<HH", header, 26)
    source.seek(filename_length + extra_length, 1)
    data = source.read(info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Unsupported ZIP compression")
    if len(data) != info.file_size or (zlib.crc32(data) & 0xffffffff) != info.CRC:
        raise ValueError("ZIP member size/CRC mismatch")
    return data


def download_small(url, path):
    if path.is_file():
        return path.read_bytes()
    with urlopen(Request(url), timeout=30) as response:
        data = response.read(4*1024*1024 + 1)
    if len(data) > 4*1024*1024:
        raise RuntimeError("Unexpectedly large metadata file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--dsec-split", choices=("train", "test"), default="train")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    if not re.fullmatch(r"zurich_city_\d\d_[a-z]", args.sequence) or any(index < 0 for index in args.indices):
        raise ValueError("Invalid sequence or image index")
    root = Path(__file__).resolve().parents[1]
    folder = root / "data/DSEC/alignment_reference" / args.sequence
    folder.mkdir(parents=True, exist_ok=True)
    base = f"https://download.ifi.uzh.ch/rpg/DSEC/{args.dsec_split}/{args.sequence}/{args.sequence}"
    metadata = []
    for suffix, filename in (("image_timestamps.txt", "timestamps.txt"),
                             ("image_exposure_timestamps_left.txt", "exposure_timestamps_left.txt"),
                             ("calibration.zip", "calibration.zip")):
        data = download_small(base + "_" + suffix, folder / filename)
        metadata.append({"url": base + "_" + suffix, "local_file": (folder / filename).relative_to(root).as_posix(),
                         "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    with zipfile.ZipFile(BytesIO((folder / "calibration.zip").read_bytes())) as calibration:
        candidates = [name for name in calibration.namelist() if name.endswith("cam_to_cam.yaml")]
        if len(candidates) != 1:
            raise ValueError("Expected one official camera calibration")
        (folder / "cam_to_cam.yaml").write_bytes(calibration.read(candidates[0]))
    url = base + "_images_rectified_left.zip"
    source = RangeFile(url)
    with zipfile.ZipFile(source) as archive:
        infos = {int(Path(item.filename).stem): item for item in archive.infolist()
                 if re.fullmatch(r"\d{6}\.png", Path(item.filename).name)}
    if not infos or not set(args.indices) <= set(infos):
        raise ValueError("Requested image index absent from official ZIP directory")
    entries = []
    for index in sorted(set(args.indices)):
        info = infos[index]
        path = folder / "images_left" / f"{index:06d}.png"
        if not path.is_file():
            data = member_bytes(source, info)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            data = path.read_bytes()
            if (zlib.crc32(data) & 0xffffffff) != info.CRC:
                raise ValueError("Previously fetched member CRC differs from official ZIP")
        entries.append({"original_image_index": index, "zip_member": info.filename,
                        "zip_crc32": info.CRC, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                        "local_file": path.relative_to(root).as_posix()})
    report = {"source_status": "DSEC_OFFICIAL_RGB_ALIGNMENT_REFERENCE_ONLY", "sequence": args.sequence,
              "official_dsec_split": args.dsec_split,
              "created_utc": datetime.now(timezone.utc).isoformat(), "archive_url": url,
              "archive_bytes_not_fully_downloaded": source.size, "archive_etag": source.etag,
              "archive_directory_image_count": len(infos), "range_bytes_transferred_this_run": source.transferred,
              "metadata": metadata, "images": entries,
              "purpose": "Verify MOD RGB image index correspondence; not another stereo experiment or training run."}
    destination = root / "results/reports" / f"dsec_rgb_reference_{args.sequence}.json"
    if destination.is_file():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        by_index = {item["original_image_index"]: item for item in previous["images"] + entries}
        report["images"] = [by_index[index] for index in sorted(by_index)]
        report["range_bytes_transferred_total"] = previous.get("range_bytes_transferred_total", previous["range_bytes_transferred_this_run"]) + source.transferred
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sequence": args.sequence, "archive_images": len(infos), "fetched_images": len(entries),
                      "range_bytes": source.transferred, "full_archive_bytes": source.size}), flush=True)


if __name__ == "__main__":
    main()
