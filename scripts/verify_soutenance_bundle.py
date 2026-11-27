"""Validate portable jury resources, scientific sources and all encoded video frames."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import unquote, urlsplit

import cv2
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references, self.ids = [], []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('href', 'src') and value:
                self.references.append(value)
            if name == 'id':
                self.ids.append(value)


def verify(project, folder):
    errors = []
    inventory_path = folder / 'inventaire_copies.json'
    inventory = json.loads(inventory_path.read_bytes())
    for row in inventory['files']:
        path = folder / row['destination_relative']
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            errors.append(f"Copied resource differs: {row['destination_relative']}")
        if row['byte_identical_copy'] and digest(project / row['source_relative']) != row['sha256']:
            errors.append(f"Copied source changed: {row['source_relative']}")
    evidence_path = folder / '01_DEMONSTRATION/demonstration_sources.json'
    evidence = json.loads(evidence_path.read_bytes())
    for row in evidence['sources'].values():
        if digest(project / row['path']) != row['sha256']:
            errors.append(f"Demonstration source changed: {row['path']}")
    for name, row in evidence['outputs'].items():
        if digest(evidence_path.parent / name) != row['sha256']:
            errors.append(f'Demonstration output changed: {name}')
    if (evidence['inference_calls'] != 0 or evidence['optimizer_updates'] != 0
            or evidence['new_threshold_selection'] or not evidence['separate_detection_and_stereo_experiments']):
        errors.append('Unexpected scientific execution or experiment mixing')

    html_path = folder / '00_OUVRIR_DEMONSTRATION.html'
    html = html_path.read_text(encoding='utf-8')
    parsed = Links()
    parsed.feed(html)
    if len(parsed.ids) != len(set(parsed.ids)):
        errors.append('Repeated HTML IDs')
    for reference in parsed.references:
        url = urlsplit(reference)
        if url.scheme or url.netloc:
            errors.append(f'Nonlocal HTML resource: {reference}')
        elif not url.path and url.fragment and unquote(url.fragment) not in parsed.ids:
            errors.append(f'Missing HTML anchor: {reference}')
        elif url.path:
            path = (folder / unquote(url.path)).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.exists():
                errors.append(f'Missing or nonportable HTML resource: {reference}')
    javascript = '\n'.join(re.findall(r'<script(?:\s[^>]*)?>(.*?)</script>', html, flags=re.S))
    node = shutil.which('node')
    js_status = 'NOT_AVAILABLE'
    if node:
        result = subprocess.run([node, '--check', '-'], input=javascript, text=True, capture_output=True, timeout=20)
        js_status = 'PASS' if result.returncode == 0 else 'FAIL'
        if result.returncode:
            errors.append(f'JavaScript syntax: {result.stderr}')

    video_path = folder / '01_DEMONSTRATION/demo_generale_pfe.mp4'
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError('The encoded MP4 cannot be opened')
    fps = capture.get(cv2.CAP_PROP_FPS)
    size = [round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    fourcc = round(capture.get(cv2.CAP_PROP_FOURCC))
    codec = ''.join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    samples = {round((chapter['start_seconds'] + chapter['duration_seconds'] / 2) * fps): i
               for i, chapter in enumerate(evidence['chapters'])}
    contact = Image.new('RGB', (1920, 1080))
    decoded = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if decoded in samples:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((640, 360), Image.Resampling.LANCZOS)
                index = samples[decoded]
                contact.paste(image, ((index % 3) * 640, (index // 3) * 360))
            decoded += 1
    finally:
        capture.release()
    if decoded != evidence['frame_count'] or size != [1920, 1080] or abs(fps - 10) > 1e-6 or codec.lower() != 'h264':
        errors.append(f'Unexpected complete video decode: {decoded}, {size}, {fps}, {codec}')
    contact_path = folder / '07_PROTOCOLES_ET_REPRODUCTIBILITE/verification_video_encodee.png'
    contact.save(contact_path)
    with Image.open(folder / '01_DEMONSTRATION/demo_generale_pfe.gif') as image:
        gif_frames, gif_size = image.n_frames, image.size
        duration_ms = 0
        for i in range(image.n_frames):
            image.seek(i)
            duration_ms += image.info.get('duration', 0)
    if gif_size != (960, 540) or duration_ms != evidence['gif_duration_seconds'] * 1000:
        errors.append('GIF summary size or duration differs')
    protected = json.loads((project / 'results/reports/project_deep_audit_before.json').read_bytes())['protected_files']
    for name, expected in protected.items():
        if digest(project / name) != expected:
            errors.append(f'Protected official artifact changed: {name}')
    return {'status': 'PASS' if not errors else 'FAIL', 'verified_utc': datetime.now(timezone.utc).isoformat(),
            'errors': errors, 'copied_resources': len(inventory['files']),
            'byte_identical_copies': sum(row['byte_identical_copy'] for row in inventory['files']),
            'inventory_sha256': digest(inventory_path), 'html_local_references_checked': len(parsed.references),
            'html_sha256': digest(html_path), 'javascript_syntax': js_status,
            'browser_visual_check': 'NOT_RUN_LOCAL_FILE_PROTOCOL_BLOCKED_BY_BROWSER_TOOL_POLICY',
            'video': {'sha256': digest(video_path), 'decoded_frames': decoded, 'fps': fps,
                      'fps_scope': 'Encoded playback cadence, not detector throughput',
                      'size': size, 'codec': codec, 'duration_seconds': decoded / fps},
            'gif': {'frames': gif_frames, 'size': gif_size, 'duration_seconds': duration_ms / 1000},
            'protected_artifacts_unchanged': len(protected),
            'decode_contact_sheet': contact_path.relative_to(folder).as_posix(),
            'script_sha256': digest(__file__), 'new_inference_or_training': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--folder', type=Path, default=ROOT.parent / 'DOSSIER_SOUTENANCE_PFE')
    args = parser.parse_args()
    record = verify(args.project.resolve(), args.folder.resolve())
    (args.folder / 'VERIFICATION_DOSSIER.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=2))
    if record['status'] != 'PASS':
        raise SystemExit(1)
