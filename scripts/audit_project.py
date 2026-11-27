"""Check source syntax, notebooks, local links and protected artifacts without inference."""

import argparse
import ast
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
from zipfile import ZipFile, BadZipFile


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def source_files(root):
    paths = [path for folder in ('src', 'scripts', 'tests', 'configs', 'notebooks', 'docs')
             for path in (root / folder).rglob('*') if path.is_file() and '__pycache__' not in path.parts]
    return sorted(set(paths + [path for path in root.iterdir() if path.is_file()]))


def inspect_sources(root):
    syntax_errors, notebook_errors, json_errors, broken_links = [], [], [], []
    python_count = notebook_count = json_count = code_cells = 0
    for path in source_files(root):
        name = path.relative_to(root).as_posix()
        if path.suffix == '.py':
            python_count += 1
            try:
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=name)
            except (SyntaxError, UnicodeError) as error:
                syntax_errors.append({'path': name, 'error': str(error)})
        elif path.suffix == '.ipynb':
            notebook_count += 1
            try:
                notebook = json.loads(path.read_text(encoding='utf-8'))
                if notebook['nbformat'] != 4 or not isinstance(notebook['cells'], list):
                    raise ValueError('Expected a notebook format 4 cell list')
                ids = [cell['id'] for cell in notebook['cells']]
                if len(ids) != len(set(ids)):
                    raise ValueError('Repeated notebook cell IDs')
                for index, cell in enumerate(notebook['cells']):
                    if cell['cell_type'] == 'code':
                        code_cells += 1
                        ast.parse(''.join(cell['source']), filename=f'{name}:cell{index}')
                        if any(output.get('output_type') == 'error' for output in cell.get('outputs', [])):
                            raise ValueError(f'Stored execution error in cell {index}')
            except (KeyError, TypeError, ValueError, SyntaxError, UnicodeError) as error:
                notebook_errors.append({'path': name, 'error': str(error)})
        elif path.suffix == '.json':
            json_count += 1
            try:
                json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError) as error:
                json_errors.append({'path': name, 'error': str(error)})
        elif path.suffix == '.md':
            text = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
            for match in re.finditer(r'!?\[[^\]]*\]\((?:<([^>]+)>|([^\s()]+))\)', text):
                target = unquote(match.group(1) or match.group(2)).split('#', 1)[0]
                if target and not urlsplit(target).scheme and not (path.parent / target).exists():
                    broken_links.append({'path': name, 'target': target})
    return {'python_files': python_count, 'notebooks': notebook_count, 'notebook_code_cells': code_cells,
            'json_files': json_count, 'json_errors': json_errors,
            'python_syntax_errors': syntax_errors, 'notebook_errors': notebook_errors,
            'broken_local_markdown_links': broken_links,
            'scope': 'AST parsing and local file-link existence; no notebook execution, URL or Markdown-anchor verification'}


def read_junit(path):
    tree = ET.parse(path).getroot()
    suites = [tree] if tree.tag == 'testsuite' else list(tree.findall('testsuite'))
    if not suites:
        raise ValueError('No JUnit test suite found')
    totals = {key: sum(int(suite.get(key, '0')) for suite in suites)
              for key in ('tests', 'failures', 'errors', 'skipped')}
    if totals['tests'] < 1:
        raise ValueError('JUnit report has no tests')
    return {**totals, 'sha256': digest(path)}


def inspect_kits(root):
    """Check the new code-only releases against the current source bytes."""
    directory = root / 'deliverables/audited_20261114'
    archives, problems, notebooks = [], [], []
    for path in sorted(directory.rglob('*.zip')):
        try:
            with ZipFile(path) as archive:
                names = archive.namelist()
                if len(names) != len(set(names)) or archive.testzip() is not None:
                    raise ValueError('Duplicate or CRC-invalid member')
                checked = 0
                for name in names:
                    if name.startswith(('src/', 'scripts/', 'configs/', 'docs/')):
                        if archive.read(name) != (root / name).read_bytes():
                            raise ValueError(f'Archived source differs: {name}')
                        checked += 1
                weights = json.loads(archive.read('weights_info.json'))
                if sha256(archive.read(weights['cache_file'])).hexdigest() != weights['sha256']:
                    raise ValueError('Bundled ImageNet backbone hash differs')
            archives.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                             'sha256': digest(path), 'source_members_checked': checked, 'crc': 'PASS'})
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            problems.append({'path': str(path), 'error': str(error)})
    for path in sorted(directory.rglob('*.ipynb')):
        source = root / 'notebooks' / path.name
        if not source.is_file() or source.read_bytes() != path.read_bytes():
            problems.append({'path': str(path), 'error': 'Notebook differs from current source'})
        notebooks.append(path.relative_to(root).as_posix())
    return {'archives': archives, 'notebooks': notebooks, 'problems': problems,
            'status': 'PASS' if len(archives) == 4 and len(notebooks) == 5 and not problems else 'FAIL'}


def inspect_phase5_correction(root):
    """Prove that the correction leaves every pre-existing score/timing intact."""
    folder = root / 'results/reports'
    baseline = json.loads((folder / 'project_deep_audit_phase5_before.json').read_bytes())
    path = folder / 'project_deep_audit_phase5_before.zip'
    snapshot_ok = digest(path) == baseline['archive_sha256']
    changed = [name for name, original in baseline['files'].items() if digest(root / name) != original]
    duel_path = 'results/metrics/phase5_detector_duel.csv'
    with ZipFile(path) as archive:
        before = list(csv.DictReader(io.StringIO(archive.read(duel_path).decode('utf-8-sig'))))
    with (root / duel_path).open(encoding='utf-8-sig', newline='') as stream:
        after = list(csv.DictReader(stream))
    expected_changes = {'training_peak_allocated_bytes', 'training_peak_status'}
    same_runs = [row['run'] for row in before] == [row['run'] for row in after]
    preserved = same_runs and all(old[key] == new[key] for old, new in zip(before, after, strict=True)
                                  for key in old if key not in expected_changes)
    allowed_files = {duel_path, 'results/reports/phase5_consolidation.json'}
    return {'status': 'PASS' if snapshot_ok and preserved and set(changed) <= allowed_files else 'FAIL',
            'snapshot_intact': snapshot_ok, 'pre_existing_score_and_latency_fields_unchanged': preserved,
            'changed_files': changed, 'allowed_changed_duel_fields': sorted(expected_changes),
            'files_identical_to_previous_consolidation': len(baseline['files']) - len(changed)}


def audit(root, baseline_path, junit_path):
    root = Path(root).resolve()
    baseline = json.loads(Path(baseline_path).read_bytes())
    static = inspect_sources(root)
    tests = read_junit(junit_path)
    kits = inspect_kits(root)
    derived = inspect_phase5_correction(root)
    current = {path.relative_to(root).as_posix(): digest(path) for path in source_files(root)}
    before = baseline['source_files']
    protected = {name: {'expected_sha256': expected,
                       'actual_sha256': digest(root / name) if (root / name).is_file() else None}
                 for name, expected in baseline['protected_files'].items()}
    protected_ok = all(row['expected_sha256'] == row['actual_sha256'] for row in protected.values())
    snapshot = root / 'results/reports/project_deep_audit_source_before.zip'
    snapshot_ok = snapshot.is_file() and digest(snapshot) == baseline['source_snapshot_sha256']
    checks = {'python_syntax': not static['python_syntax_errors'],
              'notebooks': not static['notebook_errors'],
              'json_syntax': not static['json_errors'],
              'local_markdown_links': not static['broken_local_markdown_links'],
              'full_pytest_suite': not (tests['failures'] or tests['errors'] or tests['skipped']),
              'protected_artifacts_unchanged': protected_ok, 'original_source_snapshot_intact': snapshot_ok,
              'corrected_colab_kits': kits['status'] == 'PASS',
              'derived_scores_and_latencies_unchanged': derived['status'] == 'PASS'}
    return {'status': 'PASS' if all(checks.values()) else 'FAIL',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'checks': checks,
            'baseline_sha256': digest(baseline_path), 'script_sha256': digest(__file__),
            'static': static, 'pytest': tests, 'protected_files': protected, 'colab_kits': kits,
            'phase5_correction': derived,
            'source_files_changed': {name: {'before_sha256': before[name], 'after_sha256': current[name]}
                                     for name in sorted(before.keys() & current.keys()) if before[name] != current[name]},
            'source_files_added': {name: current[name] for name in sorted(current.keys() - before.keys())},
            'source_files_removed': sorted(before.keys() - current.keys()),
            'scope': 'Technical consistency audit; no training, new dataset inference, external browsing or proof of absence of all bugs'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'results/reports/project_deep_audit_before.json')
    parser.add_argument('--junit', type=Path, default=ROOT / 'results/reports/project_deep_audit_pytest.xml')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reports/project_deep_audit_after.json')
    args = parser.parse_args()
    result = audit(ROOT, args.baseline, args.junit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'checks': result['checks'],
                      'tests': result['pytest']['tests'], 'output': str(args.output)}, indent=2))
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
