"""Package the verified official test inputs without computing predictions."""

from collections import Counter
import json
from pathlib import Path, PureWindowsPath
import sys

from build_colab_bundle import build_data, dump_json
from colab_setup import PATH_KEYS, sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables/final_evaluation_colab"
sys.path.insert(0, str(ROOT / "src"))

from pfe_events.mod_data import ModFrameDataset


def portable_test_inputs():
    config = json.loads((ROOT / "configs/phase4_detection.json").read_text(encoding="utf-8"))
    source = ROOT / config["manifest"]
    source_sha = sha256_file(source)
    summary = json.loads((ROOT / "results/reports/dsec_mod_manifest_summary.json").read_text(encoding="utf-8"))
    if source_sha != summary["manifest_sha256"]:
        raise ValueError("The source manifest differs from the verified manifest summary")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    dataset = ModFrameDataset(source, "test", c_max=12, require_rgb=False)
    expected = {item["sequence"]: item["annotations"] for item in summary["sequences"] if item["split"] == "test"}
    counts = Counter(row["sequence"] for row in dataset.rows)
    if (len(dataset) != 2819 or len(counts) != 5 or counts != expected
            or set(counts) != set(config["split"]["test_sequences"])):
        raise ValueError("The official test package requires the verified 2819 rows over five sequences")
    data_root = Path(config["dataset_root"]).resolve(strict=True)
    windows_root = PureWindowsPath(data_root)
    rows, files = [], {}
    for original in dataset.rows:
        row = dict(original)
        for key in PATH_KEYS:
            relative = PureWindowsPath(row[key]).relative_to(windows_root)
            row[key] = relative.as_posix()
            if key != "rgb_path" and row[key] not in files:
                source_file = data_root.joinpath(*relative.parts).resolve(strict=True)
                if not source_file.is_relative_to(data_root) or not source_file.is_file():
                    raise ValueError(f"Test input is outside the dataset root: {source_file}")
                files[row[key]] = source_file
        rows.append(row)
    if len(files) != 2829:
        raise ValueError("Expected 2819 annotations, five event streams and five rectification maps")
    portable = {key: value for key, value in manifest.items() if key != "rows"}
    portable.update(path_style="relative_to_dataset_root", upstream_manifest_sha256=source_sha,
                    partition_counts={"test": 2819}, c_max=12.0, rows=rows)
    return portable, dict(sorted(files.items()))


def main():
    portable, files = portable_test_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inventory = build_data(portable, files, output=OUTPUT, archive_name="dsec_mod_test_inputs.zip",
                           inventory_name="test_files_manifest.json")
    dump_json(OUTPUT / "portable_test_manifest.json", portable)
    print(f"Official test inputs prepared: {len(portable['rows'])} rows, {len(inventory['files'])} files")


if __name__ == "__main__":
    main()
