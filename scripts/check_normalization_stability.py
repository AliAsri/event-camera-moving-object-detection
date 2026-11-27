"""Check train-only normalization sensitivity without changing the frozen scale."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfe_events.mod_data import fit_c_max


def check_stability(manifest, reference, *, samples_per_sequence=30):
    """Compare a larger deterministic train sample with the original fit."""
    manifest, reference = Path(manifest), Path(reference)
    raw = reference.read_bytes()
    baseline = json.loads(raw)
    digest = sha256(manifest.read_bytes()).hexdigest()
    if baseline.get("manifest_sha256") != digest or baseline.get("fit_split") != "train":
        raise ValueError("Reference must describe this manifest and train-only normalization.")
    original_samples = baseline["samples_per_sequence_requested"]
    if (isinstance(samples_per_sequence, bool) or not isinstance(samples_per_sequence, int)
            or samples_per_sequence <= original_samples):
        raise ValueError("Use more samples per sequence than the original train fit.")
    fixed = float(baseline["c_max"])
    if not 0 < fixed < float("inf") or baseline.get("percentile_method") != "higher":
        raise ValueError("Reference must have a finite positive scale and method=higher.")
    enlarged = fit_c_max(manifest, percentile=baseline["percentile"],
                         samples_per_sequence=samples_per_sequence,
                         window_us=baseline["window_us"])
    if enlarged["manifest_sha256"] != digest or enlarged["fit_split"] != "train":
        raise ValueError("Train fit provenance changed during the check.")
    if set(enlarged["fit_sequences"]) != set(baseline["fit_sequences"]):
        raise ValueError("Train sequence population changed.")
    return {
        "status": "COMPLETE_TRAIN_ONLY_SENSITIVITY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Posthoc train-only sampling diagnostic; no config update or new training.",
        "source_status": enlarged["source_status"],
        "manifest_sha256": digest,
        "reference_path": str(reference.resolve()), "reference_sha256": sha256(raw).hexdigest(),
        "original_windows": len(baseline["selected_samples"]),
        "enlarged_windows": len(enlarged["selected_samples"]),
        "frozen_c_max": fixed, "enlarged_sample_c_max": enlarged["c_max"],
        "difference_counts": enlarged["c_max"] - fixed,
        "relative_difference_pct": 100 * (enlarged["c_max"] - fixed) / fixed,
        "same_empirical_percentile": enlarged["c_max"] == fixed,
        "configuration_modified": False, "held_out_events_used": False,
        "interpretation_limit": "A sampled sensitivity check does not establish population convergence. "
                                "Any future scale change requires a separate trained model.",
        "enlarged_train_fit": enlarged,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/derived/dsec_mod/manifest.json")
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "results/reports/dsec_mod_train_normalization.json")
    parser.add_argument("--samples-per-sequence", type=int, default=30)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/reports/priority_normalization_stability.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new diagnostic output; existing files are preserved.")
    report = check_stability(args.manifest, args.reference,
                             samples_per_sequence=args.samples_per_sequence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "original_windows", "enlarged_windows", "frozen_c_max",
        "enlarged_sample_c_max", "relative_difference_pct")}), flush=True)


if __name__ == "__main__":
    main()
