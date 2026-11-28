"""We replay the manuscript's core analyses from the recorded case-level scores."""

import argparse
import gzip
import json
import math
from pathlib import Path

from fingerprint_blend.statistics import measure_outcomes, test_hypotheses
from h1_revision_controls import sscd_comparison
from h1_revision_stats import analyze
from crop_alignment_stats import assess_control


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_scores(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check(actual, expected, label):
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in actual:
            check(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)) and len(actual) == len(expected):
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            check(left, right, f"{label}[{index}]")
    elif isinstance(actual, float) and isinstance(expected, (int, float)):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{label}: recomputed {actual!r}, archived {expected!r}")
    elif actual != expected:
        raise ValueError(f"{label}: recomputed {actual!r}, archived {expected!r}")


def replay(root):
    original = root / "data" / "original"
    revised = root / "data" / "revised"
    cfg = read_json(root / "fingerprint_blend" / "experiment.json")
    lock = read_json(original / "locked_protocol.json")
    archived_original = read_json(original / "final_report.json")
    original_rows = read_scores(original / "final_scores.jsonl.gz")
    assay = measure_outcomes(original_rows, lock["k"], lock["thresholds"], lock["sample_plan"], cfg)
    tests = test_hypotheses(original_rows, lock["k"], lock["thresholds"], assay, cfg)
    check(assay, archived_original["methods"], "original methods")
    check(tests, archived_original["hypotheses"], "original hypotheses")

    thresholds = read_json(revised / "calibration.json")
    revised_rows = read_scores(revised / "final_scores.jsonl.gz")
    results = analyze(revised_rows, thresholds["thresholds"])
    archived_revised = read_json(revised / "revised_h1.json")
    check(results, {key: archived_revised[key] for key in results}, "revised H1")
    baseline = sscd_comparison(revised_rows, thresholds["sscd_thresholds"], thresholds["thresholds"])
    check(baseline, archived_revised["sscd_baseline"], "SSCD baseline")

    aligned_rows = read_scores(revised / "crop_aligned_final_scores.jsonl.gz")
    indexed = {row["id"]: row for row in revised_rows}
    paired_original = [indexed[row["id"]] for row in aligned_rows]
    archived_crop = read_json(revised / "crop-alignment.json")
    crop = assess_control(paired_original, aligned_rows, archived_crop["original_crop_thresholds"],
                          archived_crop["aligned_thresholds"])
    check(crop, {key: archived_crop[key] for key in crop}, "crop alignment")
    return {"original_hypotheses": tests, "revised_h1": results, "crop_alignment": crop}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the recomputed JSON results at this path.")
    args = parser.parse_args()
    results = replay(Path(__file__).resolve().parent)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Verified original H1-H3, revised H1 under RGB/JPEG/crop, SSCD baseline and crop alignment.")
