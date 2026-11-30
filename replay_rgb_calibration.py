"""We compare two RGB calibrations on identical saved scores. Run with --output to save the results."""

import argparse
from collections import Counter
import json
from pathlib import Path

from fingerprint_blend.statistics import choose_thresholds, measure_outcomes, test_hypotheses
from h1_revision_stats import (
    ALPHA, CALIBRATION_RISK_FRACTION, LIMIT, METHODS, TAIL,
    assess_risk, closest_threshold, effect_interval, positive_effects,
)
from replay_results import check, read_json, read_scores


def risk_counts(rows, thresholds):
    result = {}
    for method, threshold in thresholds.items():
        risk = assess_risk(rows, "rgb", method, threshold)
        result[method] = {key: risk[key] for key in ("n", "false_pairs", "rate", "upper", "certified")}
    return result


def summarize(final, partial, thresholds):
    effects, _ = positive_effects(final, "rgb", thresholds)
    return {
        "thresholds": thresholds,
        "moderate": effect_interval(effects[:, 0], (-1, 1), ALPHA / 2),
        "severe": effect_interval(effects[:, 1], (-1, 1), ALPHA / 2),
        "interaction": effect_interval(effects[:, 2], (-2, 2), ALPHA),
        "mixed_negatives": risk_counts(final, thresholds),
        "one_registered_source": risk_counts(partial, thresholds),
    }


def replay(root):
    original = root / "data" / "original"
    revised = root / "data" / "revised"
    original_rows = read_scores(original / "final_scores.jsonl.gz")
    lock = read_json(original / "locked_protocol.json")
    cfg = read_json(root / "fingerprint_blend" / "experiment.json")
    measures = measure_outcomes(original_rows, lock["k"], lock["thresholds"], lock["sample_plan"], cfg)
    tests = test_hypotheses(original_rows, lock["k"], lock["thresholds"], measures, cfg)
    check(tests["H1"], read_json(original / "hypothesis_tests.json")["hypotheses"]["H1"], "original H1")

    first = [r for r in read_scores(original / "calibration_scores.jsonl.gz") if r["kind"] == "negative"]
    second = read_scores(revised / "calibration_scores.jsonl.gz")
    final = read_scores(revised / "final_scores.jsonl.gz")
    partial = [r for r in read_scores(revised / "precision_scores.jsonl.gz") if r["kind"] == "negative"]
    if (len(first) != 160 or len(second) != 400 or any(r["kind"] != "negative" for r in second)
            or len(partial) != 2504 or any(r["negative_type"] != "one_known_blend" or
                                         len(r["queries"]) != 1 or len(r["queries"][0]["truth"]) != 1
                                         for r in partial)):
        raise ValueError("Calibration or partial-registration cohort differs from the reported design.")
    all_ids = [r["id"] for cohort in (first, second, final, partial) for r in cohort]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Calibration, revised test, and partial-registration cases must be disjoint.")

    risk_fraction = LIMIT * CALIBRATION_RISK_FRACTION
    order_thresholds = choose_thresholds(first, lock["k"], risk_fraction)
    primary = {m: order_thresholds[m] for m in METHODS}
    check(primary, read_json(revised / "calibration.json")["thresholds"]["rgb"], "locked RGB thresholds")
    alternate = {m: closest_threshold([r["queries"][0]["rgb"][m]["score"] for r in second]) for m in METHODS}
    primary_report = summarize(final, partial, primary)
    alternate_report = summarize(final, partial, alternate)
    archived = read_json(revised / "revised_h1.json")["conditions"]["rgb"]
    for key in ("moderate", "severe", "interaction"):
        check(primary_report[key], archived[key], key)
    archived_partial = read_json(revised / "precision-supplement-report.json")["one_known"]["rgb"]
    for m in METHODS:
        for key in ("false_pairs", "n", "upper"):
            check(primary_report["mixed_negatives"][m][key], archived["risk"][m][key], "mixed " + key)
            check(primary_report["one_registered_source"][m][key], archived_partial[m][key], "partial " + key)

    # Count each distinct pair of thresholds once and retain its multiplicity over omissions.
    omissions = Counter()
    for i in range(len(first)):
        thresholds = choose_thresholds(first[:i] + first[i+1:], lock["k"], risk_fraction)
        omissions[tuple(thresholds[m] for m in METHODS)] += 1
    leave_one_out = []
    for values, count in omissions.items():
        thresholds = dict(zip(METHODS, values, strict=True))
        leave_one_out.append({"omissions": count, "thresholds": thresholds,
                              "mixed_negatives": risk_counts(final, thresholds)})

    return {
        "units": "Rates, paired differences and interval endpoints are fractions.",
        "inference": {
            "interaction": "Two-sided 95% empirical Bernstein interval on one observation per source pair.",
            "moderate_severe": "Two separately estimated contrasts with simultaneous 95% coverage within a calibration.",
            "risk_upper": f"One-sided Clopper-Pearson, per-endpoint alpha {TAIL:.10g} (0.05/6).",
            "coverage": "Intervals condition on fixed thresholds. The two calibration analyses reuse test cases. "
                        "Risk bounds for mixed negatives and the separate one-source cohort apply to separate families. "
                        "No simultaneous coverage claim spans the two calibrations or the two cohorts.",
        },
        "original_assigned_90_10_H1": tests["H1"],
        "primary_160": primary_report,
        "post_hoc_400": alternate_report,
        "leave_one_out_original_160": leave_one_out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Write the full-precision JSON results.")
    mode.add_argument("--check", action="store_true", help="Compare the recalculation to the saved supplement.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    result = replay(root)
    if args.check:
        expected = read_json(root / "data" / "revised" / "rgb-calibration-sensitivity.json")
        check(result, expected, "RGB calibration sensitivity")
        print("Verified the primary and alternative RGB calibrations and both negative cohorts.")
    else:
        report = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(report, encoding="utf-8", newline="\n")
        else:
            print(report, end="")
