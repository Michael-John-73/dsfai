"""We compare search and registration controls on paired evaluation cases."""

from collections import Counter

from fingerprint_blend.statistics import exact_lower, exact_upper
from h1_revision_stats import ALPHA, CONDITIONS, LIMIT, METHODS, RATIOS, TAIL, accepted, closest_threshold, effect_interval


def input_change_summary(rows):
    pixels = 512 * 512
    result = {}
    for condition in CONDITIONS:
        groups = {}
        for row in rows:
            totals = groups.setdefault(row["kind"], Counter())
            totals["n_cases"] += 1
            for query in row["queries"]:
                change = query[condition]["pixel_change"]
                absolute, changed = change["absolute_channel_sum"], change["changed_pixels"]
                if (not 0 <= changed <= pixels or not changed <= absolute <= changed * 3 * 255
                        or (condition == "rgb" and changed != 0)):
                    raise ValueError("저장된 픽셀 차이와 RGB 기준 조건이 일치하지 않습니다.")
                totals.update(n_queries=1, absolute_channel_sum=absolute, changed_pixels=changed)
        for counts in groups.values():
            positions = counts["n_queries"] * pixels
            counts["mean_absolute_channel_error"] = counts["absolute_channel_sum"] / (3 * positions)
            counts["changed_pixel_rate"] = counts["changed_pixels"] / positions
        result[condition] = groups
    return result


def sscd_cutoffs(calibration, original_rgb):
    if not calibration or any(row["kind"] != "negative" or len(row["queries"]) != 1 for row in calibration):
        raise ValueError("SSCD 기준값에는 보정 음성 사례별 단일 질의가 필요합니다.")
    return {"rgb": original_rgb, **{name: closest_threshold([row["queries"][0][name]["sscd_second_cosine"]
                                                             for row in calibration]) for name in CONDITIONS[1:]}}


def sscd_comparison(rows, cutoffs, thresholds):
    """We compare cosine-only top-two retrieval with B2 on the same cases and four ratios."""
    result = {}
    for name in CONDITIONS:
        by_ratio = {str(ratio): Counter() for ratio in RATIOS}
        differences = []
        negative_n = false_pairs = b2_false_pairs = 0
        for row in rows:
            if row["kind"] == "negative":
                negative_n += 1
                negative = row["queries"][0][name]
                false_pairs += negative["sscd_second_cosine"] > cutoffs[name]
                b2_false_pairs += bool(accepted(negative["B2"], thresholds[name]["B2"]))
                continue
            if tuple(q["ratio"] for q in row["queries"]) != RATIOS:
                raise ValueError("SSCD 대응 비교에는 원본 쌍당 네 혼합 비율이 필요합니다.")
            pair_difference = 0
            for q in row["queries"]:
                rec = q[name]
                truth = set(q["truth"])
                sscd = rec["sscd_second_cosine"] > cutoffs[name] and set(rec["anchors"][:2]) == truth
                b2 = set(accepted(rec["B2"], thresholds[name]["B2"])) == truth
                by_ratio[str(q["ratio"])].update(n=1, sscd_correct=int(sscd), b2_correct=int(b2),
                                                  b2_only=int(b2 and not sscd), sscd_only=int(sscd and not b2))
                pair_difference += int(b2) - int(sscd)
            differences.append(pair_difference / len(RATIOS))
        if len(differences) < 2 or not negative_n:
            raise ValueError("SSCD 비교를 위한 독립 양성 및 음성 사례가 부족합니다.")
        alpha = ALPHA / len(CONDITIONS)
        # We adjust three B0 and three B2 bounds as one six-comparison family.
        upper = exact_upper(false_pairs, negative_n, TAIL)
        b2_upper = exact_upper(b2_false_pairs, negative_n, TAIL)
        result[name] = {"cutoff": cutoffs[name], "per_ratio": by_ratio, "false_pairs": false_pairs,
                        "negative_n": negative_n, "upper": upper, "within_limit": upper <= LIMIT,
                        "risk_comparable": upper <= LIMIT and b2_upper <= LIMIT,
                        "b2_minus_sscd": effect_interval(differences, (-1, 1), alpha)}
    return result


def registration_contrast(packets, thresholds):
    """We average the weaker-missing minus stronger-missing contrast within each source pair."""
    if len(packets) < 2 or len({row["id"] for row in packets}) != len(packets):
        raise ValueError("미등록 대조를 위한 서로 다른 원본 쌍이 필요합니다.")
    result = {name: {} for name in CONDITIONS}
    expected = {(r, side) for r in (10, 90) for side in ("first_missing", "second_missing")}
    n = len(packets)
    # We adjust the tails across six contrasts, two directions, two discordant events and two endpoints.
    tail = ALPHA / (len(CONDITIONS) * len(METHODS) * 2 * 2 * 2)
    for name in CONDITIONS:
        for method in METHODS:
            totals = Counter()
            directional = {10: Counter(), 90: Counter()}
            for row in packets:
                observations = {(q["ratio"], q["gallery"]): bool(accepted(q[name][method], thresholds[name][method]))
                                for q in row["queries"]}
                if len(row["queries"]) != 4 or set(observations) != expected:
                    raise ValueError("미등록 대조에서 동일 원본 쌍의 네 대응 관측이 필요합니다.")
                for ratio, weak_side, strong_side in ((10, "first_missing", "second_missing"),
                                                      (90, "second_missing", "first_missing")):
                    weak, strong = observations[ratio, weak_side], observations[ratio, strong_side]
                    totals.update(weak=int(weak), strong=int(strong), weak_only=int(weak and not strong),
                                  strong_only=int(strong and not weak))
                    directional[ratio].update(weak_only=int(weak and not strong), strong_only=int(strong and not weak))
            lower = upper = 0.0
            for counts in directional.values():
                wins, losses = counts["weak_only"], counts["strong_only"]
                lower += (exact_lower(wins, n, tail) - exact_upper(losses, n, tail)) / 2
                upper += (exact_upper(wins, n, tail) - exact_lower(losses, n, tail)) / 2
            direction = "unresolved"
            if lower > 0:
                direction = "weak_missing_higher"
            elif upper < 0:
                direction = "strong_missing_higher"
            result[name][method] = {**totals, "direction": direction, "directions": 2*n, "per_first_weight": directional,
                                    "weak_minus_strong": {"estimate": (totals["weak"] - totals["strong"]) / (2*n),
                                                          "lower": lower, "upper": upper, "n": n}}
    return result
