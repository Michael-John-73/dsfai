"""We estimate the revised hypothesis using case-level inference."""

import math
from collections import Counter

import numpy as np
from scipy.stats import binom

from fingerprint_blend.design import NEGATIVE_TYPES
from fingerprint_blend.statistics import exact_lower, exact_upper


METHODS = ("B1", "B2")
CONDITIONS = ("rgb", "jpeg", "crop")
RATIOS = (10, 25, 75, 90)
ALPHA = 0.05
LIMIT = 0.01
EFFECT = 0.05
POWER = 0.90
CALIBRATION_RISK_FRACTION = 0.25
PLANNING_RATE_FLOOR = 0.002
PAIR_RMSE_PENALTY = 2
TAIL = ALPHA / (len(CONDITIONS) * len(METHODS))


def accepted(method, threshold):
    return method["pair"] if method["score"] is not None and method["score"] > threshold else []


def pair_score(single_rmse, pair_rmse):
    return single_rmse - PAIR_RMSE_PENALTY * pair_rmse


def closest_threshold(scores):
    values = sorted((score if score is not None else -4.0 for score in scores), reverse=True)
    if not values:
        raise ValueError("변형별 보정 음성 점수가 필요합니다.")
    return values[math.floor(len(values) * LIMIT * CALIBRATION_RISK_FRACTION)]


def cutoff_counts(scores, threshold):
    valid = [score for score in scores if score is not None]
    if not math.isfinite(threshold) or not all(math.isfinite(score) for score in valid):
        raise ValueError("보정 점수 또는 임계값이 유한하지 않습니다.")
    return {"threshold": threshold, "n": len(scores), "no_score": len(scores) - len(valid),
            "above": sum(s > threshold for s in valid), "equal": sum(s == threshold for s in valid),
            "below": sum(s < threshold for s in valid)}


def assess_risk(rows, condition, method, threshold):
    negatives = [row for row in rows if row["kind"] == "negative"]
    if not negatives:
        raise ValueError("독립 음성 사례가 없습니다.")
    types = {key: [0, 0] for key in NEGATIVE_TYPES}
    for row in negatives:
        record = types[row["negative_type"]]
        record[0] += int(bool(accepted(row["queries"][0][condition][method], threshold)))
        record[1] += 1
    count = sum(hit for hit, _ in types.values())
    upper = exact_upper(count, len(negatives), TAIL)
    hit, n = types["one_known_blend"]
    subset_upper = exact_upper(hit, n, TAIL) if n else None
    return {"false_pairs": count, "n": len(negatives), "rate": count / len(negatives),
            "upper": upper, "certified": upper <= LIMIT,
            "one_known_blend": {"false_pairs": hit, "n": n, "upper": subset_upper},
            "types": {key: {"false_pairs": hit, "n": n} for key, (hit, n) in types.items()}}


def positive_effects(rows, condition, thresholds):
    outcomes = []
    diagnostics = {str(ratio): {method: Counter() for method in METHODS} for ratio in RATIOS}
    for row in rows:
        if row["kind"] != "positive":
            continue
        if tuple(q["ratio"] for q in row["queries"]) != RATIOS:
            raise ValueError(f"개정 H1의 네 대응 비율이 다릅니다 - {row['id']}")
        differences = []
        for query in row["queries"]:
            truth = set(query["truth"])
            record = query[condition]
            anchor_count = len(truth.intersection(record["anchors"]))
            correct = []
            for method in METHODS:
                candidate = record[method]
                adopted = accepted(candidate, thresholds[method])
                pre_correct = set(candidate["pair"]) == truth
                post_correct = set(adopted) == truth
                available = anchor_count >= (2 if method == "B1" else 1)
                counters = diagnostics[str(query["ratio"])][method]
                counters.update({"n": 1, "correct_before_cutoff": int(pre_correct),
                                 "first_list_truth_missing": int(anchor_count < 2),
                                 "true_pair_outside_allowed_search": int(not available),
                                 "eligible_truth_selected_wrong": int(available and not pre_correct),
                                 "no_valid_pair": int(not candidate["pair"]),
                                 "wrong_candidate": int(bool(candidate["pair"]) and not pre_correct),
                                 "correct": int(post_correct), "deferred": int(not adopted),
                                 "deferred_correct": int(pre_correct and not adopted),
                                 "wrong_accepted": int(bool(adopted) and not post_correct),
                                 "correct_outside_shortlist": int(post_correct and anchor_count < 2)})
                correct.append(post_correct)
            differences.append(int(correct[1]) - int(correct[0]))
        d10, d25, d75, d90 = differences
        moderate, severe = (d25 + d75) / 2, (d10 + d90) / 2
        outcomes.append((moderate, severe, moderate - severe))
    if len(outcomes) < 2:
        raise ValueError("최소 두 독립 양성 원본 쌍이 필요합니다.")
    return np.asarray(outcomes), diagnostics


def effect_interval(values, bounds, alpha=ALPHA):
    left, right = bounds
    n = len(values)
    mean = float(np.mean(values))
    width = right - left
    log_term = math.log(4 / alpha)
    half = math.sqrt(2 * float(np.var(values, ddof=1)) * log_term / n) + 7 * width * log_term / (3 * (n - 1))
    return {"estimate": mean, "lower": max(left, mean - half), "upper": min(right, mean + half), "n": n}


def classify(interaction, moderate, severe, certified):
    return {"risk_certified": certified,
            "direction_supported": certified and interaction["lower"] > 0,
            "material_positive_excluded": certified and interaction["upper"] < EFFECT,
            "opposite_direction": certified and interaction["upper"] < 0,
            "uncertain": certified and interaction["lower"] <= 0 and interaction["upper"] >= EFFECT,
            "ranking_reversal": certified and moderate["lower"] > 0 and severe["upper"] < 0}


def threshold_decomposition(rows, condition, thresholds, clean_effect, operational_effect):
    """We replay paired query scores at the frozen RGB cutoff."""
    fixed, _ = positive_effects(rows, condition, thresholds["rgb"])
    fixed_effect = fixed[:, 2]
    # We group two input changes and two recalibration changes into one diagnostic family.
    alpha = ALPHA / (2 * (len(CONDITIONS) - 1))
    negative_cases = {method: Counter() for method in METHODS}
    for row in rows:
        if row["kind"] != "negative":
            continue
        query = row["queries"][0]
        for method in METHODS:
            rgb_threshold = thresholds["rgb"][method]
            rgb = bool(accepted(query["rgb"][method], rgb_threshold))
            transformed = query[condition][method]
            fixed_cut = bool(accepted(transformed, rgb_threshold))
            corrected = bool(accepted(transformed, thresholds[condition][method]))
            negative_cases[method].update({
                "n": 1, "false_pairs_rgb": int(rgb), "false_pairs_fixed": int(fixed_cut),
                "false_pairs_calibrated": int(corrected),
                "input_added": int(fixed_cut and not rgb), "input_removed": int(rgb and not fixed_cut),
                "recalibration_added": int(corrected and not fixed_cut),
                "recalibration_removed": int(fixed_cut and not corrected)})
    return {"input_at_rgb_thresholds": effect_interval(fixed_effect - clean_effect, (-4, 4), alpha),
            "recalibration_on_attack": effect_interval(operational_effect - fixed_effect, (-4, 4), alpha),
            "negative_cases": negative_cases}


def analyze(rows, thresholds):
    result, effects = {}, {}
    for condition in CONDITIONS:
        risk = {method: assess_risk(rows, condition, method, thresholds[condition][method]) for method in METHODS}
        samples, diagnostic = positive_effects(rows, condition, thresholds[condition])
        moderate = effect_interval(samples[:, 0], (-1, 1), ALPHA / 2)
        severe = effect_interval(samples[:, 1], (-1, 1), ALPHA / 2)
        interaction = effect_interval(samples[:, 2], (-2, 2))
        gates = classify(interaction, moderate, severe, all(info["certified"] for info in risk.values()))
        result[condition] = {"risk": risk, "moderate": moderate, "severe": severe, "interaction": interaction,
                             "decision": gates, "ratio_diagnostics": diagnostic}
        effects[condition] = samples[:, 2]
    return {"primary": "rgb", "per_limit_tail": TAIL, "conditions": result,
            "paired_change_from_rgb": {name: effect_interval(effects[name] - effects["rgb"], (-4, 4), ALPHA / 2)
                                       for name in CONDITIONS if name != "rgb"},
            "threshold_decomposition": {name: threshold_decomposition(rows, name, thresholds, effects["rgb"],
                                                                      effects[name])
                                        for name in CONDITIONS if name != "rgb"}}


def positive_power_plan(values, ceiling, seed, progress):
    # We exponentially tilt the observed lattice to the prespecified 5-point effect.
    # We add a half count per cell to keep all bounded outcomes available.
    support = np.arange(-2, 2.5, 0.5)
    values = np.asarray(values)
    if ceiling < 2 or values.ndim != 1 or not len(values) or not np.isin(values, support).all():
        raise ValueError("표본 산정에는 유효한 개발 쌍별 효과와 2 이상의 표본수 상한이 필요합니다.")
    base = np.bincount(np.rint((values + 2) * 2).astype(int), minlength=len(support)) + 0.5
    lo, hi = -100.0, 100.0
    for _ in range(60):
        tilt = (lo + hi) / 2
        logits = tilt * support
        p = base * np.exp(logits - logits.max())
        p /= p.sum()
        if p @ support < EFFECT:
            lo = tilt
        else:
            hi = tilt
    # We include a higher-variance alternative at the same mean.
    extremes = np.zeros_like(p)
    extremes[0], extremes[-1] = (2 - EFFECT) / 4, (2 + EFFECT) / 4
    probabilities = (p, 0.9 * p + 0.1 * extremes)
    generator = np.random.default_rng(seed)
    trials = 12000
    sizes = sorted({*range(200, ceiling + 1, 50), ceiling})
    # We adjust for the size search and the two simulated distributions.
    comparisons = len(sizes) * len(probabilities)
    mc_tail = ALPHA / comparisons
    search = []
    plan = {"ceiling": ceiling, "trials": trials, "seed": seed, "design_effect": EFFECT,
            "development_n": len(values), "support": support.tolist(),
            "probabilities": [row.tolist() for row in probabilities], "power_target": POWER,
            "mc_family_confidence": 1 - ALPHA, "mc_family_size": comparisons, "mc_tail": mc_tail,
            "candidate_sizes": sizes, "scenario_order": ["tilted_development", "higher_variance"],
            "search": search}
    progress.update(0, len(sizes), "개정 H1 양성 검정력 산정", force=True)
    for index, n in enumerate(sizes, 1):
        progress.check()
        hits = []
        for probability in probabilities:
            counts = generator.multinomial(n, probability, size=trials)
            mean = counts @ support / n
            variance = np.maximum(0, (counts @ support**2 - n * mean**2) / (n - 1))
            half = np.sqrt(2 * variance * math.log(4 / ALPHA) / n) + 28 * math.log(4 / ALPHA) / (3 * (n - 1))
            hits.append(int(np.count_nonzero(mean > half)))
        estimates = [x / trials for x in hits]
        lower = [exact_lower(x, trials, mc_tail) for x in hits]
        search.append({"n": n, "successes": hits, "estimated_power": estimates, "power_lower": lower})
        progress.update(index, len(sizes), f"양성 {n:,}쌍 검정력 산정")
        if min(lower) >= POWER:
            return {**plan, "n": n, "simulated_power": estimates, "simulated_power_lower": lower}
    return {**plan, "n": None, "simulated_power_at_ceiling": search[-1]["estimated_power"],
            "simulated_power_lower_at_ceiling": search[-1]["power_lower"]}


def negative_power_plan(rates, ceiling):
    sizes = np.arange(2, ceiling + 1)
    allowed = binom.ppf(TAIL, sizes, LIMIT).astype(int)
    allowed -= binom.cdf(allowed, sizes, LIMIT) > TAIL
    result = {}
    for condition, methods in rates.items():
        estimates = np.asarray([methods[method] for method in METHODS])
        planning = np.maximum(estimates, PLANNING_RATE_FLOOR)
        failures = binom.sf(allowed[:, None], sizes[:, None], planning[None, :]).sum(axis=1)
        feasible = np.flatnonzero(failures <= (1 - POWER))
        first = int(feasible[0]) if len(feasible) else None
        result[condition] = {"n": int(sizes[first]) if first is not None else None, "ceiling": ceiling,
                             "assumed_rates": dict(zip(METHODS, planning.tolist(), strict=True)),
                             "observed_pilot_rates": methods,
                             "joint_power_lower": float(1 - failures[first]) if first is not None else None,
                             "joint_power_lower_at_ceiling": float(max(0, 1 - failures[-1]))}
    return result


def negative_assurance(n, probabilities):
    allowed = int(binom.ppf(TAIL, n, LIMIT))
    if binom.cdf(allowed, n, LIMIT) > TAIL:
        allowed -= 1
    return max(0.0, 1 - sum(float(binom.sf(allowed, n, rate)) for rate in probabilities))
