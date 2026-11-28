import hashlib
import json
import math

import numpy as np
from scipy.stats import beta, binom, binomtest

from .design import NEGATIVE_TYPES
from .runtime import digest

METHODS = ("B0", "B1", "B2", "B3")
SCORE_FLOOR = -4.0


def read_scores(root, plan, k_values, progress):
    expected = {str(k) for k in k_values}
    packets = []
    hashes = []
    for case in plan["cases"]:
        progress.check()
        path = root / plan["split"] / "scores" / (case["id"] + ".json")
        data = path.read_bytes()
        hashes.append([case["id"], hashlib.sha256(data).hexdigest()])
        result = json.loads(data)
        if any(result[key] != case[key] for key in
               ("id", "kind", "negative_type", "pair_group", "primary_weight", "assets")):
            raise ValueError(f"배정과 점수 기록이 다릅니다 - {path}")
        if len(result["queries"]) != len(case["queries"]):
            raise ValueError(f"질의 수가 일치하지 않습니다 - {path}")
        for observed, declared in zip(result["queries"], case["queries"], strict=True):
            if (observed["id"] != declared["id"] or observed["true_ids"] != declared["source_ids"]
                    or observed["weight_a"] != declared["weight_a"] or set(observed["by_k"]) != expected):
                raise ValueError(f"질의 정답 또는 비교 설정이 다릅니다 - {path}")
            for k, by_method in observed["by_k"].items():
                diag = by_method["diagnostics"]
                truth = set(observed["true_ids"])
                for tag in ("sscd", "rgb"):
                    candidates = diag[tag + "_candidates"]
                    if (len(candidates) != int(k) or len(set(candidates)) != int(k)
                            or not set(candidates) <= set(case["gallery"])
                            or diag[tag + "_truth_covered"] != len(truth.intersection(candidates))):
                        raise ValueError(f"후보 목록 또는 정답 포함 수가 다릅니다 - {path}")
                for method in METHODS:
                    row = by_method[method]
                    ids = row["ids"]
                    if (len(ids) not in (0, 2) or len(ids) != len(set(ids)) or not set(ids) <= set(case["gallery"])
                            or (row["score"] is None) != (not ids)
                            or (row["score"] is not None and not math.isfinite(row["score"]))):
                        raise ValueError(f"비정상 쌍 또는 점수 - {path} {method}")
                    if method == "B0":
                        if ids != diag["sscd_candidates"][:2]:
                            raise ValueError(f"B0 상위 2개 후보가 다릅니다 - {path}")
                        continue
                    single, rmse, w = row["single_rmse"], row["pair_rmse"], row["estimated_weight_first"]
                    anchors = diag["rgb_candidates" if method == "B3" else "sscd_candidates"]
                    covered = len(set(ids).intersection(anchors))
                    if (not math.isfinite(single) or single < 0
                            or (not ids and (rmse is not None or w is not None))
                            or (ids and (w is None or not 0 < w < 1 or rmse is None or not math.isfinite(rmse)
                                         or rmse < 0 or not math.isclose(row["score"], single - 2 * rmse)
                                         or covered < (2 if method == "B1" else 1)))):
                        raise ValueError(f"후보 범위·혼합 가중치·재합성 점수가 다릅니다 - {path} {method}")
        packets.append(result)
        progress.update(len(packets), len(plan["cases"]), f"{plan['split']} 사례별 점수·가중치 검증")
    return packets, digest(hashes)


def raw(query, k, method):
    return query["by_k"][str(k)][method]


def accepted(query, k, method, thresholds):
    row = raw(query, k, method)
    return row["ids"] if row["score"] is not None and row["score"] > thresholds[method] else []


def success(query, k, method, thresholds):
    return set(accepted(query, k, method, thresholds)) == set(query["true_ids"])


def negatives(rows):
    return [case["queries"][0] for case in rows if case["kind"] == "negative"]


def cross_primary(rows):
    return [next(q for q in case["queries"] if q["weight_a"] == case["primary_weight"])
            for case in rows if case["kind"] == "positive"]


def choose_thresholds(rows, k, risk):
    queries = negatives(rows)
    if not queries:
        raise ValueError("판정 보정을 할 등록 출처 0·1개 대조 사례가 없습니다.")
    allowed = math.floor(len(queries) * risk)
    thresholds = {}
    for method in METHODS:
        scores = [raw(q, k, method)["score"] for q in queries]
        ordered = sorted(score if score is not None else SCORE_FLOOR for score in scores)
        thresholds[method] = ordered[-1 - allowed]
    return thresholds


def pilot_select(rows, k_values, risk):
    primary = cross_primary(rows)
    if not primary:
        raise ValueError("개발 자료에 주 비교의 양성 사례가 없습니다.")
    options = []
    for k in k_values:
        thresholds = choose_thresholds(rows, k, risk)
        recovered = sum(success(query, k, "B2", thresholds) for query in primary)
        options.append({"k": k, "B2_recovered": recovered})
    winner = max(options, key=lambda option: (option["B2_recovered"], -option["k"]))
    return {"k": winner["k"], "options": options, "development_positive_count": len(primary)}


def exact_upper(count, n, alpha):
    if not 0 <= count <= n or n < 1:
        raise ValueError("이항 상한에 유효한 표본이 필요합니다.")
    return 1.0 if count == n else float(beta.ppf(1 - alpha, count + 1, n - count))


def exact_lower(count, n, alpha):
    return 0.0 if count == 0 else float(beta.ppf(alpha, count, n - count + 1))


def paired_inputs(rows, k, thresholds):
    pairs = {label: [] for label in ("H1", "H2", "H3")}
    for case in rows:
        if case["kind"] != "positive":
            continue
        queries = {q["weight_a"]: q for q in case["queries"]}
        weak = queries[case["primary_weight"]]
        balanced = queries[50]
        target = success(weak, k, "B2", thresholds)
        pairs["H1"].append((target, success(weak, k, "B1", thresholds)))
        pairs["H2"].append((target, success(weak, k, "B3", thresholds)))
        pairs["H3"].append((success(balanced, k, "B2", thresholds), target))
    return pairs


def discordances(pairs):
    return sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)


def paired_test(pairs, alpha):
    n = len(pairs)
    plus, minus = discordances(pairs)
    p = float(binomtest(plus, plus + minus, p=0.5, alternative="greater").pvalue) if plus + minus else 1.0
    # We use Bonferroni marginal intervals for the two discordance probabilities.
    tail = alpha / 4
    low = exact_lower(plus, n, tail) - exact_upper(minus, n, tail)
    high = exact_upper(plus, n, tail) - exact_lower(minus, n, tail)
    return {"n": n, "wins": plus, "losses": minus, "difference": (plus - minus) / n,
            "ci95_conservative": [low, high], "p_one_sided": p}


def holm(results):
    ordered = sorted(results.items(), key=lambda pair: pair[1]["p_one_sided"])
    previous = 0.0
    for index, (_, row) in enumerate(ordered):
        previous = min(1.0, max(previous, (len(ordered) - index) * row["p_one_sided"]))
        row["p_holm"] = previous


def exact_paired_power(n, delta, d, alpha):
    counts = np.arange(n + 1)
    critical = binom.isf(alpha, counts, 0.5)
    favor = (d + delta) / (2 * d)
    return float(np.dot(binom.pmf(counts, n, d), binom.sf(critical, counts, favor)))


def create_sample_plan(rows, k, thresholds, cfg, progress=None):
    alpha = cfg["alpha"]
    risk = cfg["false_pair_limit"]
    target_power = cfg["power"]
    delta = cfg["practical_difference"]
    risk_alpha = alpha / len(METHODS)
    design_rate = cfg["negative_planning_rate"]
    comparisons = {}
    limit = cfg["sample_search_ceiling"]
    for name, samples in paired_inputs(rows, k, thresholds).items():
        plus, minus = discordances(samples)
        # We plan with pilot discordance uncertainty and a predefined effect.
        d = max(delta, exact_upper(plus + minus, len(samples), 0.1))
        for n in range(20, limit + 1, 5):
            if progress is not None:
                progress.check()
                progress.update(len(comparisons), 4, f"{name} 검정력 계산 중 · 검토 표본 {n}")
            power = exact_paired_power(n, delta, d, alpha / 3)
            if power >= target_power:
                break
        else:
            raise ValueError(f"{name} 목표 검정력의 표본이 탐색 범위를 초과합니다.")
        comparisons[name] = {"n": n, "pilot_discordances": plus + minus, "pilot_n": len(samples),
                             "planning_discordance": d, "power": power}
    minimum = math.ceil(math.log(risk_alpha) / math.log1p(-risk))
    # We certify a rule when its one-sided exact confidence upper bound meets the budget.
    for n in range(minimum, limit + 1):
        if progress is not None:
            progress.check()
            progress.update(3, 4, f"음성 오판 상한 산정 중 · 검토 표본 {n}")
        permissible_count = int(binom.ppf(risk_alpha, n, risk)) - 1
        while binom.cdf(permissible_count + 1, n, risk) <= risk_alpha:
            permissible_count += 1
        cert_power = float(binom.cdf(permissible_count, n, design_rate))
        if cert_power >= target_power:
            break
    else:
        raise ValueError("오판 인증의 목표 검정력에 필요한 표본이 탐색 범위를 초과합니다.")
    return {"n_positive": max(row["n"] for row in comparisons.values()),
            "n_negative": n, "hypotheses": comparisons, "minimum_negative_if_zero_errors": minimum,
            "negative_probability_of_certifying": cert_power, "negative_planning_rate": design_rate,
            "negative_alpha_per_method": risk_alpha, "practical_difference": delta}


def measure_outcomes(rows, k, thresholds, sample_plan, cfg):
    neg = negatives(rows)
    primary = cross_primary(rows)
    if len(primary) != sample_plan["n_positive"] or len(neg) != sample_plan["n_negative"]:
        raise ValueError("독립 평가 표본이 고정된 계획과 다릅니다.")
    alpha = cfg["alpha"]
    risk = cfg["false_pair_limit"]
    bound_alpha = alpha / len(METHODS)
    assay = {}
    for method in METHODS:
        false_pairs = sum(bool(accepted(q, k, method, thresholds)) for q in neg)
        high = exact_upper(false_pairs, len(neg), bound_alpha)
        classes = {kind: {"n": 0, "false_pairs": 0} for kind in NEGATIVE_TYPES}
        for case in rows:
            if case["kind"] == "negative":
                row = classes[case["negative_type"]]
                row["n"] += 1
                row["false_pairs"] += bool(accepted(case["queries"][0], k, method, thresholds))
        conditions = {}
        for case in rows:
            if case["kind"] == "negative":
                continue
            for q in case["queries"]:
                key = f"{case['kind']}_{q['weight_a']}_{case['pair_group']}"
                stats = conditions.setdefault(key, {"n": 0, "correct_pair": 0, "wrong_pair": 0, "deferred": 0,
                                                    "weak_id_recovered": 0, "weak_id_n": 0,
                                                    "truth_in_first_candidates": 0,
                                                    "correct_pair_with_source_outside_shortlist": 0})
                answer = accepted(q, k, method, thresholds)
                right = set(answer) == set(q["true_ids"])
                stats["n"] += 1
                stats["correct_pair"] += right
                stats["wrong_pair"] += bool(answer) and not right
                stats["deferred"] += not answer
                if q["weight_a"] != 50:
                    weak = case["assets"][0 if q["weight_a"] < 50 else 1]
                    stats["weak_id_n"] += 1
                    stats["weak_id_recovered"] += weak in answer
                field = "rgb_truth_covered" if method == "B3" else "sscd_truth_covered"
                covered = q["by_k"][str(k)]["diagnostics"][field]
                stats["truth_in_first_candidates"] += covered > 0
                stats["correct_pair_with_source_outside_shortlist"] += right and covered < 2
        assay[method] = {"false_pairs": false_pairs, "negative_count": len(neg),
                         "negative_by_type": classes, "false_pair_rate": false_pairs / len(neg),
                         "simultaneous_upper": high, "risk_supported": high <= risk,
                         "primary_both_rate": sum(success(q, k, method, thresholds) for q in primary) / len(primary),
                         "conditions": conditions}

    return assay


def test_hypotheses(rows, k, thresholds, assay, cfg):
    alpha = cfg["alpha"]
    effects = {name: paired_test(pairs, alpha) for name, pairs in paired_inputs(rows, k, thresholds).items()}
    holm(effects)
    tests = {"H1": ("B2", "B1"), "H2": ("B2", "B3"), "H3": ("B2",)}
    pilot = cfg["dataset"]["kind"] == "coco_pilot"
    for name, output in effects.items():
        output["diagnostic_only"] = pilot
        output["risk_supported"] = all(assay[model]["risk_supported"] for model in tests[name])
        output["direction_supported"] = (not pilot and output["risk_supported"] and output["difference"] > 0
                                         and output["p_holm"] <= alpha)
        output["practical_effect_excluded"] = (not pilot and output["risk_supported"]
                                               and output["ci95_conservative"][1] < cfg["practical_difference"])
    return effects
