"""We compare blind blend-weight estimates with the locked source assignments."""

import math

from h1_revision_stats import CONDITIONS, METHODS, RATIOS, accepted


def _error_summary(errors, target_percent):
    if not errors:
        return {"n": 0, "mean_estimated_percent": None, "bias_pp": None, "mae_pp": None}
    bias = math.fsum(errors) / len(errors)
    return {"n": len(errors), "mean_estimated_percent": target_percent + bias, "bias_pp": bias,
            "mae_pp": math.fsum(map(abs, errors)) / len(errors)}


def mixture_weight_errors(cases, rows, thresholds, *, conditions=CONDITIONS):
    """We recover the source orientation from the generating assignment."""
    by_input = {
        name: {str(r): {m: {"n_positive": 0, "no_candidate": 0, "wrong_pair": 0, "correct_deferred": 0,
                            "before_threshold": [], "after_threshold": []} for m in METHODS} for r in RATIOS}
        for name in conditions
    }
    ids = set()
    for case, row in zip(cases, rows, strict=True):
        if case["id"] != row["id"] or case["kind"] != row["kind"] or case["id"] in ids:
            raise ValueError("가중치 평가에서 배정과 점수 사례가 일치해야 하며 중복될 수 없습니다.")
        ids.add(case["id"])
        if case["kind"] != "positive":
            continue
        source_ids = case["assets"]
        if (len(source_ids) != 2 or source_ids[0] == source_ids[1] or tuple(case["ratios"]) != RATIOS or
                tuple(q["ratio"] for q in row["queries"]) != RATIOS):
            raise ValueError("가중치 평가에는 두 원본과 네 대응 혼합 비율이 필요합니다.")
        for q in row["queries"]:
            ratio = q["ratio"]
            if len(q["truth"]) != 2 or set(q["truth"]) != set(source_ids):
                raise ValueError("가중치 평가의 정답 ID가 고정된 제작 원본과 다릅니다.")
            for name in conditions:
                for method in METHODS:
                    cell = by_input[name][str(ratio)][method]
                    cell["n_positive"] += 1
                    fit = q[name][method]
                    pair = fit["pair"]
                    if not pair:
                        cell["no_candidate"] += 1
                        continue
                    if len(pair) != 2 or set(pair) != set(source_ids):
                        cell["wrong_pair"] += 1
                        continue
                    weight = fit["weight_first"]
                    if weight is None or not 0 < weight < 1 or fit["score"] is None or not math.isfinite(fit["score"]):
                        raise ValueError("정답 후보의 추정 가중치 또는 점수가 유효하지 않습니다.")
                    weight_a = weight if pair[0] == source_ids[0] else 1 - weight
                    error = 100 * weight_a - ratio
                    cell["before_threshold"].append(error)
                    if accepted(fit, thresholds[name][method]):
                        cell["after_threshold"].append(error)
                    else:
                        cell["correct_deferred"] += 1
    for groups in by_input.values():
        for ratio, methods in groups.items():
            for cell in methods.values():
                for key in ("before_threshold", "after_threshold"):
                    cell[key] = _error_summary(cell[key], int(ratio))
    return by_input


def format_weight_errors(by_input):
    """We report both conditional denominators in the weight-error table."""
    lines = ["## 두 원본을 맞힌 사례의 혼합 가중치 오차", "",
             "제작 시 첫 원본 A에 준 비율로 방향을 맞췄다. 편향은 추정 비율에서 제작 비율을 뺀 평균이며 MAE는 절대오차의 평균이다. "
             "두 값의 단위는 퍼센트포인트다. 각 조건에서 두 원본을 맞힌 사례에 한해 요약했다.", "",
             "| 입력 | A 비율 | 방법 | 전체 쌍 | 무후보 | 틀린 쌍 | 정답 보류 | 기준 전 n / 평균 추정% / 편향 / MAE | 기준 후 n / 평균 추정% / 편향 / MAE |",
             "|---|---:|---|---:|---:|---:|---:|---|---|"]
    for name, groups in by_input.items():
        for ratio, methods in groups.items():
            for method, cell in methods.items():
                summaries = []
                for key in ("before_threshold", "after_threshold"):
                    values = cell[key]
                    if values["n"]:
                        summaries.append(f"{values['n']:,} / {values['mean_estimated_percent']:.4f} / "
                                         f"{values['bias_pp']:+.4f} / {values['mae_pp']:.4f}")
                    else:
                        summaries.append("0 / 산출 불가")
                lines.append(f"| {name} | {ratio}% | {method} | {cell['n_positive']:,} | {cell['no_candidate']:,} "
                             f"| {cell['wrong_pair']:,} | {cell['correct_deferred']:,} | " + " | ".join(summaries) + " |")
    return "\n".join(lines)
