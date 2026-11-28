from fingerprint_blend.statistics import exact_lower, exact_upper
from h1_revision_stats import LIMIT, METHODS, RATIOS, accepted


def assess_control(original_rows, control_rows, crop_thresholds, control_thresholds):
    """We measure paired changes by ratio and negative risk by case."""
    paired = {str(w): {m: dict.fromkeys(('n', 'raw_gained', 'raw_lost', 'base_raw_correct', 'aligned_raw_correct',
                                        'accepted_gained', 'accepted_lost', 'base_correct', 'aligned_correct'), 0)
                      for m in METHODS} for w in RATIOS}
    risk = {m: {'n': 0, 'aligned_false': 0, 'base_false': 0} for m in METHODS}
    for row, control in zip(original_rows, control_rows, strict=True):
        for q, c in zip(row['queries'], control['queries'], strict=True):
            for method in METHODS:
                base, aligned = q['crop'][method], c['aligned'][method]
                before = accepted(base, crop_thresholds[method])
                after = accepted(aligned, control_thresholds[method])
                if row['kind'] == 'negative':
                    counts = risk[method]
                    counts['n'] += 1
                    counts['aligned_false'] += int(bool(after))
                    counts['base_false'] += int(bool(before))
                    continue
                truth = set(q['truth'])
                raw_old, raw_new = set(base['pair']) == truth, set(aligned['pair']) == truth
                old, new = set(before) == truth, set(after) == truth
                counts = paired[str(q['ratio'])][method]
                counts['n'] += 1
                counts['base_raw_correct'] += raw_old
                counts['aligned_raw_correct'] += raw_new
                counts['raw_gained'] += raw_new and not raw_old
                counts['raw_lost'] += raw_old and not raw_new
                counts['base_correct'] += old
                counts['aligned_correct'] += new
                counts['accepted_gained'] += new and not old
                counts['accepted_lost'] += old and not new
    # We use one observation per independent source pair at each ratio. Bonferroni covers both
    # outcomes, methods and ratios without treating the four replays as independent.
    family = len(RATIOS) * len(METHODS) * 2
    tail = .05 / (4 * family)
    for methods in paired.values():
        for counts in methods.values():
            n = counts['n']
            if n == 0:
                raise ValueError('각 혼합 비율에 독립 양성 원본 쌍이 필요합니다.')
            for name in ('raw', 'accepted'):
                wins, losses = counts[f'{name}_gained'], counts[f'{name}_lost']
                counts[f'{name}_change'] = (wins - losses) / n
                counts[f'{name}_change_ci'] = [exact_lower(wins, n, tail) - exact_upper(losses, n, tail),
                                                exact_upper(wins, n, tail) - exact_lower(losses, n, tail)]
    for counts in risk.values():
        if not counts['n']:
            raise ValueError('크롭 대조의 독립 음성이 필요합니다.')
        counts['aligned_upper_95_simultaneous_two_methods'] = exact_upper(counts['aligned_false'], counts['n'], .05/2)
        counts['aligned_meets_limit'] = counts['aligned_upper_95_simultaneous_two_methods'] <= LIMIT
    return {'by_ratio': paired, 'negative': risk, 'paired_ci_family_size': family}
