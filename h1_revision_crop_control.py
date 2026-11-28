"""We keep the main run's recorded SSCD anchors in the known-center-crop control."""

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from fingerprint_blend.runtime import digest, read_json, write_json
from crop_alignment_stats import assess_control
from h1_revision_gpu import (CUDA, K, check_scoring_cuda, crop_rgb, input_pixel_changes, load_rgb,
                             rgb_digests, sparse_pair_fits, upload_rgb)
from h1_revision_stats import LIMIT, METHODS, RATIOS, accepted, closest_threshold, cutoff_counts, pair_score
from h1_revision_weights import format_weight_errors, mixture_weight_errors


BLOCK = 16


def rgb_sketch(images):
    return F.adaptive_avg_pool2d(images.float().div_(255), (16, 16)).flatten(1)


def crop_sketch(images):
    return rgb_sketch(crop_rgb(images))


def fixed_anchor_fits(query, gallery, anchors, gallery_ids):
    """We fit the nearest single and both candidate-pair rules in identical coordinates."""
    distances = (gallery - query[:, None]).square().mean(-1).amin(1).sqrt()
    fits = sparse_pair_fits(query, gallery, anchors)
    packed = torch.cat((distances[:, None], fits.flatten(1)), dim=1).tolist()
    output = []
    for ids, values in zip(gallery_ids, packed, strict=True):
        single = values[0]
        methods = {}
        for index, method in enumerate(METHODS):
            i, j, weight, rmse = values[1+4*index:5+4*index]
            valid = math.isfinite(rmse)
            methods[method] = {"pair": [ids[int(i)], ids[int(j)]] if valid else [],
                               "single_rmse": single, "pair_rmse": rmse if valid else None,
                               "weight_first": weight if valid else None,
                               "score": pair_score(single, rmse) if valid else None}
        output.append(methods)
    return output


@torch.inference_mode()
def score_block(cases, packets, assets, decoys, bank, pool):
    keys = list(dict.fromkeys(key for case in cases for key in case['assets']))
    source = upload_rgb(list(pool.map(load_rgb, (assets[key] for key in keys))))
    source_index = {key: index for index, key in enumerate(keys)}
    sketches = torch.cat((crop_sketch(source), bank))
    index = {**source_index, **{row['id']: len(keys) + j for j, row in enumerate(decoys)}}
    pairs, weights, galleries, anchors = [], [], [], []
    records = []
    for case, packet in zip(cases, packets, strict=True):
        gallery = case['gallery']
        positions = {key: j for j, key in enumerate(gallery)}
        items = []
        for original in packet['queries']:
            saved = original['crop']['anchors']
            anchors.append([positions[key] for key in saved])
            pairs.append([source_index[case['assets'][0]], source_index[case['assets'][-1]]])
            weights.append(original['ratio'])
            galleries.append(gallery)
            items.append({'ratio': original['ratio'], 'truth': original['truth'], 'anchors': saved})
        records.append({'id': case['id'], 'kind': case['kind'], 'queries': items})
    left, right = torch.tensor(pairs, device=CUDA).T
    fraction = torch.tensor(weights, dtype=torch.int32, device=CUDA)[:, None, None, None]
    mixed = (fraction * source[left]).add_((100 - fraction) * source[right])
    mixed = mixed.float().div_(100).round_().to(torch.uint8)
    cropped = crop_rgb(mixed)
    replay = input_pixel_changes(mixed, cropped)
    original_queries = (q for row in packets for q in row['queries'])
    items = [q for row in records for q in row['queries']]
    for original, item, sha, (absolute, changed) in zip(original_queries, items, rgb_digests(cropped), replay, strict=True):
        if sha != original['crop']['query_sha256']:
            raise ValueError('재생성한 크롭 질의의 RGB 바이트가 원점수와 다릅니다.')
        if original['crop']['pixel_change'] != {'absolute_channel_sum': absolute, 'changed_pixels': changed}:
            raise ValueError('재생성한 크롭 질의의 픽셀 차분이 원점수와 다릅니다.')
        item['query_sha256'] = sha
    query = rgb_sketch(cropped)
    positions = torch.tensor([[index[key] for key in gallery] for gallery in galleries], device=CUDA)
    results = fixed_anchor_fits(query, sketches[positions], torch.tensor(anchors, device=CUDA), galleries)
    for item, fit in zip(items, results, strict=True):
        item['aligned'] = fit
    return records


def check_split(case, packet):
    queries = packet['queries']
    gallery = set(case['gallery'])
    truth = sorted(gallery.intersection(case['assets']))
    if (case['id'] != packet['id'] or case['kind'] != packet['kind'] or len(gallery) != 64 or
            [q['ratio'] for q in queries] != case['ratios'] or
            (case['kind'] == 'positive' and tuple(case['ratios']) != RATIOS) or
            (case['kind'] == 'negative' and len(queries) != 1)):
        raise ValueError('크롭 대조 원점수와 고정 사례 배정이 다릅니다.')
    for q in queries:
        anchors = q['crop']['anchors']
        if (q['gallery'] != 'base' or sorted(q['truth']) != truth or len(anchors) != K or
                len(set(anchors)) != K or not set(anchors) <= gallery):
            raise ValueError('크롭 대조의 후보 또는 정답이 원래 등록 목록과 다릅니다.')


def check_replay(original_rows, control_rows):
    for row, control in zip(original_rows, control_rows, strict=True):
        if (control['id'], control['kind']) != (row['id'], row['kind']):
            raise ValueError('크롭 대조의 재생 사례가 원점수와 다릅니다.')
        for q, c in zip(row['queries'], control['queries'], strict=True):
            if (q['ratio'] != c['ratio'] or q['truth'] != c['truth'] or q['crop']['anchors'] != c['anchors']
                    or q['crop']['query_sha256'] != c['query_sha256']):
                raise ValueError('크롭 대조의 재생 질의 또는 후보 순위가 원점수와 다릅니다.')


def run_crop_control(root, calibration, assessment, calibration_rows, final_rows, decoys, crop_thresholds,
                     positive_ids, progress, *, read_only=False, memory_fraction=0.75):
    """We reuse the calibration and evaluation scores and save the aligned GPU results separately."""
    if any(row['kind'] != 'negative' for row in calibration['cases']):
        raise ValueError('크롭 대조 임계값 고정에는 보정 음성만 사용할 수 있습니다.')
    cal_ids = {row['id'] for row in calibration['assets']}
    final_ids = {row['id'] for row in assessment['assets']}
    cal_hashes = {row['sha256'] for row in calibration['assets']}
    final_hashes = {row['sha256'] for row in assessment['assets']}
    decoy_ids = {row['id'] for row in decoys}
    if (cal_ids & final_ids or cal_hashes & final_hashes or decoy_ids & (cal_ids | final_ids) or
            len(decoy_ids) != len(decoys) or {row['sha256'] for row in decoys} & (cal_hashes | final_hashes)):
        raise ValueError('크롭 대조의 보정·독립 원본과 방해 풀이 겹칩니다.')
    selected = set(positive_ids)
    if (not selected or len(selected) != len(positive_ids) or
            not selected <= {c['id'] for c in assessment['cases'] if c['kind'] == 'positive'}):
        raise ValueError('잠금한 크롭 대조의 양성 표본 ID가 잘못됐습니다.')
    directory = Path(root) / 'known_crop_control'
    sources = (Path(__file__), Path(__file__).with_name('h1_revision_gpu.py'))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    contract = digest({'source': code, 'decoys': decoys, 'positive_ids': sorted(selected),
                       'base_thresholds': crop_thresholds, 'risk_tail': .05/2})
    bank = None
    output, chunks = {}, {}
    thresholds = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, pack, original in [('calibration', calibration, calibration_rows), ('final', assessment, final_rows)]:
            pairs = [(case, row) for case, row in zip(pack['cases'], original, strict=True)
                     if case['kind'] == 'negative' or case['id'] in selected]
            if not pairs or len({c['id'] for c, _ in pairs}) != len(pairs):
                raise ValueError('크롭 대조의 표본이 없거나 중복됐습니다.')
            assets = {row['id']: row for row in pack['assets']}
            out = []
            chunks[name] = {}
            progress.update(0, len(pairs), f'{name} 고정 크롭 좌표 대조', force=True)
            for start in range(0, len(pairs), BLOCK):
                progress.check()
                block = pairs[start:start+BLOCK]
                cases, rows = zip(*block, strict=True)
                for case, row in block:
                    check_split(case, row)
                source_rows = [assets[key] for c in cases for key in c['assets']]
                signature = digest([contract, thresholds, cases, rows, source_rows])
                path = directory / name / f'{start//BLOCK:05d}.json'
                if path.exists():
                    cache = read_json(path)
                    if cache['input_sha256'] != signature or digest(cache['rows']) != cache['rows_sha256']:
                        raise ValueError(f'크롭 대조 체크포인트가 변경됐습니다 - {path}')
                    check_replay(rows, cache['rows'])
                else:
                    if read_only:
                        raise FileNotFoundError(path)
                    if bank is None:
                        check_scoring_cuda(memory_fraction)
                        with torch.inference_mode():
                            bank = torch.cat([crop_sketch(upload_rgb(list(pool.map(load_rgb, decoys[k:k+BLOCK]))))
                                              for k in range(0, len(decoys), BLOCK)])
                    scores = score_block(cases, rows, assets, decoys, bank, pool)
                    check_replay(rows, scores)
                    cache = {'input_sha256': signature, 'rows_sha256': digest(scores), 'rows': scores}
                    write_json(path, cache)
                out.extend(cache['rows'])
                chunks[name][path.name] = cache['rows_sha256']
                progress.update(len(out), len(pairs), f'{name} 크롭 대조 {len(out)}/{len(pairs)}사례 저장', force=True)
            if name == 'calibration':
                scores = {m: [r['queries'][0]['aligned'][m]['score'] for r in out] for m in METHODS}
                thresholds = {m: closest_threshold(values) for m, values in scores.items()}
                calibration_counts = {m: cutoff_counts(values, thresholds[m]) for m, values in scores.items()}
                snapshot = {'thresholds': thresholds, 'calibration_counts': calibration_counts,
                            'calibration_chunks': chunks[name], 'contract_sha256': contract}
                path = directory / 'calibrated.json'
                if path.exists():
                    if read_json(path) != snapshot:
                        raise ValueError('크롭 대조 잠금 임계값이 변경됐습니다.')
                elif read_only:
                    raise FileNotFoundError(path)
                else:
                    write_json(path, snapshot)
            else:
                final_original = [r for _, r in pairs]
                output = assess_control(final_original, out, crop_thresholds, thresholds)
                output['mixture_weight_errors'] = mixture_weight_errors([case for case, _ in pairs], out,
                                                                        {'aligned': thresholds}, conditions=('aligned',))
    replay_counts = {'calibration': len(calibration_rows), 'final': sum(len(r['queries']) for r in final_original)}
    return {**output, 'positive_pairs': len(selected), 'calibration_negatives': len(calibration_rows), 'chunks': chunks,
            'crop_pixel_replay_queries': replay_counts,
            'aligned_thresholds': thresholds, 'original_crop_thresholds': crop_thresholds, 'calibration_counts': calibration_counts,
            'scope': 'known centered crop; saved unaligned SSCD anchors; fixed gallery; secondary diagnostic'}


def format_crop_control(result):
    lines = ['# 중앙 크롭 좌표 정렬 대조', '',
             f"사전 선정한 독립 양성 {result['positive_pairs']:,}쌍에서 동일한 배정과 저장된 SSCD 후보를 유지했다. 등록 원본에 알려진 크롭을 적용한 뒤 재합성했다. 보정 음성 {result['calibration_negatives']:,}사례로 정렬 방법의 임계값을 별도로 고정했다.",
             f"보정 {result['crop_pixel_replay_queries']['calibration']:,}개와 독립 {result['crop_pixel_replay_queries']['final']:,}개 질의에서 재생한 크롭 RGB 바이트의 SHA-256이 원점수와 일치했다. 원래 혼합본 대비 채널 절대차 합과 변화 픽셀 수도 일치했다.", '',
             '| 첫 원본 비율 | 방법 | 원본 쌍 | 임계값 전 정답 (기존→정렬) | 정렬로 얻음 / 잃음 | 최종 정답 (기존→정렬) | 최종 얻음 / 잃음 |',
             '|---:|---|---:|---:|---:|---:|---:|']
    for ratio in RATIOS:
        for method in METHODS:
            r = result['by_ratio'][str(ratio)][method]
            lines.append(f"| {ratio}% | {method} | {r['n']} | {r['base_raw_correct']} → {r['aligned_raw_correct']} | {r['raw_gained']} / {r['raw_lost']} | {r['base_correct']} → {r['aligned_correct']} | {r['accepted_gained']} / {r['accepted_lost']} |")
    lines += ['', '| 첫 원본 비율 | 방법 | 임계값 전 정답 변화, %p [동시 95% 구간] | 최종 정답 변화, %p [동시 95% 구간] |',
              '|---:|---|---:|---:|']
    for ratio in RATIOS:
        for method in METHODS:
            r = result['by_ratio'][str(ratio)][method]
            cells = []
            for name in ('raw', 'accepted'):
                lower, upper = r[f'{name}_change_ci']
                cells.append(f"{100*r[f'{name}_change']:+.1f} [{100*lower:+.1f}, {100*upper:+.1f}]")
            lines.append(f"| {ratio}% | {method} | {cells[0]} | {cells[1]} |")
    lines += ['', '| 방법 | 독립 음성 | 기존 오귀속 | 정렬 후 오귀속 | 정렬 후 동시 95% 상한 | 1% 목표 |',
              '|---|---:|---:|---:|---:|---|']
    for method in METHODS:
        r = result['negative'][method]
        verdict = '충족' if r['aligned_meets_limit'] else '미충족'
        lines.append(f"| {method} | {r['n']} | {r['base_false']} | {r['aligned_false']} | {r['aligned_upper_95_simultaneous_two_methods']:.2%} | {verdict} |")
    lines += ['', '각 비율에서 같은 쌍의 판정을 대응시켰다. 임계값 전 정답 변화는 후보를 고정한 재합성 점수의 효과를 보여준다. 최종 정답에는 각 방법의 보정 임계값도 작용한다. 16개 대응 차이의 동시 구간은 개선·악화 확률의 정확 이항 구간에 Bonferroni 보정을 적용했다. 음성 상한은 별도 보완 분석의 두 정렬 방법에 대해 동시에 계산했다. 이 결과는 절단 위치와 크기를 아는 조건에 적용된다.', '']
    for m, counts in result['calibration_counts'].items():
        lines.append(f"- {m} 정렬 보정 임계값 {counts['threshold']:.9g}, 음성 {counts['n']}개 중 "
                     f"초과 {counts['above']}개, 동점 {counts['equal']}개, 미만 {counts['below']}개, 점수 없음 {counts['no_score']}개.")
    return '\n'.join([*lines, '', format_weight_errors(result['mixture_weight_errors']), ''])
