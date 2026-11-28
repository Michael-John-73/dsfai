"""We batch clean, JPEG and center-cropped query scoring on the RTX 5080."""

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from fingerprint_blend.design import checked_file
from fingerprint_blend.gpu import CUDA, Scorer, check_cuda
import torch
import torch.nn.functional as F

from h1_revision_stats import CONDITIONS, METHODS, pair_score


CROP_PIXELS = 384
JPEG_QUALITY = 85
K = 5
INFERENCE_BATCH = 288
CASE_GROUP = 96
ALLOCATOR_LIMIT_GIB = 12


def check_scoring_cuda(memory_fraction):
    if not torch.cuda.is_available():
        raise RuntimeError("로컬 CUDA GPU를 사용할 수 없습니다.")
    total = torch.cuda.get_device_properties(CUDA).total_memory
    fraction = min(memory_fraction, ALLOCATOR_LIMIT_GIB * 1024**3 / total)
    return {**check_cuda(fraction), "allocator_limit_gib": fraction * total / 1024**3}


def load_rgb(row):
    with Image.open(checked_file(row)) as image:
        if image.size != (512, 512):
            raise ValueError(f"512×512 생성 원본이 아닙니다 - {row['image']}")
        return np.array(image.convert("RGB"))


def jpeg_rgb(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=JPEG_QUALITY, subsampling=2,
                                 optimize=False, progressive=False)
    stream.seek(0)
    with Image.open(stream) as image:
        return np.array(image.convert("RGB"))


def upload_rgb(images):
    return torch.from_numpy(np.stack(images)).pin_memory().to(CUDA, non_blocking=True).permute(0, 3, 1, 2)


def rgb_digest(pixels_hwc):
    if pixels_hwc.dtype != np.uint8 or pixels_hwc.ndim != 3 or pixels_hwc.shape[2] != 3:
        raise ValueError("질의 해시는 8비트 RGB 픽셀을 사용합니다.")
    return hashlib.sha256(np.ascontiguousarray(pixels_hwc)).hexdigest()


def rgb_digests(pixels):
    hashes = []
    for chunk in pixels.split(16):
        host = chunk.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        hashes.extend(rgb_digest(image) for image in host)
    return hashes


def crop_rgb(pixels):
    start = (512 - CROP_PIXELS) // 2
    cropped = pixels[:, :, start:start + CROP_PIXELS, start:start + CROP_PIXELS]
    scaled = F.interpolate(cropped.float(), size=(512, 512), mode="bilinear", align_corners=False,
                           antialias=True)
    return scaled.round_().clamp_(0, 255).to(torch.uint8)


def input_pixel_changes(rgb, variant):
    """We count changed spatial pixels and measure absolute RGB-channel error per query."""
    if rgb is variant:
        return [[0, 0]] * len(rgb)
    counts = []
    for clean, transformed in zip(rgb.split(16), variant.split(16), strict=True):
        diff = (transformed.to(torch.int16) - clean).abs_()
        counts.append(torch.stack((diff.sum((1, 2, 3)), diff.ne(0).any(dim=1).sum((1, 2))), dim=1))
    return torch.cat(counts).tolist()


def sparse_pair_fits(queries, reference, first):
    """We score pairs with at least one SSCD anchor in the original order."""
    count = reference.shape[1]
    rows = torch.arange(len(queries), device=queries.device)
    partners = torch.arange(count, device=queries.device).expand(len(queries), K, count)
    anchors = first[:, :, None].expand_as(partners)
    left = torch.minimum(anchors, partners).flatten(1)
    right = torch.maximum(anchors, partners).flatten(1)
    first_mask = torch.zeros((len(queries), count), dtype=torch.bool, device=queries.device)
    first_mask.scatter_(1, first, True)
    both = first_mask.gather(1, partners.flatten(1))
    # We keep the left-anchor row when both candidates are SSCD anchors.
    unique = ((anchors < partners) | ((anchors > partners) & ~both.reshape_as(anchors))).flatten(1)
    a, b = reference[rows[:, None], left], reference[rows[:, None], right]
    delta = a - b
    energy = delta.square().sum(-1)
    # Both gathers own their storage. We reuse the workspaces after the last read.
    floor = (4 * torch.finfo(a.dtype).eps * a.square_().add_(b.square()).sum(-1)).clamp_min(1e-12)
    target = torch.sub(queries[:, None, :], b, out=b)
    weight = torch.mul(target, delta, out=a).sum(-1) / torch.maximum(energy, floor)
    valid = unique & (energy > floor) & (weight > 0) & (weight < 1)
    prediction = torch.mul(weight[:, :, None], delta, out=a)
    error = target.sub_(prediction).square_().mean(-1)
    key = left * count + right
    results = []
    for allowed in (valid & both, valid):
        candidates = error.masked_fill(~allowed, torch.inf)
        value = candidates.min(dim=1, keepdim=True).values
        sorted_key = key.masked_fill(~allowed | (candidates != value), count * count)
        idx = sorted_key.argmin(1)
        results.append(torch.stack((left[rows, idx], right[rows, idx], weight[rows, idx], value[:, 0].sqrt()), dim=1))
    return torch.stack(results, dim=1)


class RevisionScorer:
    def __init__(self, checkpoint, bank_rows, bank_cache, progress, encoder_batch):
        self.scorer = Scorer(checkpoint, 512)
        self.encoder_batch = encoder_batch
        self.bank = self.scorer.index_bank(bank_rows, bank_cache, encoder_batch, progress, len(bank_rows))
        self.bank_ids = {row["id"]: index for index, row in enumerate(bank_rows)}

    def encode(self, pixels):
        parts = [self.scorer.features(part) for part in pixels.split(self.encoder_batch)]
        return tuple(torch.cat(pack) for pack in zip(*parts, strict=True))

    def query_inputs(self, cases, assets, pool):
        source_ids = list(dict.fromkeys(key for case in cases for key in case["assets"]))
        ids = {key: index for index, key in enumerate(source_ids)}
        src = upload_rgb(list(pool.map(load_rgb, (assets[key] for key in source_ids))))
        pairs, ratios = [], []
        for case in cases:
            first = ids[case["assets"][0]]
            second = ids[case["assets"][-1]]
            for w in case["ratios"]:
                pairs.append((first, second))
                ratios.append(w)
        a, b = torch.tensor(pairs, device=CUDA).T
        weight = torch.tensor(ratios, dtype=torch.int32, device=CUDA)[:, None, None, None]
        mixed = weight * src[a]
        mixed.add_((100 - weight) * src[b])
        rgb = mixed.float().div_(100).round_().to(torch.uint8)
        return src, rgb, ids

    def verify_queries(self, features, sketches, reference, queries, galleries, score_batch):
        output = []
        lookup = torch.tensor(queries, device=CUDA)
        for chunk in range(0, len(galleries), score_batch):
            end = chunk + score_batch
            ref_ids = reference[chunk:end]
            qe, qrgb = features[lookup[chunk:end]], sketches[lookup[chunk:end]]
            sim = torch.bmm(features[ref_ids], qe.unsqueeze(-1)).squeeze(-1)
            similarities, anchors = sim.topk(K)
            ref_rgb = sketches[ref_ids]
            near = torch.cdist(qrgb[:, None, :], ref_rgb, compute_mode="donot_use_mm_for_euclid_dist").squeeze(1).argmin(1)
            single = (qrgb - ref_rgb[torch.arange(len(near), device=CUDA), near]).square().mean(1).sqrt()
            fits = sparse_pair_fits(qrgb, ref_rgb, anchors)
            packed = torch.cat((anchors, similarities[:, 1:2], single[:, None], fits.flatten(1)), dim=1).tolist()
            for gallery, row in zip(galleries[chunk:end], packed, strict=True):
                indices, second_cosine, single_rmse, entries = row[:K], row[K], row[K + 1], row[K + 2:]
                record = {"anchors": [gallery[int(i)] for i in indices], "sscd_second_cosine": second_cosine}
                for m, method in enumerate(METHODS):
                    a, b, weight, rmse = entries[4*m:4*m+4]
                    if np.isfinite(rmse):
                        record[method] = {"pair": [gallery[int(a)], gallery[int(b)]], "weight_first": weight,
                                          "pair_rmse": rmse, "single_rmse": single_rmse,
                                          "score": pair_score(single_rmse, rmse)}
                    else:
                        record[method] = {"pair": [], "weight_first": None, "pair_rmse": None,
                                          "single_rmse": single_rmse, "score": None}
                output.append(record)
        return output

    @torch.inference_mode()
    def score(self, cases, assets, pool, score_batch, diagnostic=False):
        src, rgb, ids = self.query_inputs(cases, assets, pool)
        host = rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        jpeg_jobs = [pool.submit(jpeg_rgb, pixels) for pixels in host]
        source = self.encode(src)
        del src
        gallery_ids, galleries, queries, results = [], [], [], []
        bank_count = len(self.bank_ids)
        offset = 0
        for case in cases:
            records = []
            for ratio in case["ratios"]:
                galleries_here = case["alternates"] if diagnostic else {"base": case["gallery"]}
                for name, gallery in galleries_here.items():
                    galleries.append(gallery)
                    gallery_ids.append([bank_count + ids[key] if key in ids else self.bank_ids[key] for key in gallery])
                    queries.append(bank_count + len(ids) + offset)
                    records.append({"ratio": ratio, "gallery": name,
                                    "truth": sorted(set(case["assets"]).intersection(gallery))})
                offset += 1
            results.append({"id": case["id"], "kind": case["kind"], "negative_type": case["negative_type"],
                            "queries": records})
        flattened = [query for packet in results for query in packet["queries"]]
        reference = torch.tensor(gallery_ids, device=CUDA)
        for condition in CONDITIONS:
            if condition == "rgb":
                variant = rgb
                fingerprints = [rgb_digest(image) for image in host]
            elif condition == "jpeg":
                decoded = [job.result() for job in jpeg_jobs]
                variant = upload_rgb(decoded)
                fingerprints = [rgb_digest(image) for image in decoded]
            else:
                variant = crop_rgb(rgb)
                fingerprints = rgb_digests(variant)
            changes = input_pixel_changes(rgb, variant)
            query_features = self.encode(variant)
            del variant
            features, sketches = (torch.cat((bank, ref, encoded))
                                  for bank, ref, encoded in zip(self.bank, source, query_features, strict=True))
            for row, lookup, result in zip(flattened, queries, self.verify_queries(features, sketches, reference,
                                                                                    queries, galleries, score_batch),
                                           strict=True):
                offset = lookup - bank_count - len(ids)
                absolute, changed = changes[offset]
                result["query_sha256"] = fingerprints[offset]
                result["pixel_change"] = {"absolute_channel_sum": absolute, "changed_pixels": changed}
                row[condition] = result
        return results


def verify_condition_parity(engine, cases, assets, measured):
    maximum = 0.0
    cosine_difference = 0.0
    for case, packet in zip(cases, measured, strict=True):
        gallery = set(case["gallery"])
        truth = sorted(set(case["assets"]) & gallery)
        legacy = {**case, "pair_group": "technical", "primary_weight": 10,
                  "queries": [{"id": str(w), "source_ids": truth, "weight_a": w} for w in case["ratios"]]}
        pixels = engine.scorer.case_pixels(legacy, assets)
        sources, blends = pixels.split([len(case["assets"]), len(legacy["queries"])])
        encoded_jpeg = [jpeg_rgb(image) for image in blends.permute(0, 2, 3, 1).cpu().numpy()]
        variants = {"rgb": blends, "jpeg": upload_rgb(encoded_jpeg), "crop": crop_rgb(blends)}
        for condition, variant in variants.items():
            features, sketches = engine.scorer.features(torch.cat((sources, variant)))
            reference = engine.scorer.score_case(legacy, features, sketches, engine.bank, engine.bank_ids, [K])
            for expected, actual in zip(reference["queries"], packet["queries"], strict=True):
                old = expected["by_k"][str(K)]
                new = actual[condition]
                if old["diagnostics"]["sscd_candidates"] != new["anchors"]:
                    raise ValueError(f"SSCD 후보 순위 불일치 - {condition}")
                cosine_difference = max(cosine_difference, abs(old["B0"]["score"] - new["sscd_second_cosine"]))
                for method in METHODS:
                    if old[method]["ids"] != new[method]["pair"]:
                        raise ValueError(f"후보 쌍 불일치 - {condition} {method}")
                    if new[method]["score"] is not None:
                        maximum = max(maximum, abs(old[method]["score"] - new[method]["score"]))
    if max(maximum, cosine_difference) > 1e-6:
        raise ValueError(f"기존 계산식과 점수 허용 오차 초과 - {maximum}, SSCD {cosine_difference}")
    return {"rgb_parity_cases": len(cases), "parity_cases_per_condition": dict.fromkeys(CONDITIONS, len(cases)),
            "maximum_score_difference": maximum, "maximum_second_cosine_difference": cosine_difference}


def profile_fixed_batch(checkpoint, bank_rows, bank_cache, cases, assets, cfg, progress):
    if len(cases) != CASE_GROUP:
        raise ValueError(f"고정 GPU 묶음을 검증하려면 {CASE_GROUP}사례가 필요합니다.")
    environment = check_scoring_cuda(cfg["gpu_memory_fraction"])
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        scorer = RevisionScorer(checkpoint, bank_rows, bank_cache, progress, 32)
        scorer.encoder_batch = INFERENCE_BATCH
        torch.cuda.synchronize(CUDA)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(CUDA)
        progress.check()
        progress.update(0, len(cases), f"고정 배치 {INFERENCE_BATCH}·{CASE_GROUP}사례 GPU 검증", force=True)
        start = time.perf_counter()
        measured = scorer.score(cases, assets, pool, INFERENCE_BATCH)
        torch.cuda.synchronize(CUDA)
        duration = time.perf_counter() - start
        peak = torch.cuda.max_memory_reserved(CUDA) / 1024**3
        parity = verify_condition_parity(scorer, cases[:4], assets, measured[:4])
    progress.update(len(cases), len(cases), "세 변형의 SSCD 순위와 두 검색 방법의 점수 대조 완료", force=True)
    return {**environment, **parity, "batch": INFERENCE_BATCH, "case_group": CASE_GROUP,
            "cases_per_second": len(cases) / duration, "peak_reserved_gib": peak, "benchmark_cases": len(cases)}
