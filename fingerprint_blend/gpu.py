import os
import statistics
import time

# Our frozen TorchScript graph embeds its own convolution TF32 flag. We set the driver
# override before CUDA initializes so switching SSCD batch sizes keeps FP32 precision.
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .design import RATIOS, checked_file
from .evaluate import require_large_embedding, search_partner, verify_pair
from .runtime import write_atomic, write_json

CUDA = torch.device("cuda:0")


def check_cuda(memory_fraction):
    if not torch.cuda.is_available():
        raise RuntimeError("로컬 CUDA GPU를 사용할 수 없습니다.")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, CUDA)
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(CUDA)
    return {"gpu": props.name, "vram_gib": round(props.total_memory / 1024**3, 2),
            "cuda": torch.version.cuda, "torch": str(torch.__version__), "sscd_precision": "FP32 (TF32 disabled)",
            "bf16": torch.cuda.is_bf16_supported(),
            "compute_capability": list(torch.cuda.get_device_capability(CUDA))}


def load_pixels(row, resolution):
    with Image.open(checked_file(row)) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous().to(CUDA)
    if pixels.shape[-2:] == (resolution, resolution):
        return pixels
    resized = F.interpolate(pixels[None].float(), size=(resolution, resolution),
                            mode="bilinear", align_corners=False, antialias=True)
    return resized[0].round_().clamp_(0, 255).to(torch.uint8)


def mix_pixels(pixels, ratios):
    if len(pixels) == 1:
        return pixels
    weights = torch.tensor(ratios, dtype=torch.int32, device=pixels.device)[:, None, None, None]
    return ((weights * pixels[0] + (100 - weights) * pixels[1]).float() / 100).round_().to(torch.uint8)


@torch.inference_mode()
def check_source_mix(rows, cfg):
    check_cuda(cfg["gpu_memory_fraction"])
    sources = rows[:2]
    if cfg["dataset"]["kind"] == "generated_confirmatory":
        sources = [next(row for row in rows if row["generator"] == name) for name in cfg["dataset"]["generators"]]
    pixels = torch.stack([load_pixels(row, cfg["resolution"]) for row in sources])
    ratios = [0, *RATIOS, 100]
    mixes = mix_pixels(pixels, ratios)
    weights = torch.tensor(ratios, device=CUDA, dtype=torch.float64)[:, None, None, None]
    reference = ((weights * pixels[0] + (100 - weights) * pixels[1]) / 100).round().to(torch.uint8)
    valid = torch.equal(mixes, reference) and torch.equal(mixes, mix_pixels(pixels.flip(0), ratios[::-1]))
    if not valid or tuple(mixes.shape[-2:]) != (cfg["resolution"], cfg["resolution"]):
        raise ValueError("혼합 비율 또는 공통 픽셀 좌표 계산이 일치하지 않습니다.")
    return {"source_ids": [row["id"] for row in sources], "resolution": cfg["resolution"],
            "ratios_checked": ratios, "shape": list(mixes.shape)}


@torch.inference_mode()
def profile_sscd(checkpoint, rows, cfg, progress):
    report = check_cuda(cfg["gpu_memory_fraction"])
    scorer = Scorer(checkpoint, cfg["resolution"])
    sizes = sorted({min(len(rows), size) for size in
                    [cfg["fingerprint_batch"], *cfg.get("fingerprint_batch_candidates", [])]})
    trials = []
    for index, size in enumerate(sizes):
        progress.check()
        progress.update(index, len(sizes), f"SSCD 배치 {size} 처리량 측정", force=True)
        try:
            pixels = scorer.load(rows[:size])
            torch.cuda.reset_peak_memory_stats(CUDA)
            features, rgb = scorer.features(pixels)
            if not torch.isfinite(features).all().item() or not torch.isfinite(rgb).all().item():
                raise ValueError("측정한 특징에 유효하지 않은 값이 있습니다.")
            del features, rgb
            timings = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.perf_counter()
                scorer.features(pixels)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
            peak = torch.cuda.max_memory_reserved(CUDA)
            trials.append({"batch": size, "images_per_second": size / statistics.median(timings),
                           "peak_reserved_gib": round(peak / 1024**3, 3)})
            del pixels
        except torch.OutOfMemoryError:
            trials.append({"batch": size, "out_of_memory": True})
            break
        finally:
            torch.cuda.empty_cache()
    usable = [row for row in trials if "images_per_second" in row]
    if not usable:
        raise RuntimeError("설정한 후보 중 SSCD 추론이 가능한 배치가 없습니다.")
    best = max(usable, key=lambda row: row["images_per_second"])
    return {**report, **best, "detector": "SSCD-Large", "embedding_size": 1024, "trials": trials}


@torch.inference_mode()
def profile_scoring(checkpoint, rows, cfg, profile, progress):
    """We time feature extraction and pair search using only distractors."""
    scorer = Scorer(checkpoint, cfg["resolution"])
    assets = {row["id"]: row for row in rows}
    keys = list(assets)
    lookup = {key: i for i, key in enumerate(keys)}
    cases = []
    for i in range(40):
        first, second = keys[i % len(keys)], keys[(i + 1) % len(keys)]
        ratios = RATIOS if i % 4 == 0 else (100,) if i % 4 == 1 else (10,)
        ids = [first] if ratios == (100,) else [first, second]
        gallery = [keys[(i + j) % len(keys)] for j in range(cfg["gallery_size"])]
        cases.append({"id": str(i), "kind": "timing", "negative_type": None, "pair_group": "timing",
                      "primary_weight": 10, "assets": ids, "gallery": gallery,
                      "queries": [{"id": str(w), "weight_a": w, "source_ids": ids} for w in ratios]})
    sizes = [trial["batch"] for trial in profile["trials"] if "images_per_second" in trial]
    times = {size: [] for size in sizes}
    chunks = []
    for i in range(0, len(rows), profile["batch"]):
        progress.check()
        chunks.append(scorer.features(scorer.load(rows[i:i + profile["batch"]])))
    bank = tuple(torch.cat(part) for part in zip(*chunks, strict=True))
    sequence = [*sizes, *reversed(sizes)]
    for index, size in enumerate(sequence):
        progress.check()
        progress.update(index, len(sequence), f"방해 원본으로 검색 배치 {size} 처리량 측정", force=True)
        if times[size] is None:
            continue
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in scorer.packets(cases, assets, bank, lookup, cfg["top_k_values"], size, progress):
                pass
            torch.cuda.synchronize()
            times[size].append(time.perf_counter() - start)
        except torch.OutOfMemoryError:
            times[size] = None
            torch.cuda.empty_cache()
    rates = {size: len(cases) / statistics.median(samples) for size, samples in times.items() if samples}
    if not rates:
        raise RuntimeError("검색 배치 후보가 모두 메모리 한도를 초과했습니다.")
    return {"scoring_batch": max(rates, key=rates.get),
            "scoring_cases_per_second_by_batch": {str(k): v for k, v in rates.items()},
            "scoring_oom_batches": [size for size in sizes if times[size] is None],
            "scoring_timing_cases": len(cases)}


@torch.inference_mode()
def index_gallery(root, bank, cfg, checkpoint, batch_size, progress):
    check_cuda(cfg["gpu_memory_fraction"])
    scorer = Scorer(checkpoint, cfg["resolution"])
    n = len(bank)
    result = scorer.index_bank(bank, root / "decoy_features.npz", batch_size, progress, n)
    progress.update(n, n, "공통 등록 특징 저장", force=True)
    return {"count": n, "embedding_size": result[0].shape[1]}

def gallery_pair_fits(reference, queries, sscd, rgb, k_values):
    """We score each unordered pair once per query and use K and the first-candidate rule to mask pairs."""
    count = len(reference)
    left, right = torch.triu_indices(count, count, 1, device=reference.device)
    weights, errors = [], []
    for a_ids, b_ids in zip(left.split(512), right.split(512), strict=True):
        a, b = reference[a_ids], reference[b_ids]
        delta = a - b
        energy = delta.square().sum(-1)
        floor = (4 * torch.finfo(a.dtype).eps * (a.square() + b.square()).sum(-1)).clamp_min(1e-12)
        target = queries[:, None, :] - b
        w = (target * delta).sum(-1) / torch.maximum(energy, floor)
        valid = (energy > floor) & (w > 0) & (w < 1)
        error = (target - w[:, :, None] * delta).square().mean(-1)
        weights.append(w)
        errors.append(error.masked_fill(~valid, torch.inf))
    weights, errors = torch.cat(weights, dim=1), torch.cat(errors, dim=1)
    ranks = []
    for order in (sscd, rgb):
        rank = order.new_full((len(queries), count), count)
        rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
        ranks.append((rank[:, left], rank[:, right]))
    (sa, sb), (ra, rb) = ranks
    fits = {}
    for k in k_values:
        methods = []
        for mask in ((sa < k) & (sb < k), (sa < k) | (sb < k), (ra < k) | (rb < k)):
            error, index = errors.masked_fill(~mask, torch.inf).min(1)
            w = weights.gather(1, index[:, None]).flatten()
            methods.append(torch.stack((left[index], right[index], w, error.sqrt()), dim=-1))
        fits[k] = [[{"pair": [int(a), int(b)], "weight_first": w, "pair_rmse": rmse}
                    if np.isfinite(rmse) else {"pair": [], "weight_first": None, "pair_rmse": None}
                    for a, b, w, rmse in row] for row in torch.stack(methods, dim=1).tolist()]
    return fits


class Scorer:
    def __init__(self, checkpoint, resolution):
        self.network = torch.jit.load(str(checkpoint), map_location=CUDA).eval().to(memory_format=torch.channels_last)
        self.resolution = resolution
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=CUDA)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=CUDA)[None, :, None, None]

    def load(self, records):
        return torch.stack([load_pixels(row, self.resolution) for row in records])

    def features(self, pixels):
        rgb = pixels.float().div_(255)
        resized = F.interpolate(rgb, size=(320, 320), mode="bilinear", align_corners=False, antialias=True)
        model_input = ((resized - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        embedding = F.normalize(require_large_embedding(self.network(model_input)).float(), dim=1)
        sketch = F.adaptive_avg_pool2d(rgb, (16, 16)).flatten(1)
        return embedding, sketch

    def index_bank(self, bank, path, batch_size, progress, total):
        if path.is_file():
            with np.load(path, allow_pickle=False) as cached:
                if cached["ids"].tolist() != [row["id"] for row in bank]:
                    raise RuntimeError("저장된 방해 이미지 인덱스의 ID가 다릅니다.")
                return tuple(torch.from_numpy(cached[key]).to(CUDA) for key in ("embedding", "sketch"))
        embeddings, sketches = [], []
        total_batches = (len(bank) + batch_size - 1) // batch_size
        for index in range(0, len(bank), batch_size):
            progress.check()
            emb, rgb = self.features(self.load(bank[index:index + batch_size]))
            embeddings.append(emb)
            sketches.append(rgb)
            progress.update(min(index + batch_size, len(bank)), total,
                            f"방해 이미지 인덱스 {index // batch_size + 1}/{total_batches}")
        values = torch.cat(embeddings), torch.cat(sketches)
        write_atomic(path, lambda stream: np.savez(stream, ids=np.array([row["id"] for row in bank]),
                                                   embedding=values[0].cpu().numpy(), sketch=values[1].cpu().numpy()))
        return values

    def case_pixels(self, case, assets):
        local_ids = case["assets"]
        pixels = self.load([assets[key] for key in local_ids])
        mixed = mix_pixels(pixels, [q["weight_a"] for q in case["queries"]])
        return torch.cat([pixels, mixed])

    def score_case(self, case, features, sketches, bank, bank_lookup, k_values):
        local_ids = case["assets"]
        known_lookup = {key: index for index, key in enumerate(local_ids)}
        gallery = case["gallery"]
        dims = (features.shape[1], sketches.shape[1])
        refs = [torch.empty((len(gallery), dim), device=CUDA) for dim in dims]
        known = [(i, known_lookup[key]) for i, key in enumerate(gallery) if key in known_lookup]
        decoys = [(i, bank_lookup[key]) for i, key in enumerate(gallery) if key not in known_lookup]
        for result, local, cached in zip(refs, (features, sketches), bank, strict=True):
            if known:
                to_rows, from_rows = zip(*known)
                result[list(to_rows)] = local[list(from_rows)]
            if decoys:
                to_rows, from_rows = zip(*decoys)
                result[list(to_rows)] = cached[list(from_rows)]
        ref_embedding, ref_rgb = refs
        queries_embed, queries_rgb = features[len(local_ids):], sketches[len(local_ids):]
        norms = ref_rgb.square().sum(dim=1)
        similarity = queries_embed @ ref_embedding.T
        distance = torch.cdist(queries_rgb, ref_rgb, compute_mode="donot_use_mm_for_euclid_dist")
        values, ids = similarity.topk(max(k_values))
        rgb_ids = distance.topk(max(k_values), largest=False).indices
        # We refit the nearest single image directly to avoid cancellation around near matches.
        closest = rgb_ids[:, 0]
        best_single = (queries_rgb - ref_rgb[closest]).square().mean(dim=1).sqrt().tolist()
        shared_fits = gallery_pair_fits(ref_rgb, queries_rgb, ids, rgb_ids, k_values) if len(gallery) <= 128 else None
        results = []
        for q, y, sscd, rgb, second, single in zip(case["queries"], queries_rgb, ids.tolist(),
                                                   rgb_ids.tolist(), values[:, 1].tolist(), best_single, strict=True):
            by_k = {}
            for k in k_values:
                anchor = sscd[:k]
                if shared_fits is not None:
                    fits = shared_fits[k][len(results)]
                else:
                    internal = verify_pair(anchor, ref_rgb, y)
                    fits = (internal, search_partner(anchor, ref_rgb, norms, y, local_fit=internal),
                            search_partner(rgb[:k], ref_rgb, norms, y))
                by_k[str(k)] = {"B0": {"ids": [gallery[i] for i in anchor[:2]], "score": second}}
                for tag, fit in zip(("B1", "B2", "B3"), fits, strict=True):
                    rmse = fit["pair_rmse"]
                    by_k[str(k)][tag] = {
                        "ids": [gallery[i] for i in fit["pair"]],
                        "score": single - 2 * rmse if rmse is not None else None,
                        "pair_rmse": rmse, "single_rmse": single, "estimated_weight_first": fit["weight_first"],
                    }
                truth = set(q["source_ids"])
                by_k[str(k)]["diagnostics"] = {
                    "sscd_candidates": [gallery[i] for i in anchor],
                    "rgb_candidates": [gallery[i] for i in rgb[:k]],
                    "sscd_truth_covered": len(truth.intersection(gallery[i] for i in anchor)),
                    "rgb_truth_covered": len(truth.intersection(gallery[i] for i in rgb[:k])),
                }
            results.append({"id": q["id"], "weight_a": q["weight_a"], "true_ids": q["source_ids"], "by_k": by_k})
        return {"id": case["id"], "kind": case["kind"], "negative_type": case["negative_type"],
                "pair_group": case["pair_group"], "primary_weight": case["primary_weight"],
                "assets": case["assets"], "queries": results}

    def packets(self, cases, assets, bank, lookup, k_values, batch_size, progress):
        start = 0
        while start < len(cases):
            progress.check()
            group, inputs, size = [], [], 0
            while start < len(cases):
                case = cases[start]
                count = len(case["assets"]) + len(case["queries"])
                if group and size + count > batch_size:
                    break
                group.append(case)
                inputs.append(self.case_pixels(case, assets))
                size += count
                start += 1
            lengths = [len(item) for item in inputs]
            pixels = torch.cat(inputs)
            del inputs
            encoded = [self.features(chunk) for chunk in pixels.split(batch_size)]
            del pixels
            features, sketches = [torch.cat(parts).split(lengths) for parts in zip(*encoded, strict=True)]
            for case, feature, sketch in zip(group, features, sketches, strict=True):
                progress.check()
                yield self.score_case(case, feature, sketch, bank, lookup, k_values)


@torch.inference_mode()
def score_plan(root, plan, cfg, paths, k_values, batch_size, progress):
    check_cuda(cfg["gpu_memory_fraction"])
    out = root / plan["split"] / "scores"
    out.mkdir(parents=True, exist_ok=True)
    cases = plan["cases"]
    done = sum((out / (row["id"] + ".json")).is_file() for row in cases)
    progress.update(done, len(cases), "저장된 질의 쌍 확인 완료", force=True)
    assets = {row["id"]: row for row in plan["assets"]}
    bank_lookup = {row["id"]: index for index, row in enumerate(plan["bank"])}
    scorer = Scorer(paths["sscd"], cfg["resolution"])
    bank = scorer.index_bank(plan["bank"], root / "decoy_features.npz", batch_size, progress, len(cases))
    progress.update(done, len(cases), "질의 GPU 검색", measure=False, force=True)
    pending = [case for case in cases if not (out / (case["id"] + ".json")).is_file()]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(CUDA)
    started = time.perf_counter()
    for packet in scorer.packets(pending, assets, bank, bank_lookup, k_values, batch_size, progress):
        write_json(out / (packet["id"] + ".json"), packet)
        done += 1
        progress.update(done, len(cases), packet["id"])
        progress.check()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {"cases": len(cases), "scored": done, "batch": batch_size, "new_cases": len(pending),
            "scoring_seconds_this_attempt": elapsed,
            "new_cases_per_second": len(pending) / elapsed if pending and elapsed else None,
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(CUDA) / 1024**3, 3)}
