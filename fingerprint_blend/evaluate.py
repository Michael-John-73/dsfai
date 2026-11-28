import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
from torchvision import transforms


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((320, 320), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def require_large_embedding(features):
    if features.ndim != 2 or features.shape[1] != 1024:
        raise ValueError(f"SSCD-Large는 이미지당 1024차원 특징이 필요합니다. 출력 크기 - {tuple(features.shape)}")
    return features


def load_manifest(path):
    with path.open(encoding="utf-8-sig") as stream:
        manifest = json.load(stream)
    gallery, queries = manifest["gallery"], manifest["queries"]
    gallery_ids = {item["id"] for item in gallery}
    if len(gallery_ids) != len(gallery) or len(gallery) < 2:
        raise ValueError("등록 이미지 ID는 고유해야 하며 두 개 이상 필요합니다.")
    if not queries or len({item["id"] for item in queries}) != len(queries):
        raise ValueError("질의가 하나 이상 필요하며 질의 ID는 고유해야 합니다.")
    for item in queries:
        sources = item["source_ids"]
        if len(sources) > 2 or len(sources) != len(set(sources)) or not set(sources) <= gallery_ids:
            raise ValueError(f"잘못된 질의 정답 ID - {item['id']}")
    return gallery, queries


def encode(items, root, size, models, device, batch_size, phase):
    descriptors = {name: [] for name in models}
    sketches = []
    with tqdm(total=len(items), desc=phase, unit="장") as progress:
        for start in range(0, len(items), batch_size):
            tensors, pixels = [], []
            for item in items[start:start + batch_size]:
                with Image.open(root / item["image"]) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
                    if rgb.size != size:
                        raise ValueError(f"공통 픽셀 좌표 크기가 다릅니다 - {item['image']}")
                    tensors.append(IMAGE_TRANSFORM(rgb))
                    pixels.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1))
            batch = torch.stack(tensors).to(device)
            for name, model in models.items():
                features = require_large_embedding(model(batch)).float()
                descriptors[name].append(F.normalize(features, dim=1))
            rgb_batch = torch.stack(pixels).to(device=device, dtype=torch.float32).div_(255)
            sketches.append(F.adaptive_avg_pool2d(rgb_batch, (16, 16)).flatten(1))
            progress.update(len(tensors))
    return {name: torch.cat(parts) for name, parts in descriptors.items()}, torch.cat(sketches)


def verify_pair(shortlist, reference, query):
    # We fit y = alpha * a + (1 - alpha) * b in the same RGB pixel space.
    selected = reference[shortlist]
    rows, cols = torch.triu_indices(len(shortlist), len(shortlist), 1, device=query.device)
    b = selected[cols]
    a = selected[rows]
    delta = a - b
    target = query - b
    energy = delta.square().sum(dim=1)
    roundoff = (4 * torch.finfo(reference.dtype).eps * (a.square() + b.square()).sum(dim=1)).clamp_min(1e-12)
    alpha = ((target * delta).sum(dim=1) / torch.maximum(energy, roundoff)).clamp(0, 1)
    error = (target - alpha[:, None] * delta).square().mean(dim=1)
    # We treat boundary solutions as single-image fits.
    interior = (energy > roundoff) & (alpha > 0) & (alpha < 1)
    error = error.masked_fill(~interior, torch.inf)
    best = int(error.argmin().item())
    single_errors = (selected - query).square().mean(dim=1)
    single = int(single_errors.argmin().item())
    result = {"single": shortlist[single], "single_rmse": float(single_errors[single].sqrt().item())}
    if bool(interior[best].item()):
        result.update(pair=[shortlist[int(rows[best].item())], shortlist[int(cols[best].item())]],
                      weight_first=float(alpha[best].item()), pair_rmse=float(error[best].sqrt().item()))
    else:
        result.update(pair=[], weight_first=None, pair_rmse=None)
    return result


def search_partner(shortlist, reference, reference_norm, query, local_fit=None):
    """We fit a second source across all registered RGB fingerprints for each anchor."""
    anchor_ids = torch.as_tensor(shortlist, device=query.device)
    anchors = reference[anchor_ids]
    anchor_norm = reference_norm[anchor_ids, None]
    offset = query - anchors
    offset_norm = offset.square().sum(dim=1, keepdim=True)
    anchor_projection = (offset * anchors).sum(dim=1, keepdim=True)
    best_error = query.new_full((), torch.inf)
    best_anchor = torch.zeros((), dtype=torch.long, device=query.device)
    best_partner = torch.zeros_like(best_anchor)
    for start in range(0, len(reference), 4096):
        end = min(start + 4096, len(reference))
        block = reference[start:end]
        norm_sum = anchor_norm + reference_norm[start:end]
        energy = norm_sum - 2 * (anchors @ block.T)
        projection = (offset @ block.T) - anchor_projection
        roundoff = (4 * torch.finfo(reference.dtype).eps * norm_sum).clamp_min(1e-12)
        weight = projection / torch.maximum(energy, roundoff)
        partner_ids = torch.arange(start, end, device=query.device)
        distinct = anchor_ids[:, None] != partner_ids
        interior = distinct & (energy > roundoff) & (weight > 0) & (weight < 1)
        error = (offset_norm - weight * projection).clamp_min(0).masked_fill(~interior, torch.inf)
        error, index = error.flatten().min(dim=0)
        better = error < best_error
        best_error = torch.minimum(best_error, error)
        best_anchor = torch.where(better, index // len(block), best_anchor)
        best_partner = torch.where(better, start + index % len(block), best_partner)
    if local_fit is None:
        local_fit = verify_pair(shortlist, reference, query)
    if not torch.isfinite(best_error).item():
        return local_fit
    fit = verify_pair([shortlist[best_anchor.item()], best_partner.item()], reference, query)
    if fit["pair_rmse"] is None or (local_fit["pair_rmse"] is not None and local_fit["pair_rmse"] < fit["pair_rmse"]):
        return local_fit
    return fit


@torch.inference_mode()
def evaluate(args):
    start = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    gallery, queries = load_manifest(args.manifest)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다.")
    checkpoints = {"sscd_large": args.sscd_large}
    models = {name: torch.jit.load(str(path), map_location=device).eval()
              for name, path in checkpoints.items() if path is not None}
    root = args.manifest.resolve().parent
    with Image.open(root / gallery[0]["image"]) as image:
        size = ImageOps.exif_transpose(image).size
    references, reference_rgb = encode(gallery, root, size, models, device, args.batch_size, "등록 핑거프린트")
    probes, query_rgb = encode(queries, root, size, models, device, args.batch_size, "질의 핑거프린트")
    reference_norm = reference_rgb.square().sum(dim=1)
    top_k = min(args.top_k, len(gallery))
    ids = [item["id"] for item in gallery]
    records = []
    with tqdm(total=len(queries), desc="두 번째 출처 검색 및 재합성", unit="장") as progress:
        for begin in range(0, len(queries), args.batch_size):
            end = min(begin + args.batch_size, len(queries))
            ranks = {name: (embed[begin:end] @ references[name].T).topk(top_k).indices.tolist()
                     for name, embed in probes.items()}
            # We omit the query norm because it is constant across references.
            rgb_distance = reference_norm - 2 * (query_rgb[begin:end] @ reference_rgb.T)
            ranks["rgb_only"] = rgb_distance.topk(top_k, largest=False).indices.tolist()
            for i in range(begin, end):
                for method, rows in ranks.items():
                    shortlist = rows[i - begin]
                    fit = verify_pair(shortlist, reference_rgb, query_rgb[i])
                    global_fit = search_partner(shortlist, reference_rgb, reference_norm, query_rgb[i])
                    records.append({"query_id": queries[i]["id"], "method": method,
                                    "source_ids": queries[i]["source_ids"],
                                    "shortlist_ids": [ids[j] for j in shortlist],
                                    "ranked_top2_ids": [ids[j] for j in shortlist[:2]],
                                    "reconstructed_pair_ids": [ids[j] for j in fit["pair"]],
                                    "global_partner_pair_ids": [ids[j] for j in global_fit["pair"]],
                                    "global_partner_rmse": global_fit["pair_rmse"],
                                    "global_partner_weight_first": global_fit["weight_first"],
                                    "best_single_id": ids[fit["single"]],
                                    **{key: fit[key] for key in ("single_rmse", "pair_rmse", "weight_first")}})
            progress.update(end - begin)
    summary = {}
    for method in dict.fromkeys(item["method"] for item in records):
        pairs = [row for row in records if row["method"] == method and len(row["source_ids"]) == 2]
        summary[method] = {"two_source_count": len(pairs), **{
            name: sum(set(row["source_ids"]) <= set(row[field]) for row in pairs) / len(pairs) if pairs else None
            for name, field in (("shortlist_both_rate", "shortlist_ids"), ("top2_both_rate", "ranked_top2_ids"),
                                ("reconstructed_pair_both_rate", "reconstructed_pair_ids"),
                                ("global_partner_both_rate", "global_partner_pair_ids"))}}
    report = {"top_k": top_k, "elapsed_seconds": time.perf_counter() - start,
              "summary": summary, "queries": records}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"완료 - 총 {report['elapsed_seconds']:.1f}초 / {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="전체 픽셀 혼합에서 등록 원본 두 개의 후보 순위를 평가합니다.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sscd-large", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    if options.top_k < 2 or options.batch_size < 1:
        parser.error("top-k는 2 이상, 배치는 1 이상이어야 합니다.")
    evaluate(options)
