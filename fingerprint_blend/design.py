import hashlib
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from .runtime import digest, read_json, write_json

SPLITS = ("develop", "calibration", "final")
RATIOS = (10, 25, 50, 75, 90)
NEGATIVE_TYPES = ("single_known", "one_known_blend", "single_unknown", "two_unknown_blend")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def seeded(seed, *parts):
    return random.Random(int(digest([seed, *parts])[:16], 16))


def inside(root, value):
    path = (root / value).resolve()
    if root not in path.parents:
        raise ValueError(f"데이터 경로가 입력 폴더 밖에 있습니다 - {path}")
    return path


def source_row(path, **metadata):
    if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
        raise FileNotFoundError(f"원본 이미지가 없습니다 - {path}")
    st = path.stat()
    return {"image": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, **metadata}


def inventory(cfg, progress):
    spec = cfg["dataset"]
    root = Path(spec["root"]).resolve(strict=True)
    progress.update(0, 1, f"외부 원본 목록 읽기 - {root}", force=True)
    if spec["kind"] == "coco_pilot":
        folder = inside(root, spec["images"])
        coco = read_json(inside(root, spec["annotations"]))
        names = {row["id"]: row["file_name"] for row in coco["images"]}
        classes = {row["id"]: row["supercategory"] for row in coco["categories"]}
        largest = {}
        for box in coco["annotations"]:
            if not box["iscrowd"] and box["area"] > largest.get(box["image_id"], (-1, ""))[0]:
                largest[box["image_id"]] = (box["area"], classes[box["category_id"]])
        rows = [source_row(inside(folder, filename), original_id=str(ident),
                           topic=largest.get(ident, (0, "unlabeled"))[1])
                for ident, filename in sorted(names.items())]
    else:
        declaration = read_json(inside(root, spec["manifest"]))
        expected_size = (cfg["resolution"],) * 2
        rows = []
        families = {}
        for index, row in enumerate(declaration["images"]):
            progress.check()
            if row["split"] not in ("decoy", *SPLITS) or row["generator"] not in spec["generators"]:
                raise ValueError("생성 원본의 split과 생성기 ID를 확인하세요.")
            family = row["prompt_family"].strip()
            if not family or not row["prompt"].strip():
                raise ValueError("생성 원본의 프롬프트와 계열 기록이 필요합니다.")
            if family in families and families[family] != row["split"]:
                raise ValueError(f"프롬프트 계열이 여러 집합에 있습니다 - {family}")
            families[family] = row["split"]
            path = inside(root, row["image"])
            source = source_row(path, original_id=row["id"], split=row["split"],
                                topic=row.get("topic", family), generator=row["generator"],
                                prompt=row["prompt"], prompt_family=family)
            with Image.open(path) as image:
                if image.size != expected_size:
                    raise ValueError(f"확증 원본 크기가 {expected_size}와 다릅니다 - {path}: {image.size}")
            rows.append(source)
            progress.update(index + 1, len(declaration["images"]), "생성 원본·크기·프롬프트 계열 확인")
    if not rows or len({row["original_id"] for row in rows}) != len(rows):
        raise ValueError("원본 ID가 비어 있거나 중복되었습니다.")
    progress.update(1, 1, f"원본 {len(rows):,}장", force=True)
    return {"scope": spec["kind"], "root": str(root), "images": rows}


def deduplicate(raw, progress, checkpoint):
    rows = raw["images"]
    stamp = digest(raw)
    hashes = []
    if checkpoint.is_file():
        saved = read_json(checkpoint)
        if saved["inventory_sha256"] != stamp or len(saved["hashes"]) > len(rows):
            raise ValueError("원본 목록과 중복 검사 체크포인트가 다릅니다.")
        hashes = saved["hashes"]
    start = len(hashes)
    progress.update(start, len(rows), "파일 SHA-256 확인", force=True)
    try:
        for i in range(start, len(rows)):
            progress.check()
            with checked_file(rows[i]).open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
            if len(hashes) % 64 == 0:
                write_json(checkpoint, {"inventory_sha256": stamp, "hashes": hashes})
            progress.update(i + 1, len(rows), "파일 내용 중복 확인")
    finally:
        if len(hashes) > start:
            write_json(checkpoint, {"inventory_sha256": stamp, "hashes": hashes})
    seen, unique, duplicates = {}, [], []
    for row, checksum in zip(rows, hashes, strict=True):
        if checksum in seen:
            previous = seen[checksum]
            if raw["scope"] == "generated_confirmatory" and previous["split"] != row["split"]:
                raise ValueError(f"같은 파일이 개발·보정·독립 자료를 넘나듭니다 - {row['image']}")
            duplicates.append({"image": row["image"], "same_as": previous["image"]})
        else:
            item = {**row, "id": "img_" + checksum, "sha256": checksum}
            unique.append(item)
            seen[checksum] = item
    progress.update(len(rows), len(rows), f"고유 원본 {len(unique):,}장", force=True)
    return {**raw, "images": unique, "duplicates": duplicates}


def checked_file(row):
    path = Path(row["image"])
    st = path.stat()
    if (st.st_size, st.st_mtime_ns) != (row["size"], row["mtime_ns"]):
        raise ValueError(f"등록 후 원본 파일이 바뀌었습니다 - {path}")
    return path


def draw_case_specs(cfg, split, n_positive, n_negative, n_same):
    for seq, kind in enumerate(["positive"] * n_positive + ["negative"] * n_negative + ["same"] * n_same):
        draw = seeded(cfg["seed"], split, seq, "case")
        negative = draw.choice(NEGATIVE_TYPES) if kind == "negative" else None
        ratios = ((100,) if negative in ("single_known", "single_unknown") else (draw.choice(RATIOS),)
                  if negative else RATIOS)
        yield seq, kind, negative, ratios


def source_counts(cfg, split, *counts):
    return sum(1 if ratios == (100,) else 2 for _, _, _, ratios in draw_case_specs(cfg, split, *counts))


def configured_counts(cfg, split):
    row = cfg["pilot_holdout"] if split == "final" else cfg[split]
    return row["positive"], row["negative"], row["same_model"]


def partition(cfg, catalog):
    rows = list(catalog["images"])
    seeded(cfg["seed"], "partition").shuffle(rows)
    if catalog["scope"] == "coco_pilot":
        a = cfg["decoy_count"]
        b = a + source_counts(cfg, "develop", *configured_counts(cfg, "develop"))
        c = b + source_counts(cfg, "calibration", *configured_counts(cfg, "calibration"))
        groups = {"decoy": rows[:a], "develop": rows[a:b], "calibration": rows[b:c], "final": rows[c:]}
    else:
        groups = {key: [row for row in rows if row["split"] == key] for key in ("decoy", *SPLITS)}
        groups["decoy"] = groups["decoy"][:cfg["decoy_count"]]
    if len(groups["decoy"]) < cfg["gallery_size"] or any(not groups[key] for key in SPLITS):
        raise ValueError("등록 방해 목록 또는 서로소 평가 집합에 필요한 원본이 부족합니다.")
    if catalog["scope"] == "generated_confirmatory":
        for key in SPLITS:
            if {row["generator"] for row in groups[key]} != set(cfg["dataset"]["generators"]):
                raise ValueError(f"{key} 자료에 두 지정 생성기의 원본이 모두 필요합니다.")
    return {"scope": catalog["scope"], "groups": groups,
            "counts": {key: len(items) for key, items in groups.items()}}


def build_plan(cfg, partitioned, split, n_positive, n_negative, n_same, progress=None):
    bank = partitioned["groups"]["decoy"]
    pool = list(partitioned["groups"][split])
    min_files = source_counts(cfg, split, n_positive, n_negative, n_same)
    if min_files > len(pool):
        raise ValueError(f"{split}의 원본 부족 - 필요 {min_files:,}장, 보유 {len(pool):,}장")
    scope = partitioned["scope"]
    cases, assets = [], []
    for seq, kind, neg_type, ratios in draw_case_specs(cfg, split, n_positive, n_negative, n_same):
        if progress is not None:
            progress.check()
            progress.update(seq, n_positive + n_negative + n_same, f"{split} 원본·등록 목록 배정")
        draw = seeded(cfg["seed"], split, seq, "pair")
        if scope == "generated_confirmatory":
            models = cfg["dataset"]["generators"]
            if kind == "same":
                models = [models[seq % 2]] * 2
            if ratios == (100,):
                available = Counter(row["generator"] for row in pool)
                models = [max(available, key=available.get)]
            a = take(pool, draw, lambda row: row["generator"] == models[0])
        else:
            a = pool.pop()
        used = [a]
        if ratios != (100,):
            prefer_related = bool(draw.randrange(2))
            matches = lambda row: scope == "coco_pilot" or row["generator"] == models[1]
            field = "topic" if scope == "coco_pilot" else "prompt"
            b = take(pool, draw, matches, lambda row: (row[field] == a[field]) == prefer_related)
            used.append(b)
        assets.extend(used)
        if kind != "negative":
            known = used
        elif neg_type in ("single_known", "one_known_blend"):
            known = [draw.choice(used)]
        else:
            known = []
        needed = cfg["gallery_size"] - len(known)
        topical = [row for row in bank if row["topic"] == a["topic"]]
        similar = draw.sample(topical, min(len(topical), cfg["topic_decoys"], needed))
        picked = {row["id"] for row in similar}
        other = draw.sample([row for row in bank if row["id"] not in picked], needed - len(similar))
        gallery = sorted(row["id"] for row in [*known, *similar, *other])
        primary = draw.choice((10, 90))
        prefix = f"{split}_{seq:06d}"
        pair_field = "topic" if scope == "coco_pilot" else "prompt"
        related = len(used) == 2 and used[0][pair_field] == used[1][pair_field]
        pair_group = (("same_" if related else "different_") + pair_field) if len(used) == 2 else "single"
        queries = [{"id": f"{prefix}_{ratio:03d}", "weight_a": ratio,
                    "source_ids": sorted(row["id"] for row in known)} for ratio in ratios]
        cases.append({"id": prefix, "kind": kind, "negative_type": neg_type, "pair_group": pair_group,
                      "primary_weight": primary, "assets": [row["id"] for row in used],
                      "gallery": gallery, "queries": queries})
    return {"split": split, "scope": scope, "assets": assets, "bank": bank, "cases": cases}


def take(pool, draw, eligible, preferred=None):
    joint, fallback = [], []
    for index, row in enumerate(pool):
        if eligible(row):
            fallback.append(index)
            if preferred is not None and preferred(row):
                joint.append(index)
    choices = joint or fallback
    if not choices:
        raise ValueError("요구되는 생성기 조합의 독립 원본이 부족합니다.")
    return pool.pop(draw.choice(choices))


def verify_plan(plan, cfg):
    bank = {row["id"] for row in plan["bank"]}
    declared = {row["id"] for row in plan["assets"]}
    generators = {row["id"]: row.get("generator") for row in plan["assets"]}
    used = set()
    for case in plan["cases"]:
        assets, gallery = set(case["assets"]), set(case["gallery"])
        if assets & used or len(assets) != len(case["assets"]) or not assets <= declared:
            raise ValueError("독립 실험 사례에 원본이 재사용됐습니다.")
        used |= assets
        if len(gallery) != cfg["gallery_size"] or not gallery <= (assets | bank):
            raise ValueError("등록 목록 크기 또는 출처가 다릅니다.")
        observed = tuple(query["weight_a"] for query in case["queries"])
        if len(gallery) != len(case["gallery"]):
            raise ValueError("등록 목록의 ID가 중복됐습니다.")
        if plan["scope"] == "generated_confirmatory" and case["kind"] in ("positive", "same"):
            models = [generators[key] for key in case["assets"]]
            if (len(models) != 2 or not set(models) <= set(cfg["dataset"]["generators"])
                    or (models[0] == models[1]) != (case["kind"] == "same")):
                raise ValueError("주 평가와 같은 생성기 대조군의 생성기 배정이 다릅니다.")
        if case["kind"] == "negative":
            single = case["negative_type"] in ("single_known", "single_unknown")
            if (len(observed) != 1 or len(assets) != (1 if single else 2)
                    or observed[0] not in ((100,) if single else RATIOS)):
                raise ValueError("음성 대조군 원본 수 또는 혼합 비율이 다릅니다.")
        if case["kind"] != "negative" and (observed != RATIOS or case["primary_weight"] not in (10, 90)):
            raise ValueError("H1~H3의 대응 혼합 조건이 없습니다.")
        expected_count = {"single_known": 1, "one_known_blend": 1,
                          "single_unknown": 0, "two_unknown_blend": 0, None: 2}[case["negative_type"]]
        if len(assets & gallery) != expected_count:
            raise ValueError("등록 출처 개수가 배정 조건과 다릅니다.")
        if any(set(q["source_ids"]) != (assets & gallery) for q in case["queries"]):
            raise ValueError("실제 등록 출처와 정답이 다릅니다.")
    if used != declared or used & bank:
        raise ValueError("원본 집합과 사례의 등록 장부가 일치하지 않습니다.")
    return {"cases": len(plan["cases"]), "unique_sources": len(used), "gallery_size": cfg["gallery_size"]}
