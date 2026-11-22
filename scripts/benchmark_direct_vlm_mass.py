"""Locked, local Qwen3-VL experiment: per-dish gram estimates from one RGB photo."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/direct_mass_models_v1/vlm"
MODEL = ROOT / "models/chinese-vlm-qwen3-2b"
PHOTOS = ROOT / "data/processed/chinese_portions_v2/photos.json"
SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
MENU = ROOT / "data/chinese_portion_menu.json"
ECUST = ROOT / "data/processed/ecustfd_portion_mass_v1/manifest.csv"
RAW = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
COMMON = ("请根据这张食品照片，估计图中每一种成品食物的可食重量（克）。同一种食物在图中的所有份量相加。"
          "分别报告各道菜，使用成品菜名。不要拆成油盐等配料，不要估算盘、碗或整餐总重。"
          "无法估重时把 grams 写成 null。只返回 JSON 数组，每项两个字段：name（菜名）和 grams（正数克数或 null）。"
          "无可识别食物时返回 []。")
OPEN_PROMPT = COMMON + "请自行辨认菜品，使用常见中文菜名。"
KNOWN_PROMPT = COMMON + "用户已确认以下菜名。请对每个菜名估计一次并原样保留它的名称：" + "{names}"
MAX_TOKENS = 256
IMAGE_SIZE = {"shortest_edge": 65536, "longest_edge": 262144}
SEED = 42
ARMS = ["auto", "given_names"]
ECUST_NAMES = {
    "apple": "苹果", "banana": "香蕉", "bread": "面包", "bun": "bun", "doughnut": "甜甜圈",
    "egg": "鸡蛋", "fired_dough_twist": "麻花", "grape": "葡萄", "lemon": "柠檬",
    "litchi": "荔枝", "mango": "芒果", "mooncake": "月饼", "orange": "橙子",
    "peach": "桃子", "pear": "梨", "plum": "李子", "qiwi": "猕猴桃", "sachima": "沙琪玛",
    "tomato": "番茄",
}
ALIASES = {
    "白米饭": "米饭", "白饭": "米饭", "大米饭": "米饭", "rice": "米饭",
    "plain rice": "米饭", "white rice": "米饭", "steamed rice": "米饭",
    "番茄炒蛋": "西红柿炒鸡蛋", "西红柿炒蛋": "西红柿炒鸡蛋", "番茄炒鸡蛋": "西红柿炒鸡蛋",
    "白切鸡": "白斩鸡", "炒包菜": "炒卷心菜", "炒包心菜": "炒卷心菜",
    "西红柿": "番茄", "桃": "桃子", "李": "李子", "橙": "橙子", "奇异果": "猕猴桃",
    "kiwi": "猕猴桃", "kiwifruit": "猕猴桃", "沙其马": "沙琪玛", "萨其马": "沙琪玛",
    "甜面圈": "甜甜圈", "donut": "甜甜圈", "煮鸡蛋": "鸡蛋", "水煮蛋": "鸡蛋", **ECUST_NAMES,
}


def read(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(stream):
    import hashlib
    return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(text, prefix="foodcal-vlm-direct-grams-v1/"):
    return sha256((prefix + text).encode()).hexdigest()


def normalize_name(text):
    value = unicodedata.normalize("NFKC", text).strip().lower()
    return ALIASES.get(value, value)


def parse(text):
    import math
    raw = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1)
    try:
        values = json.loads(raw)
    except ValueError:
        return {"schema_valid": False, "items": []}
    if not isinstance(values, list):
        return {"schema_valid": False, "items": []}
    items = []
    for item in values:
        if not isinstance(item, dict) or set(item) != {"name", "grams"} or not isinstance(item["name"], str) or not item["name"].strip():
            return {"schema_valid": False, "items": []}
        grams = item["grams"]
        if grams is not None and (type(grams) not in (float, int) or not math.isfinite(grams) or not 0 < grams <= 5000):
            return {"schema_valid": False, "items": []}
        items.append({"name": normalize_name(item["name"]), "grams": grams})
    return {"schema_valid": True, "items": items}


def references():
    photos = {r["id"]: r for r in read(PHOTOS)}
    names = {f["id"]: f["name"] for f in read(MENU)["foods"]}
    with ECUST.open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    return photos, names, read(SPLITS), read(MEALS), records


def make_plan():
    photos, names, splits, meals, records = references()
    participants, meal_groups = set(), set()
    for ids in splits.values():
        people = {photos[i]["patient_group"] for i in ids}
        meal_ids = {meals[i] for i in ids}
        if participants & people or meal_groups & meal_ids:
            raise ValueError("DFood split overlap")
        participants.update(people)
        meal_groups.update(meal_ids)
    by_meal = defaultdict(list)
    for i in splits["held_out"]:
        by_meal[meals[i]].append(i)
    sample = []
    for group, images in sorted(by_meal.items()):
        rice = [i for i in images if any(f["food_id"] == 0 for f in photos[i]["portions"])]
        # Same pre-existing selection as the production rice audit for paired comparisons.
        i = min(rice or images, key=lambda value: rank(value, "foodcal-open-rice-v1/"))
        path = RAW / (i + ".png")
        dishes = sorted({names[p["food_id"]] for p in photos[i]["portions"]})
        sample.append({"source": "dfood", "id": i, "cluster": photos[i]["patient_group"], "group": group,
                       "path": str(path.relative_to(ROOT)), "image_sha256": digest(path), "names": dishes})
    roles = {}
    by_group = defaultdict(lambda: defaultdict(list))
    for r in records:
        group = r["physical_group_id"]
        if roles.setdefault(group, r["split"]) != r["split"]:
            raise ValueError("ECUST physical portion overlap")
        if r["split"] == "test":
            by_group[group][r["image_path"]].append(r)
    for group, images in sorted(by_group.items()):
        # One view per group and set of jointly observed source labels.
        compositions = defaultdict(list)
        for path, rows in images.items():
            dishes = tuple(sorted({ECUST_NAMES[r["class_name"]] for r in rows}))
            compositions[dishes].append(path)
        for dishes, paths in sorted(compositions.items()):
            path = min(paths, key=rank)
            checksum = digest(ROOT / path)
            if {r["image_sha256"] for r in images[path]} != {checksum}:
                raise ValueError("ECUST source image changed")
            sample.append({"source": "ecust", "id": Path(path).name, "cluster": group, "group": group,
                           "path": path, "image_sha256": checksum, "names": list(dishes)})
    if len({r["image_sha256"] for r in sample}) != len(sample):
        raise ValueError("Repeated sample bytes")
    return {"version": 1, "sources": {"dfood": "https://doi.org/10.57760/sciencedb.28012",
            "ecust": "https://github.com/Liang-yc/ECUSTFD-resized-/tree/59603e70c99807af46df9af3c2c507995fdd0029"},
            "method": "Zero-shot per named dish from whole RGB. No crops, true weights, source filename, bounding boxes, scale metadata or other view in prompts. Given_names reveals source dish presence; auto gets no menu or names. Neither arm gets the other answer.",
            "sample_selection": "All DFood held-out meal groups; one hash-ranked view, preferring a rice-positive view if present. All ECUST test physical groups; one hash-ranked view per distinct composition in the group. Neither weights nor predictions used for selection.",
            "units": "Sum labelled portions of the same dish within the image. Auto uses strict explicit source names or predeclared aliases; unsupported names remain unmatched. Duplicate model entries for the same canonical dish are ambiguous and withheld.",
            "comparison": "Report valid named estimates/true dishes, false positive names, schema errors, gram error on paired subset, full-set and paired training baselines. Class medians of independent training meal/physical-group medians; fallback training global median. No test-dependent calibration or gain-based selection. Also compare production matched rice on identical images.",
            "model": read(MODEL / "provenance.json"), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in (PHOTOS, MENU, SPLITS, MEALS, ECUST)},
            "open_prompt": OPEN_PROMPT, "given_names_template": KNOWN_PROMPT, "max_tokens": MAX_TOKENS,
            "image_processor_size": IMAGE_SIZE, "temperature": 0.0, "seed": SEED,
            "name_aliases": ALIASES, "ecust_names": ECUST_NAMES, "schema": "Whole JSON array; optional whole Markdown JSON fence. Each object has exactly name:string and grams:null or finite number in (0,5000]. Invalid response yields no usable estimates.",
            "sample": sorted(sample, key=lambda x: rank(x["source"] + "/" + x["id"]))}


def locked_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    plan = make_plan()
    if path.exists() and read(path) != plan:
        raise ValueError("Frozen protocol differs")
    if not path.exists():
        dump(path, plan)
    return plan, digest(path)


def predict(plan_loader=locked_plan, output=OUT):
    import importlib.metadata
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image, ImageOps
    plan, plan_hash = plan_loader()
    for asset in plan["model"]["files"]:
        if digest(MODEL / asset["file"]) != asset["sha256"]:
            raise ValueError("Changed local model asset: " + asset["file"])
    model, processor = load(str(MODEL), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = IMAGE_SIZE.copy()
    jobs = [(i, arm) for i in plan["sample"] for arm in ARMS]
    path = output / "predictions.jsonl"
    prior = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if len(prior) > len(jobs):
        raise ValueError("Journal longer than plan")
    for result, (row, arm) in zip(prior, jobs):
        if (result["protocol_sha256"], result["source"], result["id"], result["arm"]) != (plan_hash, row["source"], row["id"], arm):
            raise ValueError("Mismatched prediction journal")
    with path.open("a") as out:
        for index, (r, arm) in enumerate(jobs[len(prior):], len(prior) + 1):
            prompt = OPEN_PROMPT if arm == "auto" else KNOWN_PROMPT.format(names=json.dumps(r["names"], ensure_ascii=False))
            if digest(ROOT / r["path"]) != r["image_sha256"]:
                raise ValueError("Changed image bytes: " + r["path"])
            with Image.open(ROOT / r["path"]) as rgb:
                image = ImageOps.exif_transpose(rgb).convert("RGB")
            rendered = apply_chat_template(processor, model.config, prompt, num_images=1)
            mx.random.seed(SEED)
            tick = time.perf_counter()
            result = generate(model, processor, rendered, image=[image], temperature=0.0, max_tokens=MAX_TOKENS, verbose=False)
            record = {"protocol_sha256": plan_hash, "source": r["source"], "id": r["id"], "arm": arm,
                      "raw": result.text, "parsed": parse(result.text), "seconds": round(time.perf_counter() - tick, 4)}
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            if index == 1 or index % 20 == 0 or index == len(jobs):
                print(f"Completed {index}/{len(jobs)}", flush=True)
    dump(output / "runtime.json", {"packages": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-vlm", "transformers", "pillow")},
         "model_assets_verified": len(plan["model"]["files"]), "jobs": len(jobs), "journal_sha256": digest(path),
         "inference_script_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "predict"))
    args = parser.parse_args()
    if args.stage == "plan":
        protocol, checksum = locked_plan()
        print("Locked", len(protocol["sample"]), "photos.", checksum)
    else:
        predict()
