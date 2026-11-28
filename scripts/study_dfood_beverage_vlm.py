"""Probe a frozen local VLM's ability to distinguish drinks from prepared food."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import time

from foodcal.open_food import ASSETS, MODEL_ID, REVISION, OpenFoodRecognizer
from study_dfood_beverage_margin import DFOOD, EXTERNAL, MARKET, MARKET_IMAGES, REGIONAL, RICE, RICE_LABELS, ROOT, RUNS
from study_dfood_beverage_margin import digest, full_evaluation, read, regional_rows, write_new


OUT = RUNS / "dfood_beverage_vlm_v1"
MODEL = ROOT / "models/chinese-vlm-qwen3-2b"
IMAGE_SIZE = {"shortest_edge": 65536, "longest_edge": 262144}
SEED = 20261128
MAX_TOKENS = 40
SCENES = {"drink_only", "solid_food", "mixed", "uncertain"}
# Public Commons held cup-only subjects were manually reviewed before the run.
VISIBLE_COFFEE = {135405591, 136675314, 195338655, 195338656}
EMPTY_OR_OPAQUE = {123919057, 131656045, 147143978}
PROMPT = (
    '根据整张图片的真实可见内容判断饮食场景。只输出一个JSON对象，例如{"scene":"uncertain"}，不要写解释。'
    'scene只能是下面四项之一：'
    'drink_only：能清楚看到单独的饮料（如咖啡、茶、奶茶、汽水或啤酒），或明确可辨认的饮料包装，且没有独立可食的菜、主食或点心。'
    'solid_food：能看到正餐、主食、零食或甜点，但没有明确饮料；米饭、泡面、汤、粥都按食物处理。'
    'mixed：同时有明确饮料和独立可食的食物。'
    'uncertain：视野不足、普通杯子或无明确标签的不透明容器，其内容看不清，或没有辨认到食物和饮料。'
    '不要把盛饭或汤的碗当成饮料。不要仅因为看到杯、瓶、碗或包装就猜测其内容。'
)


def parsed_scene(raw):
    response = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", response)
    if fence:
        response = fence[1]
    try:
        parsed = json.loads(response)
    except ValueError:
        return None
    if isinstance(parsed, dict) and set(parsed) == {"scene"} and isinstance(parsed["scene"], str) and parsed["scene"] in SCENES:
        return parsed["scene"]
    return None


def balanced_rows():
    locations = {}
    chosen = []
    for row in full_evaluation():
        if row["role"] in {"development", "calibration"}:
            locations.setdefault((row["role"], row["group"]), []).append(row)
        else:
            chosen.append(row)
    for group in locations.values():
        chosen.append(min(group, key=lambda r: sha256((str(SEED) + "/" + r["photo"]).encode()).hexdigest()))
    roles = Counter(r["role"] for r in chosen)
    if roles != {"commons": 104, "lefood": 78, "market": 22, "development": 13, "calibration": 10}:
        raise ValueError("Unexpected split membership")
    if len(set(r["sha256"] for r in chosen)) != len(chosen):
        raise ValueError("Identical photos in the frozen roles")
    return chosen


def plan(out):
    table = balanced_rows()
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "protocol.json", {
        "scope": "Frozen local model with one prompt. No tuning, examples, market labels, API calls or generated grams.",
        "decision": "Only exact valid drink_only would suppress a candidate. Mixed, food, uncertain and invalid output retain the original.",
        "truth": "Commons: 4 publicly reviewed visible coffees, 3 empty/opaque standalone cup scenes, 97 protected food subjects. "
                 "Other food controls: 78 served LeFood white rice and one SHA-ranked meal per historical DFood validation participant. "
                 "All 22 market images retained, same publications identify 6 beverages by serving unit after lock.",
        "seed": SEED, "max_tokens": MAX_TOKENS, "temperature": 0., "image_processor_size": IMAGE_SIZE,
        "prompt": PROMPT, "model_id": MODEL_ID, "revision": REVISION, "asset_hashes": ASSETS,
        "script_sha256": digest(Path(__file__)),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (REGIONAL, RICE, MARKET_IMAGES, DFOOD / "predictions.json")},
        "photos": table,
    })
    print(f"Locked {len(table)} photos", flush=True)


def predict(out):
    import importlib.metadata

    from PIL import Image, ImageOps
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    protocol = read(out / "protocol.json")
    if (protocol["script_sha256"] != digest(Path(__file__)) or protocol["photos"] != balanced_rows()
            or any(digest(ROOT / p) != h for p, h in protocol["source_sha256"].items())):
        raise ValueError("Locked inference protocol changed")
    OpenFoodRecognizer(MODEL)._verify_assets()
    model, processor = load(str(MODEL), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = IMAGE_SIZE.copy()
    prompt = apply_chat_template(processor, model.config, PROMPT, num_images=1)
    path = out / "predictions.jsonl"
    photos = protocol["photos"]
    fingerprint = digest(out / "protocol.json")
    existing = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if (len(existing) > len(photos) or
            any(r["photo"] != p["photo"] or r["sha256"] != p["sha256"] or r["protocol_sha256"] != fingerprint
                for r, p in zip(existing, photos))):
        raise ValueError("Resumed journal conflicts with locked manifest")
    start = time.monotonic()
    with path.open("a", encoding="utf-8") as journal:
        for n, row in enumerate(photos[len(existing):], start=len(existing) + 1):
            image_path = ROOT / row["path"]
            if digest(image_path) != row["sha256"]:
                raise ValueError(f"Image source hash differs: {row['photo']}")
            with Image.open(image_path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            mx.random.seed(SEED)
            result = generate(model, processor, prompt, image=[image], temperature=0., max_tokens=MAX_TOKENS, verbose=False)
            record = {**row, "protocol_sha256": fingerprint, "scene": parsed_scene(result.text), "raw": result.text}
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=journal, flush=True)
            if n == 1 or n % 20 == 0 or n == len(photos):
                print(f"Replayed {n}/{len(photos)} photos, {time.monotonic() - start:.1f} s", flush=True)
    write_new(out / "prediction_lock.json", {"protocol_sha256": fingerprint, "journal_sha256": digest(path),
                                             "rows": len(photos), "environment": {
                                                 k: importlib.metadata.version(k) for k in ("mlx", "mlx-vlm", "pillow", "transformers")
                                             }})


def summaries(rows):
    return {"photos": len(rows), "groups": len({r["group"] for r in rows}),
            "scene_counts": dict(Counter(r["scene"] or "invalid" for r in rows)),
            "drink_only": sum(r["scene"] == "drink_only" for r in rows)}


def score(out):
    lock = read(out / "prediction_lock.json")
    path = out / "predictions.jsonl"
    if digest(path) != lock["journal_sha256"] or digest(out / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("Prediction journal must be frozen before scoring")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len(rows) != lock["rows"] or len({r["photo"] for r in rows}) != lock["rows"]:
        raise ValueError("Scoring needs every frozen raw output")
    common = {r["photo"]: r for r in rows if r["role"] == "commons"}
    source = {f"commons:{r['page']}": r for r in regional_rows() if r["split"] == "prospective"}
    reviewed_cups = {f"commons:{key}" for key in VISIBLE_COFFEE | EMPTY_OR_OPAQUE}
    if common.keys() != source.keys() or {k for k, v in source.items() if v["category"] == "Coffee cups"} != reviewed_cups:
        raise ValueError("Public cup review identities changed")
    sets = {
        "commons_visible_coffee": [common[f"commons:{key}"] for key in sorted(VISIBLE_COFFEE)],
        "commons_empty_or_opaque_cup": [common[f"commons:{key}"] for key in sorted(EMPTY_OR_OPAQUE)],
        "commons_other_food": [r for k, r in common.items() if k not in reviewed_cups],
        **{role: [r for r in rows if r["role"] == role] for role in ("development", "calibration", "lefood")},
    }
    metrics = {name: summaries(group) for name, group in sets.items()}
    reliable = sum(r["scene"] == "drink_only" for r in sets["commons_visible_coffee"])
    scored_flags = reliable + metrics["commons_other_food"]["drink_only"]
    metrics["commons_drink_precision_excluding_opaque"] = reliable / scored_flags if scored_flags else None
    metrics["commons_opaque_flags_unverified"] = metrics["commons_empty_or_opaque_cup"]["drink_only"]
    truth = {f"lefood:{k}": r for k, r in read(RICE_LABELS).items()}
    local_path = EXTERNAL / "predictions.json"
    if digest(local_path) != read(EXTERNAL / "prediction_lock.json")[local_path.name]:
        raise ValueError("LeFood baseline receipt changed")
    local = {r["photo"]: r for r in read(local_path) if r["role"] == "lefood_rice"}
    for arm in ("baseline", "guard"):
        masses = []
        error = []
        for row in sets["lefood"]:
            p = row["photo"]
            if local[p]["sha256"] != row["sha256"] or truth[p]["served_sha256"] != row["sha256"]:
                raise ValueError("Different served rice RGB")
            view = [] if arm == "guard" and row["scene"] == "drink_only" else local[p]["baseline"]
            grams = next((v["estimated_g"] for v in view if v["class_name"] == "dfood_000"), 0.)
            masses.append(grams)
            error.append(abs(grams - truth[p]["served_weight_g"]))
        metrics["lefood"][arm] = {"rice_reported": sum(g > 0 for g in masses), "mae_miss_as_zero_g": mean(error)}
    published_path = MARKET / "paired_photos.json"
    if digest(published_path) != read(MARKET / "score_lock.json")["sha256"][published_path.name]:
        raise ValueError("Historical market label receipt changed")
    published = {r["photo"]: r for r in read(published_path)}
    observed = {r["photo"]: r for r in rows if r["role"] == "market"}
    if len(published) != 22 or observed.keys() != published.keys():
        raise ValueError("Historical market comparison does not cover the frozen set")
    drinks = [r for p, r in observed.items() if published[p]["serving_unit"] == "mL"]
    other = [r for p, r in observed.items() if published[p]["serving_unit"] != "mL"]
    market = {"beverages": summaries(drinks), "food_or_mixed": summaries(other)}
    for arm in ("dfood_baseline", "dfood_rerank"):
        previous = [p for p, row in published.items() if row["energy"][arm] is not None]
        removed = [p for p in previous if observed[p]["scene"] == "drink_only"]
        market[arm] = {"prior_outputs": len(previous), "remaining": len(previous) - len(removed),
                       "removed_known_beverages": [published[p]["case"] for p in removed if published[p]["serving_unit"] == "mL"],
                       "removed_food_or_mixed": [published[p]["case"] for p in removed if published[p]["serving_unit"] != "mL"]}
    metrics["market"] = market
    write_new(out / "market_cases.json", [
        {"photo": p, "case": published[p]["case"], "serving_unit": published[p]["serving_unit"], "scene": observed[p]["scene"],
         "original_kcal": published[p]["energy"]["dfood_baseline"]} for p in sorted(published)
    ])
    write_new(out / "metrics.json", metrics)
    write_new(out / "score_lock.json", {p: digest(out / p) for p in ("prediction_lock.json", "market_cases.json", "metrics.json")})
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"plan": plan, "predict": predict, "score": score}[args.phase](args.output)
