"""Evaluate a conservative semantic drink/standalone cup warning for DFood."""

import argparse
from pathlib import Path
from statistics import mean

from benchmark_dfood_plate_domain import REGIONAL, RICE, RICE_LABELS, verify_sources
from prepare_named_rgb_mass import ROOT, digest, read, write_new


RUNS = ROOT / "runs"
OUT = RUNS / "dfood_beverage_margin_v1"
TRAIN = RUNS / "named_rgb_grams_v1/dfood/train.json"
DFOOD = RUNS / "dfood_dish_reporting_v1/evaluation"
EXTERNAL = RUNS / "dfood_plate_domain_v1/external"
MARKET = RUNS / "dfood_local_rerank_v1/commercial_shadow"
MARKET_IMAGES = RUNS / "commercial_nutrients_2024_v1/images_only.json"
CLIP = ROOT / "models/chinese-clip-vit-base-patch16"

TEMPLATES = ("照片里主要是{}。", "这是一张{}的照片。", "桌上放着{}。")
DRINK_OR_CUP = (
    "一杯咖啡", "拿铁咖啡", "一杯茶", "珍珠奶茶", "一杯果汁", "一杯饮用水",
    "一瓶啤酒", "一罐汽水", "一杯饮料", "没有食物的咖啡杯", "单独一个外带咖啡纸杯",
)
FOOD = (
    "一盘中式饭菜", "一份中餐混合餐盘", "一碗白米饭", "一盘白米饭", "一团白米饭",
    "一碗汤", "一碗粥", "一碗面条", "一碗盒装泡面", "一份肉菜", "一盘炒蔬菜",
    "一盘豆腐", "一个水煮鸡蛋", "一份面包", "一块蛋糕", "薯片和小吃",
    "一份汉堡包", "一盘披萨", "一份寿司", "一份冰淇淋", "一盘熟食",
    "一份食物和旁边一杯饮料",
)

# Full-frame visual review of the 12 public support/development coffee-cup
# photos before inference. Empty/opaque standalone cups count as positives.
FIT_CUP_OR_DRINK = {124535094, 124535095, 133738869, 138713063, 119884066, 143180378, 179664658}
FIT_FOOD_WITH_CUP = {138712940, 153147609, 170532245, 146219864}
AMBIGUOUS = {115162347}


def regional_rows():
    verify_sources()
    rows = read(REGIONAL)
    scopes = [{r["artist_group"] for r in rows if r["split"] in split}
              for split in ({"support", "development"}, {"prospective"})]
    if scopes[0] & scopes[1]:
        raise ValueError("Regional photographer or uploader appears on both sides")
    reviewed = {r["page"] for r in rows if r["split"] != "prospective" and r["category"] == "Coffee cups"}
    if reviewed != FIT_CUP_OR_DRINK | FIT_FOOD_WITH_CUP | AMBIGUOUS:
        raise ValueError("Public development cup review membership changed")
    return rows


def regional_input(row, role):
    return {"role": role, "photo": f"commons:{row['page']}", "path": row["path"],
            "sha256": row["sha256"], "group": row["artist_group"]}


def full_train():
    rows = [{"role": "fit_dfood", "photo": r["photo"], "path": r["path"], "sha256": r["image_sha256"],
             "group": r["group"]} for r in read(TRAIN)]
    if len(rows) != 418 or len({r["group"] for r in rows}) != 55:
        raise ValueError("DFood fitting plates changed")
    for r in regional_rows():
        if r["split"] != "prospective" and r["page"] not in AMBIGUOUS:
            role = "fit_cup" if r["page"] in FIT_CUP_OR_DRINK else "fit_food"
            rows.append(regional_input(r, role))
    return rows


def full_evaluation():
    source = DFOOD / "predictions.json"
    if digest(source) != read(DFOOD / "prediction_lock.json")["predictions_sha256"]:
        raise ValueError("Historical DFood source lock changed")
    rows = [{"role": r["role"], "photo": r["photo"], "path": r["image_path"], "sha256": r["image_sha256"],
             "group": r["person"]} for r in read(source)]
    rows.extend(regional_input(r, "commons") for r in regional_rows() if r["split"] == "prospective")
    rows.extend({"role": "lefood", "photo": f"lefood:{key}", "path": r["served"]["image_path"],
                 "sha256": r["served"]["image_sha256"], "group": r["physical_pair_group"]}
                for key, r in sorted(read(RICE).items()))
    rows.extend({"role": "market", "photo": r["photo"], "path": r["path"], "sha256": r["sha256"],
                 "group": r["photo"]} for r in read(MARKET_IMAGES))
    return rows


def evaluate_margins(rows):
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as vision
    from transformers import BertTokenizerFast, ChineseCLIPModel

    from foodcal.chinese_portions import CLIP_SHA

    if digest(CLIP / "pytorch_model.bin") != CLIP_SHA:
        raise ValueError("Installed ChineseCLIP differs from the audited release")
    torch.set_num_threads(4)
    model = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).eval()
    tokenizer = BertTokenizerFast(vocab_file=str(CLIP / "vocab.txt"))
    names = DRINK_OR_CUP + FOOD
    split = len(DRINK_OR_CUP)
    result = []
    with torch.inference_mode():
        text = []
        for template in TEMPLATES:
            tokens = tokenizer([template.format(n) for n in names], return_tensors="pt", padding=True)
            last = model.text_model(**tokens).last_hidden_state
            text.append(F.normalize(model.text_projection(last[:, 0]), dim=-1))
        text = F.normalize(torch.stack(text).mean(0), dim=-1)
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            images = []
            for row in batch:
                path = ROOT / row["path"]
                if digest(path) != row["sha256"]:
                    raise ValueError(f"Input image changed: {row['photo']}")
                with Image.open(path) as raw:
                    crop = ImageOps.exif_transpose(raw).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
                images.append(vision.normalize(vision.to_tensor(crop), [.48145466, .4578275, .40821073],
                                               [.26862954, .26130258, .27577711]))
            encoded = model.vision_model(pixel_values=torch.stack(images)).pooler_output
            values = (F.normalize(model.visual_projection(encoded), dim=-1) @ text.T).numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite image/text similarity")
            for row, value in zip(batch, values, strict=True):
                a = int(np.argmax(value[:split]))
                b = split + int(np.argmax(value[split:]))
                result.append({**row, "margin": float(value[a]) - float(value[b]),
                               "drink_prompt": names[a], "food_prompt": names[b]})
            if start % 112 == 0 or start + 16 >= len(rows):
                print(f"ChineseCLIP scored {len(result)}/{len(rows)} plates", flush=True)
    return result


def fit(out):
    rows = full_train()
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "protocol.json", {
        "scope": "Closed Chinese menu drink-or-cup-only diagnostic. Mixed food and drink is protected.",
        "fit": "One fixed ChineseCLIP prompt bank, no fitted visual/text weights. Threshold is the greater of zero and "
               "the maximum food margin in the existing 418 DFood training meals and group-disjoint Commons "
               "support/development food photographs. Suppress only if strictly greater than this threshold.",
        "holdout": "89/69 historical DFood plates for in-domain false positives; 104 held Commons photos for scene-level "
                   "drink-or-cup-only and food controls; 78 LeFood white-rice source pairs, served photo only; "
                   "22 publisher figure crops as external diagnostic only. No held predictions or cases affect threshold.",
        "prompts": {"templates": TEMPLATES, "drink_cup": DRINK_OR_CUP, "food": FOOD},
        "coffee_visual_audit": {"cup_or_drink_only": sorted(FIT_CUP_OR_DRINK), "mixed_protected": sorted(FIT_FOOD_WITH_CUP),
                                "unclear_excluded": sorted(AMBIGUOUS)},
        "code_sha256": digest(Path(__file__)), "train_sha256": digest(TRAIN), "regional_sha256": digest(REGIONAL),
        "clip": {p.name: digest(p) for p in sorted(CLIP.iterdir()) if p.is_file()},
    })
    scores = evaluate_margins(rows)
    negatives = [r for r in scores if r["role"] != "fit_cup"]
    positives = [r for r in scores if r["role"] == "fit_cup"]
    threshold = max(0., max(r["margin"] for r in negatives))
    write_new(out / "training_scores.json", scores)
    write_new(out / "selection.json", {
        "threshold": threshold, "positive_n": len(positives), "positive_trigger": sum(r["margin"] > threshold for r in positives),
        "food_n": len(negatives), "food_trigger": 0,
        "protocol_sha256": digest(out / "protocol.json"), "training_scores_sha256": digest(out / "training_scores.json"),
    })
    print("FROZEN SEMANTIC THRESHOLD", read(out / "selection.json"), flush=True)


def predict(out):
    selection = read(out / "selection.json")
    protocol = read(out / "protocol.json")
    if (digest(Path(__file__)) != protocol["code_sha256"] or
            digest(out / "protocol.json") != selection["protocol_sha256"] or
            digest(out / "training_scores.json") != selection["training_scores_sha256"]):
        raise ValueError("Locked threshold artifacts changed")
    tuning = read(out / "training_scores.json")
    test = full_evaluation()
    if {r["sha256"] for r in test} & {r["sha256"] for r in tuning}:
        raise ValueError("Photograph crosses threshold tuning and evaluation")
    scores = evaluate_margins(test)
    predictions = [{**r, "flag_drink_or_cup": r["margin"] > selection["threshold"]} for r in scores]
    write_new(out / "predictions.json", predictions)
    write_new(out / "prediction_lock.json", {
        "selection_sha256": digest(out / "selection.json"), "predictions_sha256": digest(out / "predictions.json"),
    })


def confusion(rows, positives):
    triggered = {r["photo"] for r in rows if r["flag_drink_or_cup"]}
    positive_n = len(positives)
    hits = len(triggered & positives)
    return {"photos": len(rows), "positive_n": positive_n, "positive_flagged": hits,
            "food_n": len(rows) - positive_n, "food_flagged": len(triggered - positives),
            "precision": hits / len(triggered) if triggered else None,
            "recall": hits / positive_n if positive_n else None, "flagged": sorted(triggered)}


def score(out):
    lock = read(out / "prediction_lock.json")
    if (digest(out / "selection.json") != lock["selection_sha256"] or
            digest(out / "predictions.json") != lock["predictions_sha256"]):
        raise ValueError("Invalid frozen prediction lock")
    rows = read(out / "predictions.json")
    common = [r for r in rows if r["role"] == "commons"]
    regional = {f"commons:{r['page']}": r for r in regional_rows() if r["split"] == "prospective"}
    cups = {code for code, r in regional.items() if r["category"] == "Coffee cups"}
    if {r["photo"] for r in common} != regional.keys() or len(cups) != 7:
        raise ValueError("Frozen Commons denominator changed")
    result = {"commons": confusion(common, cups)}
    for role, count in (("development", 89), ("calibration", 69)):
        cohort = [r for r in rows if r["role"] == role]
        if len(cohort) != count:
            raise ValueError("Historical DFood denominator changed")
        result[role] = confusion(cohort, set())

    rice = [r for r in rows if r["role"] == "lefood"]
    rice_truth = {f"lefood:{key}": row for key, row in read(RICE_LABELS).items()}
    baseline_path = EXTERNAL / "predictions.json"
    if digest(baseline_path) != read(EXTERNAL / "prediction_lock.json")[baseline_path.name]:
        raise ValueError("Historical rice baselines changed")
    baseline = {r["photo"]: r for r in read(baseline_path) if r["role"] == "lefood_rice"}
    if len(rice) != 78 or {r["photo"] for r in rice} != baseline.keys() or baseline.keys() != rice_truth.keys():
        raise ValueError("LeFood denominator changed")
    rice_result = confusion(rice, set())
    for method in ("baseline", "semantic_guard"):
        num = 0
        errors = []
        for row in rice:
            photo = row["photo"]
            if row["sha256"] != rice_truth[photo]["served_sha256"] or row["sha256"] != baseline[photo]["sha256"]:
                raise ValueError("LeFood baseline and reference image differ")
            menu = baseline[photo]["baseline"]
            mass = next((v["estimated_g"] for v in menu if v["class_name"] == "dfood_000"), 0.)
            if method == "semantic_guard" and row["flag_drink_or_cup"]:
                mass = 0.
            num += mass > 0
            errors.append(abs(mass - rice_truth[photo]["served_weight_g"]))
        rice_result[method] = {"rice_hits": num, "mae_including_missed_g": mean(errors)}
    result["lefood"] = rice_result

    market_path = MARKET / "paired_photos.json"
    if digest(market_path) != read(MARKET / "score_lock.json")["sha256"][market_path.name]:
        raise ValueError("Published comparator receipt changed")
    market_truth = {r["photo"]: r for r in read(market_path)}
    market_rows = [r for r in rows if r["role"] == "market"]
    drinks = {key for key, value in market_truth.items() if value["serving_unit"] == "mL"}
    if {r["photo"] for r in market_rows} != market_truth.keys() or len(drinks) != 6:
        raise ValueError("Commercial diagnostic denominator changed")
    paired = confusion(market_rows, drinks)
    for arm in ("dfood_baseline", "dfood_rerank"):
        available = [r for r in market_rows if market_truth[r["photo"]]["energy"][arm] is not None]
        removed = [r for r in available if r["flag_drink_or_cup"]]
        paired[arm] = {"photo_output_baseline": len(available), "photo_output_after_guard": len(available) - len(removed),
                       "removed": [
                           {"case": market_truth[r["photo"]]["case"], "local_kcal": market_truth[r["photo"]]["energy"][arm]}
                           for r in removed]}
    result["market"] = paired
    result["limitations"] = ("Food false positives mean a food image flagged for drink/cup, not a clinical metric. "
                             "Cup tags include opaque or empty cups. Market IDs serve only as a historical check; "
                             "a missing output is abstention, not zero kcal or evidence of improved absolute kcal accuracy.")
    write_new(out / "metrics.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"fit": fit, "predict": predict, "score": score}[args.phase](args.output)
