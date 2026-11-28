"""Associate independent dish and mass predictions without renaming food.

Exact reviewed aliases and IoU >= .5 are fixed before web acceptance. No
substring/ingredient matching, area allocation, or per-name default grams.
"""
import math
import unicodedata

MIN_MATCH_IOU = .5

# These FPB labels can offer one specific preparation as a reference.
# The user still chooses whether that preparation matches what they ate.
FPB_PREPARATION_REFERENCES = {
    "almond": "ingredient_fdc_170567",
    "butter": "ingredient_cfs_butter",
    "croissant": "ingredient_cfs_croissant",
    "dried_apricot": "ingredient_fdc_173941",
    "honey": "ingredient_fdc_169640",
    "ketchup": "ingredient_fdc_168556",
    "raisins": "ingredient_fdc_168165",
    "walnut": "ingredient_fdc_170187",
}

# Only translations with a clear common meaning. Other FPB classes remain
# unavailable; a broad class such as chicken cannot stand for 宫保鸡丁.
ALIASES = {
    "rice": ("米饭", "白米饭", "白饭"),
    "rice_porridge": ("白粥", "大米粥", "米粥"),
    "dapanji": ("大盘鸡", "新疆大盘鸡"),
    "fried_dumplings": ("煎饺", "锅贴", "煎饺子"),
    "udon": ("乌冬面", "乌冬"),
    "meatball": ("肉丸", "肉丸子"),
    "bread": ("面包",), "sandwich": ("三明治",),
    "buckwheat": ("荞麦饭", "荞麦"), "beef_cutlet": ("牛肉饼",),
    "green_tea": ("绿茶",), "black_tea": ("红茶",),
    "egg": ("鸡蛋",), "broccoli": ("西兰花",),
    "french_fries": ("薯条",), "mashed_potato": ("土豆泥",),
    "pizza": ("披萨", "比萨"), "burger": ("汉堡", "汉堡包"),
    "croissant": ("可颂", "牛角包"), "icecream": ("冰淇淋", "冰激凌"),
    "salmon": ("三文鱼",), "spinach": ("菠菜",),
    "sausage": ("香肠",), "walnut": ("核桃",), "almond": ("杏仁",),
    "pistachio": ("开心果",), "raisins": ("葡萄干",),
    "pop_corn": ("爆米花",), "chocolate": ("巧克力",),
    "cheesecake": ("芝士蛋糕", "奶酪蛋糕"), "tiramisu": ("提拉米苏",),
}


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def valid_box(value):
    return (isinstance(value, list) and len(value) == 4
            and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in value)
            and value[0] < value[2] and value[1] < value[3])


def associate_masses(foods, result):
    """One-to-one matching: reject ambiguous competing boxes on either side."""
    rows = result.get("regions") if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) > 300:
        raise RuntimeError("逐菜重量模型返回无效区域")
    for row in rows:
        if (not isinstance(row, dict) or not valid_box(row.get("bbox"))
                or not isinstance(row.get("source_class"), str)
                or type(row.get("score")) not in (int, float) or not 0 <= row["score"] <= 1):
            raise RuntimeError("逐菜重量模型返回无效区域")
        grams = row.get("grams_estimate")
        if grams is not None and (type(grams) not in (int, float) or not math.isfinite(grams) or grams <= 0):
            raise RuntimeError("逐菜重量模型返回无效克数")
    candidates = []
    for i, food in enumerate(foods):
        name = unicodedata.normalize("NFKC", food["name_zh"]).strip()
        for j, row in enumerate(rows):
            if name not in ALIASES.get(row["source_class"], ()):
                continue
            iou = box_iou(food["bbox"], row["bbox"])
            if iou >= MIN_MATCH_IOU:
                candidates.append((i, j, iou))
    output = [None] * len(foods)
    for i, j, iou in candidates:
        if sum(a == i for a, _, _ in candidates) != 1 or sum(b == j for _, b, _ in candidates) != 1:
            continue
        row = rows[j]
        if row.get("grams_estimate") is None:
            continue
        note = "菜名与位置同时匹配的逐项模型估计，未经中餐称重验证；请按实际称重核对。"
        if row["source_class"] == "rice":
            note = "在 DFood-TJ 的 47 份实称米饭校准餐中，模型仅给出 1 次提示，该次低估约 70 克。请按本餐称重核对。"
        output[i] = {"grams_estimate": row["grams_estimate"],
                     "mass_source": "pretrained_instance_regression", "target_scope": "food_instance",
                     "model_id": "FPB-YOLOv12-S", "source_class": row["source_class"],
                     "source_bbox": row["bbox"], "source_score": row["score"], "match_iou": iou,
                     "note": note}
    return output
