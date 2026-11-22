"""Extract household measures for the project's exact FDC foods from local API responses."""

import argparse
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/usda_food_portions"
OUTPUT = ROOT / "data/nutrition_sources/usda_portions.json"
ENDPOINT = "https://api.nal.usda.gov/fdc/v1/foods"
IDENTITY = ("fdcId", "description", "dataType", "publicationDate")
NAMES = {
    2708615: "薄底奶酪披萨（餐厅/快餐）", 2708617: "厚底奶酪披萨（餐厅/快餐）",
    2708626: "薄底蔬菜奶酪披萨（餐厅/快餐）", 2708641: "厚底意式香肠披萨（餐厅/快餐）",
    2706920: "普通汉堡（未注明做法）", 2706924: "麦当劳汉堡（调查参考）",
    2706922: "汉堡王汉堡（调查参考）", 2706925: "学校食堂汉堡",
    170698: "快餐植物油炸薯条", 168445: "烤热冷冻厚切薯条（预加盐）",
    2707060: "牛肉热狗（白面包）", 2707061: "牛肉热狗（麦面包）",
    2707064: "肉禽混合热狗（白面包）", 2707065: "肉禽混合热狗（麦面包）",
    2708951: "无肉炒饭", 2708953: "鸡肉炒饭", 2708954: "猪肉炒饭",
    2708955: "牛肉炒饭", 2708956: "虾仁炒饭", 2708705: "油煎炸馄饨、饺子或锅贴（复合参考）",
    2708972: "鸡蛋寿司", 2708961: "加州寿司卷", 2708971: "金枪鱼寿司",
    2708960: "牛油果寿司卷", 2708963: "三文鱼寿司卷",
    167575: "普通香草冰淇淋", 167572: "轻脂香草冰淇淋", 167573: "浓厚香草冰淇淋",
    167981: "法式香草软冰淇淋", 175039: "原味华夫饼（按配方制成）",
    167519: "微波加热原味华夫饼", 175048: "烤热原味华夫饼",
    2708825: "番茄肉酱奶酪意面（近似配方）", 2708839: "即热番茄肉酱意面（近似配方）",
}
PORTION_LABELS = {
    ("1 piece, small pizza", None): "小号披萨 1 片",
    ("1 piece, medium pizza", None): "中号披萨 1 片",
    ("1 piece, large pizza", None): "大号披萨 1 片",
    ("1 piece, extra-large pizza", None): "超大号披萨 1 片",
    ("1 hamburger", None): "汉堡 1 个", ("1 sandwich", None): "热狗三明治 1 个",
    ("serving small", 1): "小份 1 份", ("serving medium", 1): "中份 1 份",
    ("serving large", 1): "大份 1 份", ("strip", 10): "厚切薯条 10 条",
    ("1 cup", None): "量杯 1 杯", ("1 piece", None): "寿司 1 件",
    ("1 item, any size", None): "1 个（研究参考大小）",
    ("serving 1/2 cup", 1): "量杯 1/2 杯", ("cup", .5): "量杯 1/2 杯",
    ("cup (4 fl oz)", .5): "量杯 1/2 杯（4 液体盎司）",
    ('waffle, round (7" dia)', 1): "7 英寸圆形华夫饼 1 片",
    ('waffle, round (4"dia)', 1): "4 英寸圆形华夫饼 1 片",
    ('waffle, round (4" dia)', 1): "4 英寸圆形华夫饼 1 片",
    ('waffle, square (4" square)', 1): "4 英寸方形华夫饼 1 片",
}


def check_food(food, ref):
    food_id = food["fdcId"]
    publication_date = datetime.strptime(food["publicationDate"], "%m/%d/%Y").date().isoformat()
    if (food_id != ref["fdc_id"] or food["description"] != ref["description"]
            or food["dataType"] != ref["data_type"] or publication_date != ref["published_date"]):
        raise ValueError(f"FDC food identity changed: {food_id}")
    energy = [row for row in food["foodNutrients"] if row["nutrient"]["id"] == 1008
              and row["nutrient"]["unitName"].lower() == "kcal"]
    if len(energy) != 1 or energy[0]["amount"] != ref["kcal_per_100g"]:
        raise ValueError(f"FDC energy changed: {food_id}")
    return energy


def prepare(raw_paths, retrieved_date):
    values = json.loads((ROOT / "data/nutrition.json").read_text(encoding="utf-8"))["entries"]
    raw_by_id = {}
    response_digests = []
    for path in raw_paths:
        content = path.read_bytes()
        rows = json.loads(content)
        digest = sha256(content).hexdigest()
        identifiers = [row["fdcId"] for row in rows]
        if len(set(identifiers)) != len(identifiers) or set(raw_by_id).intersection(identifiers):
            raise ValueError("Duplicate FDC food detail records")
        raw_by_id.update((row["fdcId"], row) for row in rows)
        response_digests.append({"fdc_ids": identifiers, "sha256": digest})
    if raw_by_id.keys() != NAMES.keys():
        raise ValueError("FDC responses do not cover the 34 configured records")
    records = []
    for class_name, entry in values.items():
        for ref in entry["references"]:
            food_id = ref["fdc_id"]
            food = raw_by_id[food_id]
            energy = check_food(food, ref)
            selected = []
            labels = {}
            for portion in sorted(food["foodPortions"], key=lambda row: row["id"]):
                unit = portion.get("portionDescription") or portion.get("modifier")
                label = PORTION_LABELS.get((unit, portion.get("amount")))
                if label:
                    if not 0 < portion["gramWeight"] <= 5000 or portion["id"] in labels:
                        raise ValueError(f"Invalid FDC household measure: {food_id}")
                    labels[portion["id"]] = label
                    selected.append(portion)
            if not selected:
                raise ValueError(f"Household measure missing: {food_id}")
            records.append({"class_name": class_name, "name_zh": NAMES[food_id],
                            "food": {**{key: food[key] for key in IDENTITY}, "foodNutrients": energy,
                                     "foodPortions": selected}, "portion_labels_zh": labels})
    return {"schema_version": 1, "provider": "USDA FoodData Central", "retrieved_date": retrieved_date,
            "api_endpoint": ENDPOINT,
            "evidence_kind": "selected_record_field_excerpts",
            "extraction_note": "Food identity, energy and selected household portion fields are unchanged; Chinese labels are editorial translations.",
            "original_responses": response_digests, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieved-date", required=True, type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--check", action="store_true", help="Check the existing evidence without rewriting it")
    args = parser.parse_args()
    evidence = prepare(sorted(RAW.glob("foods_*.json")), args.retrieved_date)
    payload = json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        if args.output.read_text(encoding="utf-8") != payload:
            raise ValueError("Portable evidence differs from the local FDC responses")
    else:
        args.output.write_text(payload, encoding="utf-8")
    print(len(evidence["records"]), "foods", sum(len(row["food"]["foodPortions"]) for row in evidence["records"]), "measures")


if __name__ == "__main__":
    main()
