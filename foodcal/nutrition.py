"""Portion-based estimates from explicitly sourced reference foods.

The bounds describe the listed recipes, not a statistical confidence interval
and not all possible foods in an image category. Images never determine grams.
"""

from datetime import datetime
from decimal import Decimal
import json
import math
from pathlib import Path
from urllib.parse import urlparse


MAX_GRAMS = 5000.0
CHINESE_MENU_PATH = Path(__file__).resolve().parents[1] / "data/chinese_portion_menu.json"
CFS_MENU_PATH = CHINESE_MENU_PATH.with_name("cfs_prepared_foods.json")
USDA_PORTIONS_PATH = CHINESE_MENU_PATH.with_name("nutrition_sources") / "usda_portions.json"
RECIPE_INGREDIENTS_PATH = CHINESE_MENU_PATH.with_name("recipe_ingredients.json")
CFS_SOURCE = "https://www.cfs.gov.hk/resources/Nutrient%20profiles_FRL.xlsx"
CFS_SERVING_SOURCE = "https://www.cfs.gov.hk/tc_chi/programme/programme_rafs/files/congee_rice_and_noodles_c.pdf"
CFS_DIM_SUM_SOURCE = "https://www.cfs.gov.hk/english/programme/programme_rafs/files/20070227_ra_dim_sum_pdf_full_e.pdf"
OBSERVED_SAMPLE_RANGE = "observed_sample_range"

# Published records with the same dish and preparation. Some search aliases
# describe only an ingredient or a brand, so they cannot establish a recipe match.
COMPARABLE_RECIPES = (
    ("dfood_011", "cfs_f38ec9030ed9"),  # 回锅肉
    ("dfood_040", "omni_recipe_25"),  # 西红柿炒鸡蛋
    ("dfood_073", "cfs_167d5997ba8e"),  # 豉汁蒸排骨
    ("dfood_159", "cfs_7212a2c9511a"),  # 春卷
    ("cfs_46c61010c721", "omni_recipe_1"),  # 麻婆豆腐
    ("cfs_regional_d6e55974cb9c", "cfs_regional_d8962d0a7fa0"),  # 菠萝包
    ("cfs_regional_dbf5cb4c33be", "cfs_regional_4b3311819db5"),  # 鸡尾包
    ("gyoza", "cfs_689a07589d98"),  # USDA fried dumpling proxy and CFS pan-fried gyoza
)


def _finite(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(description + "必须为有限数值")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(description + "必须为有限数值") from error
    if not math.isfinite(number):
        raise ValueError(description + "必须为有限数值")
    return number


def _validate_entry(entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("name_zh"), str):
        raise ValueError("营养条目缺少名称")
    if entry.get("status") not in ("verified_reference", "pending"):
        raise ValueError("营养来源状态无效")
    if entry["status"] == "pending":
        if any(entry.get(key) is not None for key in ("kcal_per_100g_low", "kcal_per_100g_high")):
            raise ValueError("待核验条目不能提供已确认热量值")
        return
    low = _finite(entry.get("kcal_per_100g_low"), "每100克参考值")
    high = _finite(entry.get("kcal_per_100g_high"), "每100克参考值")
    if not 0 < low <= high <= 1000:
        raise ValueError("每100克热量参考范围无效")
    sources = entry.get("source_urls")
    if not isinstance(sources, list) or not sources or any(
        not isinstance(url, str) or urlparse(url).scheme != "https" or not urlparse(url).netloc
        for url in sources
    ):
        raise ValueError("已核验营养条目需要可追溯来源链接")
    references = entry.get("references")
    if not isinstance(references, list) or not references:
        raise ValueError("已核验营养条目需要具体参考食物")
    values = []
    for reference in references:
        if (not isinstance(reference, dict) or not isinstance(reference.get("description"), str)
                or not reference["description"].strip() or reference.get("url") not in sources):
            raise ValueError("参考食物缺少说明或来源")
        values.append(_finite(reference.get("kcal_per_100g"), "参考食物热量"))
    if not math.isclose(low, min(values), abs_tol=1e-9) or not math.isclose(high, max(values), abs_tol=1e-9):
        raise ValueError("热量范围与实际参考食物数值不一致")
    if "range_kind" in entry and (
        entry["range_kind"] != OBSERVED_SAMPLE_RANGE or len(references) != 2
        or references[0]["url"] != references[1]["url"]
    ):
        raise ValueError("样本范围需要同一来源的上下界")


def load_nutrition(path):
    """Load and validate the local source table; never fetch data at runtime."""
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if (not isinstance(data, dict) or data.get("schema_version") != 1
            or data.get("unit") != "kcal_per_100g" or not isinstance(data.get("entries"), dict)):
        raise ValueError("营养数据格式或单位不正确")
    for name, entry in data["entries"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("营养条目类别名无效")
        _validate_entry(entry)
    return data


def chinese_reference_entries(path=CHINESE_MENU_PATH):
    """Make published per-100 g menu references available after an explicit food choice."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data["unit"] != "kcal_per_100g" or data["column"] != "Energy mass density (kcal/g)"
            or data["source"] != "https://doi.org/10.57760/sciencedb.28012"):
        raise ValueError("中餐营养单位或出处无效")
    entries = {}
    for food in data["foods"]:
        code, name, value = food["id"], food["name"], food["kcal_per_100g"]
        if type(code) is not int or code < 0 or not isinstance(name, str) or not name.strip():
            raise ValueError("中餐营养条目编号或名称无效")
        key = f"dfood_{code:03d}"
        if key in entries:
            raise ValueError("中餐营养条目编号重复")
        entry = {"name_zh": name, "status": "verified_reference", "kcal_per_100g_low": value,
                 "category": "家常菜与主食", "source_label": "DFood-TJ 实称研究",
                 "kcal_per_100g_high": value, "source_urls": [data["source"]],
                 "references": [{"description": f"DFood-TJ V3 · {name}（Food ID {code}，每100克 {value:g} 千卡）",
                                  "kcal_per_100g": value, "url": data["source"]}],
                 "note": "采用 DFood-TJ 发布的该菜品参考配方，按你输入的可食重量计算。实际油量、配料和做法会影响热量。"}
        _validate_entry(entry)
        entries[key] = entry
    return entries


def prepared_food_entries(existing, path=CFS_MENU_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["source"] != CFS_SOURCE or data["unit"] != "kcal_per_100g" or data["serving_source"] != CFS_SERVING_SOURCE:
        raise ValueError("香港食物安全中心营养资料来源或单位无效")
    existing_names = {entry["name_zh"] for entry in existing.values()}
    entries = {}
    for food in data["foods"]:
        code, name = food["id"], food["name"]
        if not code.startswith("cfs_") or code in entries or not name.strip():
            raise ValueError("香港即食菜品名称或编号无效")
        value = _finite(food["kcal_per_100g"], "每100克热量")
        entry = {"name_zh": name + "（香港参考）" if name in existing_names else name,
                 "status": "verified_reference", "kcal_per_100g_low": value, "kcal_per_100g_high": value,
                 "category": food["category"], "source_label": "香港食物安全中心",
                 "search_names": [food[key] for key in ("name_en", "name_zh_hant") if food.get(key)],
                 "source_urls": [CFS_SOURCE],
                 "references": [{"description": f"香港食物安全中心 · {name}（每100克 {value:g} 千卡）",
                                 "kcal_per_100g": value, "url": CFS_SOURCE}],
                 "note": "按香港食物安全中心该菜品的参考做法和你输入的可食重量计算。请核对烹调方式及是否连汤。"}
        _validate_entry(entry)
        if "serving_grams" in food:
            grams = _finite(food["serving_grams"], "一份参考重量")
            if not 0 < grams <= MAX_GRAMS:
                raise ValueError("一份参考重量无效")
            entry["serving"] = {"grams": grams, "source": CFS_SERVING_SOURCE}
        if "piece_reference" in food:
            piece = food["piece_reference"]
            per100 = _finite(piece["study_kcal_per_100g"], "研究每100克能量")
            each = _finite(piece["kcal_per_unit"], "研究每件能量")
            if (data.get("piece_source") != CFS_DIM_SUM_SOURCE or piece["unit"] not in ("个","条")
                    or not 0 < per100 <= 1000 or not 0 < each <= 1000 or "serving" in entry):
                raise ValueError("点心单位份量原始值或来源无效")
            entry["serving"] = {"grams":100*each/per100, "unit":piece["unit"], "method":"energy_ratio",
                                "source":CFS_DIM_SUM_SOURCE}
        entries[code] = entry
    return entries


def chinese_menu_entries():
    """Return separately sourced entries for the same explicit food-choice workflow."""
    entries = chinese_reference_entries()
    entries.update(prepared_food_entries(entries))
    names = {entry["name_zh"] for entry in entries.values()}
    bundles = (("cfs_regional_foods.json", "cfs_regional_", "杯"),
               ("taiwan_brand_foods.json", "tw_brand_", "个"),
               ("omnifood_recipe_foods.json", "omni_recipe_", None),
               ("usda_chinese_foods.json", "usda_chinese_", None))
    for filename, prefix, unit in bundles:
        regional = load_nutrition(CHINESE_MENU_PATH.with_name(filename))["entries"]
        for code, entry in regional.items():
            name = entry["name_zh"]
            if (not code.startswith(prefix) or code in entries or name in names
                    or entry["status"] != "verified_reference"):
                raise ValueError(f"地方菜营养条目重复或无有效出处：{name}")
            if "serving" in entry:
                serving = entry["serving"]
                if (unit is None or not 0 < _finite(serving["grams"], "参考重量") <= MAX_GRAMS
                        or serving["unit"] != unit or serving["source"] not in entry["source_urls"]):
                    raise ValueError(f"份量或来源无效：{name}")
            entries[code] = entry
            names.add(name)
    return entries


def usda_reference_entries(entries, path=USDA_PORTIONS_PATH):
    """Expose serving options only for identity-matched USDA records in the active table."""
    if not entries:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if data["schema_version"] != 1 or data["provider"] != "USDA FoodData Central":
        raise ValueError("USDA 份量资料格式或出处无效")
    variants = {}
    for record in data["records"]:
        base_class = record["class_name"]
        base = entries.get(base_class, {})
        food = record["food"]
        fdc_id = food["fdcId"]
        reference = next((ref for ref in base.get("references", []) if ref.get("fdc_id") == fdc_id), None)
        if base.get("status") != "verified_reference" or reference is None:
            continue
        energy, = food["foodNutrients"]
        url = f"https://fdc.nal.usda.gov/food-details/{fdc_id}/nutrients"
        date = datetime.strptime(food["publicationDate"], "%m/%d/%Y").date().isoformat()
        if (reference["description"] != food["description"] or reference.get("data_type") != food["dataType"]
                or reference.get("published_date") != date or reference["url"] != url
                or reference["kcal_per_100g"] != energy["amount"] or energy["nutrient"]["id"] != 1008
                or energy["nutrient"]["unitName"].lower() != "kcal"):
            continue
        servings = []
        labels = record["portion_labels_zh"]
        for portion in food["foodPortions"]:
            portion_id = str(portion["id"])
            grams = _finite(portion["gramWeight"], "USDA 参考重量")
            description = portion.get("portionDescription") or portion.get("modifier")
            if not 0 < grams <= MAX_GRAMS or not labels.get(portion_id) or not description:
                raise ValueError("USDA 参考份量无效")
            servings.append({"id": portion_id, "grams": grams, "label": labels[portion_id],
                             "source_description": description, "source": url})
        if not servings or len(servings) != len({item["id"] for item in servings}):
            raise ValueError("USDA 参考份量缺失或编号重复")
        name = record["name_zh"]
        value = reference["kcal_per_100g"]
        key = f"fdc_{fdc_id}"
        if key in variants:
            raise ValueError("USDA 参考菜品编号重复")
        entry = {"name_zh": name, "status": "verified_reference", "base_class_name": base_class,
                 "fdc_id": fdc_id, "kcal_per_100g_low": value, "kcal_per_100g_high": value,
                 "source_label": "USDA FoodData Central", "source_urls": [url],
                 "references": [reference], "servings": servings,
                 "note": "按选定的 USDA 参考配方和你确认的可食克数计算。实际做法和份量可能不同。"}
        _validate_entry(entry)
        variants[key] = entry
    return variants


def estimate_calories(data, class_name, grams):
    """Scale sourced kcal/100g by an explicitly supplied edible-portion mass."""
    quantity = _finite(grams, "克数")
    if not 0 < quantity <= MAX_GRAMS:
        raise ValueError("请输入大于0且不超过5000克的可食部分重量")
    if not isinstance(data, dict) or data.get("unit") != "kcal_per_100g":
        raise ValueError("营养数据单位不正确")
    entries = data.get("entries")
    if not isinstance(entries, dict) or not isinstance(class_name, str) or class_name not in entries:
        raise ValueError("该菜品没有可用营养条目")
    entry = entries[class_name]
    _validate_entry(entry)
    if entry["status"] != "verified_reference":
        raise ValueError("该菜品的营养来源尚待核验，暂不计算热量")
    low = entry["kcal_per_100g_low"]
    high = entry["kcal_per_100g_high"]
    portion = Decimal(str(quantity)) / 100
    references = [{key: reference[key] for key in ("description", "kcal_per_100g", "url")}
                  for reference in entry["references"]]
    range_kind = entry.get("range_kind", "listed_reference_foods" if len(references) > 1 else "single_reference_food")
    return {
        "class_name": class_name,
        "name_zh": entry["name_zh"],
        "grams": quantity,
        "kcal_low": float(round(Decimal(str(low)) * portion, 2)),
        "kcal_high": float(round(Decimal(str(high)) * portion, 2)),
        "kcal_per_100g_low": low,
        "kcal_per_100g_high": high,
        "sources": list(entry["source_urls"]),
        "references": references,
        "reference_foods": [reference["description"] for reference in references],
        "reference_count": len(references),
        "range_kind": range_kind,
        "note": entry.get("note", "按参考配方与输入克数估算；配方、油量及份量误差会影响结果。"),
        "mass_source": "user_input",
    }


def single_dish_summary(result, entries=None):
    """Keep the chosen recipe estimate and compare verified recipes at equal mass."""
    low, high = result["kcal_low"], result["kcal_high"]
    point = (Decimal(str(low)) + Decimal(str(high))) / 2
    summary = {**result, "estimated_kcal": float(round(point, 2)), "kcal_reference_range": None}
    basis = result["range_kind"]
    references = result.get("references", [])
    if low == high and entries is not None:
        selected = result["class_name"]
        base = entries[selected].get("base_class_name", selected)
        group = next((group for group in COMPARABLE_RECIPES if base in group), (base,))
        if selected == base and len(group) == 1:
            return summary
        # The selected USDA household measure fixes the mass. Other listed
        # recipes are evaluated at that same mass, regardless of their own serving sizes.
        references = [
            {key: reference[key] for key in ("description", "kcal_per_100g", "url")}
            for food_id in group if entries.get(food_id, {}).get("status") == "verified_reference"
            for reference in entries[food_id]["references"]
        ]
        if not references:
            return summary
        portion = Decimal(str(result["grams"])) / 100
        energies = [round(Decimal(str(ref["kcal_per_100g"])) * portion, 2) for ref in references]
        low, high = float(min(energies)), float(max(energies))
        basis = "same_dish_recipes"
    if low < high:
        summary["kcal_reference_range"] = {"low": low, "high": high, "basis": basis, "references": references}
    return summary
