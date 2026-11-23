"""Use a supplied net plate weight and confirmed dishes to account for a meal.

Measured entries are immutable. One remaining dish is determined by subtraction.
Statistical estimates for two or more remaining dishes require the validated
DFood-TJ menu model and matching input scope.
"""
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path

from .nutrition import MAX_GRAMS

MODEL_PATH = Path(__file__).resolve().parents[1] / "data/meal_allocation_prior.json"
SOURCE = "https://doi.org/10.57760/sciencedb.28012"
MAX_ITEMS = 12
MIN_RATIO, MAX_RATIO = .5, 1.8


def weight_ticks(value):
    if type(value) not in (int, float) or not 0 < value <= MAX_GRAMS:
        raise ValueError("实称净重须为大于零且不超过 5000 的数值")
    ticks = Decimal(str(value)) * 100
    if ticks != ticks.to_integral_value():
        raise ValueError("实称净重最多保留两位小数")
    return int(ticks)


def read_model(path=MODEL_PATH):
    """Load exported, non-identifying training statistics with their release scopes."""
    path = Path(path)
    if not path.is_file():
        return None
    model = json.loads(path.read_text())
    if not isinstance(model, dict) or model.get("version") != 1 or model.get("source") != SOURCE:
        raise ValueError("逐菜份量模型版本或来源无效")
    menu = MODEL_PATH.with_name("chinese_portion_menu.json")
    menu_bytes = menu.read_bytes()
    if sha256(menu_bytes).hexdigest() != model.get("menu_sha256"):
        raise ValueError("逐菜份量模型与营养菜单版本不匹配")
    foods = model.get("foods")
    catalog = {f"dfood_{row['id']:03d}" for row in json.loads(menu_bytes)["foods"]}
    if not isinstance(foods, dict) or not foods or not set(foods) <= catalog:
        raise ValueError("逐菜份量模型的菜品目录无效")
    scopes = model.get("scopes")
    arm = model.get("arm")
    if (not isinstance(scopes, list) or not scopes
            or not all(isinstance(c, str) and c in {"3/0","3/1","4/0","4/1","4/2"} for c in scopes)
            or not isinstance(arm, dict) or type(arm.get("context")) is not bool
            or type(arm.get("power")) is not int or arm["power"] not in {0, 1, 2}):
        raise ValueError("逐菜份量模型适用范围无效")
    def finite(value):
        return type(value) in (float, int) and -MAX_GRAMS <= value <= MAX_GRAMS
    for spec in foods.values():
        if (not isinstance(spec, dict) or not all(finite(spec.get(k)) for k in ("median","spread","intercept"))
                or min(spec["median"], spec["spread"]) <= 0 or not isinstance(spec.get("coefficients"), dict)
                or not set(spec["coefficients"]) <= set(foods)
                or not all(finite(v) for v in spec["coefficients"].values())
                or type(spec.get("meals")) is not int or spec["meals"] < 8
                or type(spec.get("people")) is not int or not 3 <= spec["people"] <= spec["meals"]):
            raise ValueError("逐菜份量模型的样本或参数无效")
    return model


def conditional_masses(foods, unknown, remaining, stats, arm):
    """Conditional locations and constrained residual allocation, before display rounding."""
    centers, weights = [], []
    for food in unknown:
        spec = stats[food]
        center = spec["median"]
        if arm["context"]:
            center = spec["intercept"] + sum(spec["coefficients"].get(other, 0.) for other in foods if other != food)
            center = max(.4 * spec["median"], min(2.5 * spec["median"], center))
        centers.append(center)
        weights.append(spec["spread"] ** arm["power"])
    if arm["power"] == 0:
        return [remaining * c / sum(centers) for c in centers]
    # Weighted least-squares projection onto positive weights summing to the residual.
    active = list(range(len(unknown)))
    masses = [0.] * len(unknown)
    while active:
        extra = remaining - sum(masses) - sum(centers[i] for i in active)
        weight_sum = sum(weights[i] for i in active)
        guesses = {i: centers[i] + extra * weights[i] / weight_sum for i in active}
        below = [i for i in active if guesses[i] < .01]
        if not below:
            for i in active:
                masses[i] = guesses[i]
            break
        for i in below:
            masses[i] = .01
        active = [i for i in active if i not in below]
    return masses


def rounded_ticks(values, total):
    raw = [max(1., x * 100) for x in values]
    floor = [math.floor(v) for v in raw]
    gap = total - sum(floor)
    if not 0 <= gap <= len(floor):
        raise ValueError("菜品份量不能与实称净重相加一致")
    for i in sorted(range(len(raw)), key=lambda j: (-(raw[j] - floor[j]), j))[:gap]:
        floor[i] += 1
    return floor


def allocate_meal(total_grams, items, *, complete, model=None):
    """Return suggestions without changing a dish, its input weight, or its calories.

    Each row supplies a unique id, class_name, and optional measured_grams.
    complete=True affirms these are all the foods included in the net total.
    expected field-level errors raise ValueError; valid unsupported menus abstain.
    """
    if complete is not True:
        raise ValueError("请确认已列出这个净重所包含的全部菜品")
    total = weight_ticks(total_grams)
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_ITEMS:
        raise ValueError("需完整列出 2 至 12 份菜品")
    foods, known, ids = [], {}, set()
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("每道菜需提供编号和已确认菜名")
        row_id, name = item.get("id"), item.get("class_name")
        if (not isinstance(row_id, str) or not row_id.strip() or row_id in ids
                or not isinstance(name, str) or not name.strip()):
            raise ValueError("菜品编号需唯一且每份菜名均须确认")
        ids.add(row_id)
        foods.append(name)
        if item.get("measured_grams") is not None:
            known[i] = weight_ticks(item["measured_grams"])
    missing = [i for i in range(len(items)) if i not in known]
    remaining = total - sum(known.values())
    if not missing or remaining < len(missing):
        raise ValueError("请保留至少一份待估菜品，整餐净重需大于已实称菜品合计")
    estimates = [remaining]
    method = "net_difference"
    if len(missing) > 1:
        def abstain(reason):
            return {"available": False, "reason": reason, "total_grams": total / 100, "items": []}
        if model is None:
            model = read_model()
        if not model:
            return abstain("当前没有通过核验的逐菜分配模型")
        if len(set(foods)) != len(foods):
            return abstain("按菜名的参考份量需要先合并同名菜品")
        stats = model["foods"]
        if any(name not in stats for name in foods):
            return abstain("这组菜品没有足够的实称中餐样本")
        if f"{len(items)}/{len(known)}" not in model["scopes"]:
            return abstain("这一餐的菜品数量或已称数量超出已验证范围")
        unknown = [foods[i] for i in missing]
        remainder_grams = remaining / 100
        ratio = remainder_grams / sum(stats[name]["median"] for name in unknown)
        if not MIN_RATIO <= ratio <= MAX_RATIO:
            return abstain("剩余净重超出已验证的分配范围")
        values = conditional_masses(foods, unknown, remainder_grams, stats, model["arm"])
        estimates = rounded_ticks(values, remaining)
        method = "conditional_menu"
    assigned = dict(zip(missing, estimates, strict=True))
    result = [
        {"id": item["id"], "class_name": foods[i],
         "grams": (known[i] if i in known else assigned[i]) / 100,
         "method": "weighed" if i in known else method}
        for i, item in enumerate(items)
    ]
    response = {"available": True, "reason": None, "method": method, "total_grams": total / 100,
                "items": result, "source": SOURCE if method == "conditional_menu" else None}
    if method == "conditional_menu":
        validation = model.get("validation", {})
        metrics = validation.get("by_weighed_count", {}).get(str(len(known)))
        if metrics:
            response["validation"] = {
                "participants": metrics.get("participants", validation["participants"]),
                "four_dish_meals": validation["four_dish_meals"],
                "covered_four_dish_meals": metrics.get("distinct_meals", validation["covered_four_dish_meals"]),
                "weighed_dishes": len(known),
                "mae_g": metrics["mae_g"], "p90_absolute_error_g": metrics["p90_absolute_error_g"],
            }
    return response
