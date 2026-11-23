"""Convert sourced recipe ingredients to energy per gram of the cooked batch."""

from decimal import Decimal
import re
import unicodedata

from .nutrition import MAX_GRAMS, _finite, estimate_calories
from .packaged import is_packaged_food, package_energy


MAX_YIELD_GRAMS = 50_000


def is_recipe_food(class_name):
    return isinstance(class_name, str) and re.fullmatch(r"recipe_[0-9a-f]{32}", class_name) is not None


def recipe_energy(data, class_name, recipe, grams):
    """Return the portion estimate and the unrounded portion energy bounds."""
    if not is_recipe_food(class_name) or not isinstance(recipe, dict):
        raise ValueError("请填写自制菜配方")
    name = recipe.get("name")
    name = name.strip() if isinstance(name, str) else ""
    if not 1 <= len(name) <= 80 or any(unicodedata.category(char).startswith("C") for char in name):
        raise ValueError("配方名称需要 1 至 80 个可见字符")
    yield_grams = _finite(recipe.get("yield_grams"), "整锅成品可食净重")
    if not 0 < yield_grams <= MAX_YIELD_GRAMS:
        raise ValueError("整锅成品可食净重需大于 0 克且不超过 50000 克")
    quantity = _finite(grams, "食用重量")
    if not 0 < quantity <= MAX_GRAMS:
        raise ValueError("请输入大于0且不超过5000克的可食部分重量")
    if quantity > yield_grams:
        raise ValueError("食用重量不能超过整锅成品可食净重")
    ingredients = recipe.get("ingredients")
    if not isinstance(ingredients, list) or not 1 <= len(ingredients) <= 20:
        raise ValueError("配方需要 1 至 20 种有营养来源的食材")
    bounds = [Decimal(0), Decimal(0)]
    canonical, details, seen = [], [], set()
    for index, ingredient in enumerate(ingredients, 1):
        if not isinstance(ingredient, dict):
            raise ValueError(f"第 {index} 种食材的格式无效")
        food = ingredient.get("class_name")
        if not isinstance(food, str) or is_recipe_food(food):
            raise ValueError(f"请选择第 {index} 种食材的营养参考")
        if food in seen:
            raise ValueError("同一营养参考出现多次，请合并其食用克数")
        seen.add(food)
        portion = {"class_name": food}
        try:
            if is_packaged_food(food):
                estimate, density = package_energy(food, ingredient.get("package_label"), ingredient.get("grams"))
                low_density = high_density = density
                portion["package_label"] = estimate["package_label"]
            else:
                estimate = estimate_calories(data, food, ingredient.get("grams"))
                low_density = Decimal(str(estimate["kcal_per_100g_low"]))
                high_density = Decimal(str(estimate["kcal_per_100g_high"]))
        except ValueError as error:
            raise ValueError(f"第 {index} 种食材：{error}") from error
        fraction = Decimal(str(estimate["grams"])) / 100
        bounds[0] += low_density * fraction
        bounds[1] += high_density * fraction
        canonical.append({**portion, "grams": estimate["grams"]})
        details.append({key: estimate[key] for key in (
            "class_name", "name_zh", "grams", "kcal_low", "kcal_high", "kcal_per_100g_low",
            "kcal_per_100g_high", "sources", "references", "package_label") if key in estimate})

    batch = Decimal(str(yield_grams))
    densities = tuple(bound * 100 / batch for bound in bounds)
    if densities[1] > 1000:
        raise ValueError("配方超过 1000 千卡/100 克，请核对成品净重和食材克数")
    eaten = Decimal(str(quantity))
    portion_bounds = tuple(bound * eaten / batch for bound in bounds)
    sources = list(dict.fromkeys(url for item in details for url in item.get("sources", [])))
    return {
        "class_name": class_name, "name_zh": name, "grams": quantity,
        "kcal_low": float(round(portion_bounds[0], 2)),
        "kcal_high": float(round(portion_bounds[1], 2)),
        "kcal_per_100g_low": float(densities[0]),
        "kcal_per_100g_high": float(densities[1]),
        "recipe": {"name": name, "yield_grams": yield_grams, "ingredients": canonical},
        "recipe_batch_kcal_low": float(round(bounds[0], 2)),
        "recipe_batch_kcal_high": float(round(bounds[1], 2)),
        "recipe_ingredients": details,
        "sources": sources,
        "range_kind": "user_recipe_reference",
        "note": "根据食材营养参考和整锅成品净重折算，假设每份食材比例接近整锅。请计入实际加入并食用的油与酱料。",
        "mass_source": "user_input",
    }, portion_bounds
