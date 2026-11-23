"""Energy estimates based on a product label transcribed by the user."""

import re
import unicodedata
from decimal import Decimal

from .nutrition import MAX_GRAMS, _finite


def is_packaged_food(class_name):
    return isinstance(class_name, str) and re.fullmatch(r"label_[0-9a-f]{32}", class_name) is not None


def package_energy(class_name, label, grams):
    """Return the result and the label's unrounded kcal per 100 g density."""
    if not is_packaged_food(class_name) or not isinstance(label, dict):
        raise ValueError("请填写食品包装上的营养标签")
    grams = _finite(grams, "可食部分重量")
    if not 0 < grams <= MAX_GRAMS:
        raise ValueError("请输入大于0且不超过5000克的可食部分重量")
    name = label.get("name")
    if not isinstance(name, str):
        raise ValueError("请填写包装上的食品名称")
    name = name.strip()
    if not 1 <= len(name) <= 80 or any(unicodedata.category(char).startswith("C") for char in name):
        raise ValueError("食品名称需要 1 至 80 个可见字符")
    energy = _finite(label.get("energy"), "标签能量")
    basis_grams = _finite(label.get("basis_grams"), "标签对应的克数")
    unit = label.get("unit")
    if unit not in ("kcal", "kJ") or not 0 <= energy <= 209200 or not 0 < basis_grams <= MAX_GRAMS:
        raise ValueError("请核对标签能量、单位及对应的克数")
    package_grams = label.get("package_grams")
    if package_grams is not None:
        package_grams = _finite(package_grams, "包装净含量")
        if not 0 < package_grams <= MAX_GRAMS:
            raise ValueError("包装净含量需大于 0 克且不超过 5000 克")
    density = Decimal(str(energy)) * 100 / Decimal(str(basis_grams))
    if unit == "kJ":
        density /= Decimal("4.184")
    if density > 1000:
        raise ValueError("换算后超过 1000 千卡/100 克，请核对标签单位及对应的克数")
    portion = round(density * Decimal(str(grams)) / 100, 2)
    canonical = {"name": name, "energy": energy, "unit": unit,
                 "basis_grams": basis_grams, "package_grams": package_grams}
    return {
        "class_name": class_name, "name_zh": name, "grams": grams,
        "kcal_low": float(portion), "kcal_high": float(portion),
        "kcal_per_100g_low": float(density), "kcal_per_100g_high": float(density),
        "package_label": canonical, "range_kind": "user_package_label",
        "note": "按你录入的包装营养成分表换算。请核对食品、标签单位和实际食用量。",
        "mass_source": "user_input",
    }, density
