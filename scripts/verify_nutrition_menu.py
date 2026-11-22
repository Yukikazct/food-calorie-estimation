"""Rebuild the supplemental menus from pinned raw files and audit the runtime estimates."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from foodcal.nutrition import chinese_menu_entries, estimate_calories, load_nutrition
from prepare_cfs_menu import prepare as prepare_cfs
from prepare_cfs_regional_menu import prepare as prepare_cfs_regional
from prepare_chinese_portions import ROOT, food_table, menu_data
from prepare_omnifood_recipe_foods import build as build_omnifood
from prepare_taiwan_brand_menu import prepare as prepare_brand


DATA = ROOT / "data"
GRAMS = (73.25, 100, 250, 5000)


def verify_supplements():
    published = json.loads((DATA / "chinese_portion_menu.json").read_text(encoding="utf-8"))
    density_rows = food_table()
    chinese = menu_data([density_rows[food["id"]] for food in published["foods"]])
    rebuilt = {
        "chinese_portion_menu.json": chinese,
        "cfs_prepared_foods.json": prepare_cfs(),
        "cfs_regional_foods.json": prepare_cfs_regional(),
        "taiwan_brand_foods.json": prepare_brand(),
        "omnifood_recipe_foods.json": build_omnifood()[0],
    }
    checked = {}
    for filename, expected in rebuilt.items():
        raw = (DATA / filename).read_bytes()
        if json.loads(raw) != expected:
            raise ValueError(f"Source reconstruction differs from {filename}")
        checked[filename] = {"entries": len(expected.get("foods", expected.get("entries"))),
                             "catalog_sha256": sha256(raw).hexdigest()}
    return checked


def verify_estimates():
    data = load_nutrition(DATA / "nutrition.json")
    supplements = chinese_menu_entries()
    if data["entries"].keys() & supplements.keys():
        raise ValueError("Duplicate class identifiers across USDA and supplemental menus")
    data["entries"].update(supplements)
    checks = 0
    kinds = Counter()
    for code, entry in data["entries"].items():
        expected_references = [{key: ref[key] for key in ("description", "kcal_per_100g", "url")}
                               for ref in entry["references"]]
        densities = [entry["kcal_per_100g_low"], entry["kcal_per_100g_high"]]
        for grams in GRAMS:
            result = estimate_calories(data, code, grams)
            # A kcal/100g density times grams gives the exact number of hundredths of a kcal.
            calories = [round(Fraction(str(value)) * Fraction(str(grams))) / 100 for value in densities]
            if ([result["kcal_low"], result["kcal_high"]] != calories
                or [result["kcal_per_100g_low"], result["kcal_per_100g_high"]] != densities
                or result["references"] != expected_references or result["sources"] != entry["source_urls"]
                or result["mass_source"] != "user_input" or result["grams"] != grams):
                raise ValueError(f"Portion conversion or source mismatch: {code}, {grams:g} g")
            checks += 1
        kinds[result["range_kind"]] += 1
    return {"entries": len(data["entries"]), "gram_inputs": GRAMS, "estimate_checks": checks,
            "range_kinds": dict(kinds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also save the audit report as JSON")
    args = parser.parse_args()
    result = {"status": "passed", "rebuilt_catalogs": verify_supplements(), "estimates": verify_estimates()}
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
