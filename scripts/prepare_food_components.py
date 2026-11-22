"""Build measured ingredient-group targets without altering existing splits.

These are whole-image group totals, not dish/instance/box mass annotations.
The taxonomy is fixed from training ingredient names only; unseen IDs stay in
other. No recipe average, box area, or classifier output creates any grams.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Explicit exact-name membership. Mixed recipes remain mixed; do not pretend
# their total weight is the weight of an individual ingredient within them.
GROUPS = [
    ("rice", "米饭及米饭制品", "white rice|brown rice|wild rice|country rice|fried rice|pilaf"),
    ("noodles", "面条及意面", "pasta|rice noodles"),
    ("grains_bread", "谷物及面包制品", "oatmeal|tortilla|bulgur|hominy|wheat bread|tortilla chips|bagels|toast|granola|croutons|flour|waffles|quinoa|cereal|couscous|millet|wheat berry"),
    ("potatoes", "薯类", "potatoes|hash browns|yam|roasted potatoes|sweet potato"),
    ("poultry", "禽肉及禽肉制品", "chicken|turkey bacon|grilled chicken|chicken thighs|chicken breast|ground turkey|chicken apple sausage"),
    ("pork", "猪肉及培根", "bacon|pork"),
    ("beef", "牛肉", "steak|beef"),
    ("seafood", "鱼及海鲜", "fish|cod|salmon|tuna"),
    ("eggs", "蛋类", "scrambled eggs|egg whites|eggs"),
    ("legumes", "豆类及豆制品", "tofu|tempeh|chickpeas|black beans|lentils|white beans"),
    ("vegetables", "蔬菜", "cauliflower|olives|asparagus|brussels sprouts|squash|broccoli|mixed greens|lettuce|cucumbers|tomatoes|bell peppers|celery|spinach (raw)|green beans|carrot|corn|kale|radishes|pickles|onions|artichokes|snow peas|cabbage|parsnips|chili|corn on the cob|eggplant|turnips|baby carrots|jalapenos|sun dried tomatoes|beets|cherry tomatoes|zucchini|spinach (cooked)|kimchi|arugula|chard|tatsoi|bok choy|mustard greens|celery root|chayote squash|jicama|nopales|tomatillo"),
    ("mushrooms", "菌菇", "mushroom"),
    ("fruit", "水果", "strawberries|berries|cantaloupe|pineapple|raspberries|blackberries|avocado|apple|orange|figs|honeydew melons|watermelon|raisins|blueberries|pears|mangos|lime|fruit salad|grapes|cranberries|mandarin oranges|banana with peel|orange with peel"),
    ("dairy", "乳制品", "cottage cheese|blue cheese|cheese|parmesan cheese|buttermilk|yogurt|frozen yogurt|feta cheese|cream|goat cheese|sour cream|butter|cream cheese|milk|greek yogurt"),
    ("nuts_seeds", "坚果及种子", "almonds|pecans|walnuts|sunflower seeds|pumpkin seeds|chia seeds"),
    ("pizza", "披萨成品", "cheese pizza|pizza|pepperoni pizza"),
    ("mixed_prepared", "混合菜及其他成品", "garden salad|caesar salad|pasta salad|sausage|ice cream cones|brownies|sandwiches|pepperoni|chilaquiles|greek salad|cookies|chicken salad"),
    ("seasonings", "油脂及调味配料", "syrup|wine|ketchup|mayonnaise|garlic|mustard|shallots|caesar dressing|brown sugar|olive oil|vinegar|vegetable oil|salt|pepper|sugar|vinaigrette|white wine|salsa|orange juice|soy sauce|rosemary|thyme|oregano|lemon juice|basil|cilantro|parsley|chive|pesto|green onions|ginger"),
    ("other", "其他及未明确配料", "deprecated|plate only"),
]


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()


def read_snapshot(path):
    path = Path(path)
    data = path.read_bytes()
    return data, {"path": str(path), "sha256": sha256_bytes(data), "bytes": len(data)}


def parse_ingredients(content):
    result = {}
    for number, row in enumerate(csv.reader(io.StringIO(content.decode("utf-8-sig"))), 1):
        if not row:
            continue
        if len(row) < 13 or (len(row) - 6) % 7:
            raise ValueError(f"Invalid Nutrition5k seven-column ingredient blocks at row {number}")
        if row[0] in result:
            raise ValueError("Duplicate dish ID in ingredient metadata")
        ingredients = []
        for start in range(6, len(row), 7):
            identifier, name, value = row[start:start + 3]
            grams = float(value)
            # Upstream includes valid measured IDs with an empty name. Preserve
            # their mass and map them to other; do not invent an ingredient.
            if not identifier.startswith("ingr_") or not math.isfinite(grams) or grams < 0:
                raise ValueError("Invalid measured ingredient mass")
            ingredients.append({"id": identifier, "name": name, "grams": grams})
        total = float(row[2])
        if not math.isfinite(total) or total < 0:
            raise ValueError("Invalid measured total mass")
        result[row[0]] = {"total_mass_grams": total, "ingredients": ingredients}
    return result


def build_taxonomy(train_records):
    name_to_group = {}
    for identifier, _, names in GROUPS:
        for name in names.split("|"):
            if name in name_to_group:
                raise ValueError(f"Overlapping explicit taxonomy: {name}")
            name_to_group[name] = identifier
    mapping = {}
    for record in train_records:
        for ingredient in record["ingredients"]:
            identifier, name = ingredient["id"], ingredient["name"]
            entry = {"name": name, "group_id": name_to_group.get(name, "other")}
            if identifier in mapping and mapping[identifier] != entry:
                raise ValueError("Training ingredient ID has inconsistent names")
            mapping[identifier] = entry
    return {"format": "foodcal-ingredient-group-taxonomy", "version": 1,
            "target_scope": "ingredient_group_totals", "mapping_source": "train_ingredient_ids_only",
            "unknown_policy": "other", "food_groups": [
                {"id": identifier, "name_zh": name, "exact_names": names.split("|")}
                for identifier, name, names in GROUPS],
            "ingredient_mapping": dict(sorted(mapping.items())),
            "note": "Whole-image aggregates, not per-dish, per-instance or spatial masks. Mixed recipes retain their measured recipe mass. Shares normalize the measured ingredient sum; original masses are unchanged."}


def group_masses(record, taxonomy):
    groups = [group["id"] for group in taxonomy["food_groups"]]
    values = [0.] * len(groups)
    unknown = []
    for ingredient in record["ingredients"]:
        entry = taxonomy["ingredient_mapping"].get(ingredient["id"])
        if entry is not None and entry["name"] != ingredient["name"]:
            raise ValueError("Ingredient ID/name differs from fixed training taxonomy")
        group_id = entry["group_id"] if entry is not None else "other"
        if entry is None:
            unknown.append(ingredient["id"])
        values[groups.index(group_id)] += ingredient["grams"]
    return values, sorted(set(unknown))


def prepare(manifest, metadata_dir, output):
    manifest, metadata_dir, output = Path(manifest), Path(metadata_dir), Path(output)
    data, source = read_snapshot(manifest)
    snapshots = [source]
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    if len({row["dish_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate dish ID in fixed mass manifest")
    records = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        data, source = read_snapshot(metadata_dir / name)
        snapshots.append(source)
        part = parse_ingredients(data)
        if set(part) & set(records):
            raise ValueError("Duplicate dish IDs across metadata snapshots")
        records.update(part)
    for row in rows:
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Unknown fixed split")
        if row["official_split"] != ("test" if row["split"] == "test" else "train"):
            raise ValueError("Official split mismatch")
        record = records[row["dish_id"]]
        manifest_total = float(row["total_mass_grams"])
        if not math.isfinite(manifest_total) or not 0 < manifest_total <= 5000:
            raise ValueError("Invalid original manifest total mass")
        if abs(record["total_mass_grams"] - manifest_total) > 1e-6:
            raise ValueError("Original total mass differs from fixed manifest")
    taxonomy = build_taxonomy(records[row["dish_id"]] for row in rows if row["split"] == "train")
    taxonomy_data = (json.dumps(taxonomy, ensure_ascii=False, indent=2) + "\n").encode()
    output_rows = []
    balance_anomalies = []
    unknown_counts = Counter()
    for row in rows:
        record = records[row["dish_id"]]
        masses, unknown = group_masses(record, taxonomy)
        total_components = sum(masses)
        if not math.isfinite(total_components) or total_components <= 0:
            raise ValueError("Ingredient target has no positive measured mass")
        balance = total_components - record["total_mass_grams"]
        item = {key: row[key] for key in ("dish_id", "image_path", "sha256", "split", "official_split", "group_id", "capture_session")}
        item.update(total_mass_grams=record["total_mass_grams"], masses_grams=masses,
                    component_mass_sum_grams=total_components, balance_difference_grams=balance,
                    unknown_ingredient_ids=unknown, ingredients=record["ingredients"])
        output_rows.append(item)
        unknown_counts[row["split"]] += len(unknown)
        if abs(balance) > .01:
            balance_anomalies.append({"dish_id": row["dish_id"], "difference_grams": balance})
    records_data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in output_rows).encode()
    for source in snapshots:
        if sha256_bytes(Path(source["path"]).read_bytes()) != source["sha256"]:
            raise ValueError("Source changed during preparation")
    protocol = {"format": "foodcal-measured-ingredient-groups", "version": 1,
                "target_scope": "ingredient_group_totals", "sources": snapshots,
                "taxonomy_sha256": sha256_bytes(taxonomy_data), "records_sha256": sha256_bytes(records_data),
                "split_counts": dict(Counter(row["split"] for row in rows)),
                "unknown_id_occurrences_by_split": dict(unknown_counts),
                "balance_policy": "Keep all original measured grams. Normalize target shares by component_mass_sum_grams, not total_mass_grams. Do not create a balancing pseudo-ingredient.",
                "balance_anomalies_above_0_01g": balance_anomalies,
                "split_policy": "Exact existing nutrition5k_mass_v1 split and group IDs. No new split or test-driven taxonomy.",
                "source_url": "https://github.com/google-research-datasets/Nutrition5k", "license": "CC-BY-4.0",
                "preparation_script_sha256": sha256_bytes(Path(__file__).read_bytes())}
    output.mkdir(parents=True, exist_ok=True)
    for name, content in (("taxonomy.json", taxonomy_data), ("records.jsonl", records_data),
                          ("protocol.json", (json.dumps(protocol, ensure_ascii=False, indent=2) + "\n").encode())):
        path = output / name
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(content)
        temporary.replace(path)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/nutrition5k_mass_v1/manifest.csv")
    parser.add_argument("--metadata-dir", default="data/raw/nutrition5k/metadata")
    parser.add_argument("--output", default="data/processed/nutrition5k_components_v1")
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.metadata_dir, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
