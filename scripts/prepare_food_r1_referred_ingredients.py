"""Freeze Food-R1 input-only queries and independent weighed answer keys."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from PIL import Image

from extract_dfood_nonrice_auto_rois import MENU, ROOT, digest, plate_source, read, write_new
from prepare_nutrition5k_mass import PREFIX, verify_object
from study_dfood_reference_photo_delta import HISTORY


OUT = ROOT / "runs/food_r1_referred_ingredients_v1"
NUTR = ROOT / "data/raw/nutrition5k"
MANIFEST = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
SPLITS = NUTR / "dish_ids/splits"
METADATA = [NUTR / "metadata" / f"dish_metadata_cafe{i}.csv" for i in (1, 2)]
ADAPTED = ROOT / "runs/dfood_adapted_mask_portions_v1/protocol.json"
BROAD = ROOT / "runs/dfood_nonrice_auto_roi_v1/broad_plan.json"
SEED = "food-r1-referred-ingredients-v1/"
PAPER = "https://arxiv.org/html/2606.04986v1"
SYSTEM = "You are a cooking and nutrition assistant."
PROMPT_RECIPE = (
    "Using the image only and the specified ingredient to estimate, produce exactly one response wrapped in "
    "<answer>...</answer> with this template: <answer>The ingredient is <IngredientName>. It weighs <Mass> g "
    "and provides about <Kcal> kcal in total, including <Fat> g of fat, <Carb> g of carbohydrate, and <Protein> g "
    "of protein.</answer>\nRules:\n1) Replace <IngredientName>, <Mass>, <Kcal>, <Fat>, <Carb>, and <Protein> with "
    "the ingredient name, its mass in grams, its calories in kilocalories, and its three macronutrients in grams.\n"
    "2) Mention only this single ingredient. Do not discuss the whole dish or other ingredients."
)


def rank(value):
    return sha256((SEED + str(value)).encode()).hexdigest()


def parts(row):
    if len(row) < 6 or (len(row)-6) % 7:
        raise ValueError("Unexpected official Nutrition5k metadata schema")
    result = []
    for start in range(6, len(row), 7):
        ingredient_id, name, *values = row[start:start+7]
        g, kcal, fat, carbohydrate, protein = map(float, values)
        if not ingredient_id.strip() or not name.strip() or not all(math.isfinite(x) and x >= 0 for x in (g, kcal, fat, carbohydrate, protein)):
            raise ValueError("Invalid official ingredient record")
        if g > 0:
            result.append({"ingredient_id": ingredient_id.strip(), "name": name.strip(), "grams": g,
                           "kcal": kcal, "fat_g": fat, "carbohydrate_g": carbohydrate, "protein_g": protein})
    return result


def nutrition5k():
    files = [*METADATA, *(SPLITS / name for name in ("rgb_train_ids.txt", "rgb_test_ids.txt", "depth_train_ids.txt", "depth_test_ids.txt"))]
    inventory = {o["name"]: o for o in read(NUTR / "source_inventory.json")["objects"]}
    for path in files:
        if not verify_object(path, inventory[PREFIX + path.relative_to(NUTR).as_posix()]):
            raise ValueError(f"Official source MD5 mismatch: {path}")
    split = {p.stem: set(p.read_text().split()) for p in files if p.parent == SPLITS}
    if split["rgb_test_ids"] & split["rgb_train_ids"] or split["depth_test_ids"] & split["depth_train_ids"]:
        raise ValueError("Official split lists conflict")
    scans = {}
    for source in METADATA:
        with source.open(newline="") as handle:
            for index, row in enumerate(csv.reader(handle), 1):
                if row[0] in split["depth_test_ids"]:
                    if row[0] in scans:
                        raise ValueError("Duplicate official test scan label")
                    scans[row[0]] = (row, source, index)
    with MANIFEST.open(newline="") as handle:
        local = list(csv.DictReader(handle))
    test = [r for r in local if r["official_split"] == "test" and r["split"] == "test"]
    if {r["dish_id"] for r in test} != split["depth_test_ids"] or not split["depth_test_ids"] <= split["rgb_test_ids"]:
        raise ValueError("Local test RGB set changed from official split")
    local_non_test_hashes = {r["sha256"] for r in local if r["split"] != "test"}
    non_test_sessions = {r["capture_session"] for r in local if r["split"] != "test"}
    groups, excluded = defaultdict(list), Counter()
    for row in test:
        ident = row["dish_id"]
        original, source, line = scans[ident]
        ingredients = parts(original)
        mass = float(original[2])
        groupsize = len({r["name"].casefold() for r in ingredients})
        if groupsize < 3 or groupsize != len(ingredients):
            excluded["under_three_or_nonunique_positive_ingredient_names"] += 1
            continue
        if len({r["ingredient_id"] for r in ingredients}) != len(ingredients):
            excluded["repeated_positive_ingredient_id"] += 1
            continue
        if mass != float(row["total_mass_grams"]) or abs(sum(r["grams"] for r in ingredients)-mass) > max(1., .02*mass):
            excluded["source_mass_discrepancy"] += 1
            continue
        if not (ROOT / row["image_path"]).is_file() or row["sha256"] in local_non_test_hashes:
            excluded["unavailable_or_exact_non_test_duplicate_rgb"] += 1
            continue
        top3 = sorted(ingredients, key=lambda r: (-r["grams"], r["ingredient_id"], r["name"]))[:3]
        groups[row["capture_session"]].append((row, str(source.relative_to(ROOT)), line, original, mass, top3))
    selected = sorted(groups, key=lambda g: (g in non_test_sessions, rank("nutrition5k/session/"+g)))[:30]
    if len(selected) != 30:
        raise ValueError("Insufficient distinct official test capture sessions")
    prompts, answers, images = [], {}, set()
    for session in selected:
        row, source, line, original, mass, top3 = min(groups[session], key=lambda r: rank("nutrition5k/photo/"+r[0]["dish_id"]))
        photo, path = row["dish_id"], ROOT / row["image_path"]
        if digest(path) != row["sha256"] or row["sha256"] in images:
            raise ValueError("Changed or duplicate official test RGB bytes")
        with Image.open(path) as rgb:
            if rgb.mode != "RGB" or rgb.size != (int(row["width"]), int(row["height"])):
                raise ValueError("Changed official RGB image format")
        images.add(row["sha256"])
        for index, item in sorted(enumerate(top3, 1), key=lambda a: rank(photo+"/"+a[1]["ingredient_id"])):
            code = item["ingredient_id"]
            query_id = f"nutrition5k-{photo}-{rank(photo+'/'+code)[:10]}"
            prompts.append(make_prompt(query_id, photo, session, row["image_path"], row["sha256"], item["name"]))
            answers[query_id] = item | {"photo": photo, "truth_mass_rank": index, "dish_total_grams": mass,
                                       "label_source_path": source, "label_source_line": line,
                                       "label_row_canonical_sha256": sha256(json.dumps(original, separators=(",", ":")).encode()).hexdigest()}
    return prompts, answers, files, {"local_official_overhead_test_images": len(test), "eligible_images": sum(map(len, groups.values())),
                                     "eligible_capture_sessions": len(groups), "selected_photos": len(selected),
                                     "selected_sessions_seen_in_local_non_test": len(set(selected) & non_test_sessions),
                                     "excluded": dict(excluded)}


def make_prompt(query_id, photo, group, path, content_hash, name):
    assert name and "\n" not in name
    return {"query_id": query_id, "photo": photo, "group": group, "path": path,
            "image_sha256": content_hash, "target_name": name, "system": SYSTEM,
            "prompt": f"The specified ingredient is {name}.\n{PROMPT_RECIPE}"}


def dfood(output):
    frozen = read(ADAPTED)
    allowed = frozen["admitted_photos"]["development"]
    source = HISTORY / "cohort_development.jsonl"
    for path in (source, BROAD):
        if digest(path) != frozen["source_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError("Changed DFood selection evidence")
    plate_index = {row["photo"]: row for row in read(BROAD) if row["role"] == "development" and row["photo"] in allowed}
    menus, weights = read(MENU)["foods"], defaultdict(dict)
    names = {r["id"]: r["name"] for r in menus}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        p = row["id"]
        if p in allowed:
            record = allowed[p]
            if row["person"] != record["person"] or row["meal"] != record["meal"] or row["food_id"] in weights[p]:
                raise ValueError("Duplicate DFood label or mismatch with frozen admission")
            weights[p][row["food_id"]] = row["grams"]
    if set(plate_index) != set(allowed) or set(weights) != set(allowed):
        raise ValueError("Incomplete frozen development admission")
    groups = defaultdict(list)
    for p, plate in plate_index.items():
        record = allowed[p]
        values = weights[p]
        if (plate["status"] != "planned" or plate["plate_bbox"] is None or plate["image_sha256"] != record["photo_sha256"]
                or plate["group"] != record["person"] or plate["meal"] != record["meal"] or sorted(values) != record["food_ids"]
                or len(values) < 3 or not all(c in names for c in values)
                or not all(math.isfinite(g) and g > 0 for g in values.values())):
            raise ValueError(f"Inconsistent frozen DFood development source: {p}")
        groups[record["person"]].append(p)
    selected = sorted(groups, key=lambda person: rank("dfood/person/"+person))[:12]
    if len(selected) != 12:
        raise ValueError("Insufficient independently admitted DFood participants")
    crop_dir = output / "dfood_rgb"
    crop_dir.mkdir(exist_ok=False)
    prompts, answers, image_receipts = [], {}, {}
    for person in selected:
        photo = min(groups[person], key=lambda value: rank("dfood/photo/"+value))
        plate = plate_index[photo]
        rgb, _, box, size = plate_source(plate)
        path = crop_dir / f"{photo}.png"
        rgb.save(path)
        content_hash = digest(path)
        image_receipts[photo] = {"native_original_sha256": plate["image_sha256"], "native_size": size,
                                 "native_plate_bbox_xyxy": box, "image_sha256": content_hash,
                                 "meal": plate["meal"], "person": person, "component": plate["component"]}
        for code in sorted(weights[photo], key=lambda c: rank(photo+"/"+str(c))):
            query_id = f"dfood-{photo}-{rank(photo+'/'+str(code))[:10]}"
            prompts.append(make_prompt(query_id, photo, person, str(path.relative_to(ROOT)), content_hash, names[code]))
            answers[query_id] = {"photo": photo, "food_id": code, "name": names[code], "grams": weights[photo][code],
                                 "meal": plate["meal"], "person": person}
    return prompts, answers, [ADAPTED, BROAD, source, MENU], image_receipts, len(allowed)


def main(output, paper_file, prompt_figure):
    nutrition, truth, nutrition_files, nutrition_counts = nutrition5k()
    output.mkdir(parents=True, exist_ok=False)
    chinese, chinese_truth, chinese_files, receipts, chinese_roster = dfood(output)
    for stem, prompts, answers in (("nutrition5k", nutrition, truth), ("dfood", chinese, chinese_truth)):
        assert {row["query_id"] for row in prompts} == set(answers) and len(prompts) == len(answers)
        write_new(output / f"{stem}_inputs.json", prompts)
        write_new(output / f"{stem}_answers.json", answers)
    write_new(output / "dfood_image_receipts.json", receipts)
    write_new(output / "protocol.json", {
        "seed": SEED,
        "author_paper": PAPER,
        "author_referring_eval": PAPER + "#S5.SS3.SSSx4",
        "author_prompt": PAPER + "#Pt0.A3.F12",
        "author_paper_html_sha256": digest(paper_file) if paper_file else None,
        "author_prompt_figure_sha256": digest(prompt_figure) if prompt_figure else None,
        "author_scope": "Section 5.3 Table 6 and Appendix C.2. Up to three independent queries per dish for the known, specified ingredient. "
                        "Rank one to three by measured ingredient mass; do not give rank, grams, other ingredient names or total to the model. "
                        "Author prompt in Fig. S12 requests one <answer> envelope with mass, calories, fat, carbohydrate and protein."
                        " Local transport adds one plain sentence containing the specified ingredient name.",
        "author_table6_mass_mae_g_by_rank": {"Food-R1": [22.0, 18.3, 12.4], "FoodLMM": [47.3, 16.9, 14.2]},
        "author_data_preparation": "Official README recommends the extracted images packaged with FoodDialogues. "
                                   "https://github.com/hustvl/Food-R1#datasets",
        "nutrition5k_sampling": "Locally available official Nutrition5k overhead RGB files from the intersection of official RGB and depth test. "
                                 "Require at least three distinct positive-weight names and unique ingredient ids; compare source mass subtotal "
                                 "with weighed total within max(1 g, 2%). One hash-ranked JPEG/PNG-equivalent overhead record per prior one-hour capture "
                                 "session, selecting 30 sessions by hash, with priority for sessions absent from the existing local training/validation "
                                 "manifest. Ties in mass use ingredient id and name. Fixed hash order of queries within image does not reveal true rank.",
        "nutrition5k_boundary": "A published-checkpoint subset replay, not the full Table 6 sample or guaranteed new images to Food-R1. "
                                  "A one-hour capture session is a conservative grouping proxy, not a supplied physical-plate id. Some selected "
                                  "sessions occur in local train/validation due to the official split. No selected RGB bytes occur in local non-test.",
        "nutrition5k_counts": nutrition_counts | {"queries": len(nutrition)},
        "dfood_sampling": "DFood-TJ previously used development only. Choose 12 distinct hash-ranked participants from the pre-admitted "
                          "adapted model run, one hash-ranked meal per person, all known source menu dish names as independent queries, "
                          "without mass or model performance selecting meals. Input is the native whole-plate crop with the same frozen "
                          "plate rectangle, ellipse-restricted background and image digest used by the localizer. This reduces peripheral "
                          "scale context. The published Food-R1 is external; DFood is descriptive cross-domain weighed-dish mass only.",
        "dfood_counts": {"admitted_development_photos": chinese_roster, "selected_photos": len(receipts), "people": len(receipts), "queries": len(chinese)},
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                          [Path(__file__), MANIFEST, NUTR / "source_inventory.json", *nutrition_files, *chinese_files]},
        "outputs_sha256": {path.name: digest(path) for path in sorted(output.glob("*.json"))},
        "model_run": False,
        "fit_or_hyperparameter_selection": False,
    })
    print(f"Nutrition5k: {len(nutrition)} known-ingredient queries. DFood: {len(chinese)} known-dish queries.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--paper-html", type=Path)
    parser.add_argument("--fig-s12-svg", type=Path)
    args = parser.parse_args()
    main(args.output, args.paper_html, args.fig_s12_svg)
