"""Lock the mapping and procedure for product transfer before reading FPB outcomes."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from prepare_clip_named_portions import ROOT, digest, read, write

OUT = ROOT / "runs/ingredient_photo_portion_v1/fpb_transfer"
CPU = ROOT / "runs/fpb_fusion_web_v1/cpu_external"
OLD = ROOT / "runs/fpb_detected_mass_v2"
GIT = ROOT / "runs/instance_mass_research_v2/fpb_source.git"
COMMIT = "53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f"
TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k/train.json"
MENU = ROOT / "data/recipe_ingredients.json"

# Mapped solely from the complete authors' class names and the existing 16 targets.
MAPPING = {
    "broccoli":[("broccoli","base_food","Author name identifies the base ingredient; raw/cooked is unspecified.")],
    "egg":[("eggs","base_food","Author name identifies egg; hard-boiled, shell removal and edible-only mass cannot be verified.")],
    "onion":[("onions","base_food","Author name identifies onion; raw status is unspecified.")],
    "potato":[("potatoes","base_food","Author name identifies potato; skin, cooking and whether measured mass is edible flesh are unspecified.")],
    "spinach":[("spinach (raw)","base_food","Author name identifies spinach; raw/cooked unresolved for the model/USDA reference.")],
    "rice":[("white rice","rice_white_scenario","Rice type, grain length, seasoning and cooked state unrecorded."),
            ("brown rice","rice_brown_scenario","Alternative on the SAME source rice targets; never count the two choices together.")],
    "fettucini":[("pasta","prepared_dish_proxy","Fettuccine is a pasta shape, but a served dish may include sauce and toppings; separate descriptive proxy only.")],
}


def author_classes():
    raw = subprocess.check_output(["git","--git-dir",str(GIT),"show",COMMIT+":FPB_Dataset/RGB/data.yaml"])
    line = next(line for line in raw.decode().splitlines() if line.startswith("names:"))
    return ast.literal_eval(line.partition(":")[2].strip()), raw


def freeze():
    from foodcal.ingredient_photo_portion import TARGETS
    foods = read(MENU)["entries"]
    names, raw = author_classes()
    repo_names = [v for _,v in sorted(read(ROOT/"models/fpb-food-weight/config.json")["id2label"].items(),key=lambda p:int(p[0]))]
    assert names == repo_names and len(names) == 138 and set(MAPPING) <= set(names)
    by_name = {n:k for k,n in TARGETS.items()}
    decisions = []
    for source, variants in MAPPING.items():
        for target, scope, reason in variants:
            entry = by_name[target]
            decisions.append({"fpb_name":source,"target_name":target,"class_name":entry,"usda_reference":foods[entry]["name_zh"],
                              "scope":scope,"reason":reason})
    cpu_plan = read(CPU/"plan.json")
    assert digest(CPU/"plan.json") == read(CPU/"lock.json")["plan_sha256"] and cpu_plan["photos"] == 85
    inputs = [{k:r[k] for k in ("photo","path","sha256","group")} for r in cpu_plan["cohort"]]
    assert len({r["sha256"] for r in inputs}) == len(inputs) == 85
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/"image_inputs.json", inputs)
    if (OUT/"author_data.yaml").exists():
        assert (OUT/"author_data.yaml").read_bytes() == raw
    else:
        (OUT/"author_data.yaml").write_bytes(raw)
    path = OUT/"protocol.json"
    protocol = {
        "created_utc":read(path)["created_utc"] if path.exists() else datetime.now(timezone.utc).isoformat(),
        "question":"Given a known present base food, what is its total portion mass in this whole photograph? Retrospective transfer confirmation on the fixed 85 author-val photos, never commercial-photo automatic coverage. Prior reports already saw this cohort, including a public rice demo; do not select mappings or cases using prior outcomes.",
        "source_dataset":"https://huggingface.co/datasets/issai/Food_Portion_Benchmark/blob/"+COMMIT+"/FPB_Dataset/RGB/data.yaml",
        "author_vocab_sha256":digest(OUT/"author_data.yaml"),"author_categories":len(names),
        "mapping_audit":"Check every source category against the fixed 16 USDA entries. Cover plain named ingredients; no unobserved meat cut, recipe subcomponent, noodle ingredient, vegetable in a mixed salad, potato mass in fries/mash, or raw carrot mass in korean_carrot. Chicken does not guarantee chicken breast; funchosa/udon do not establish rice noodles. No author name establishes the full USDA preparation, grain variety or shell/edible-weight definition.",
        "all_16_product_targets":TARGETS,"mapped":decisions,"unmapped_source_names":sorted(set(names)-set(MAPPING)),
        "unmapped_product_targets":sorted(set(TARGETS.values())-{r["target_name"] for r in decisions}),
        "unit":"One photograph and one annotated source food; aggregate ALL same-name measured boxes. Each source photo/name counts once. Missing/nonfinite, zero, negative rows are enumerated separately. For a same-name group with any missing/nonpositive row, the full true total is unknown: exclude it from gram accuracy, report valid positive subtotal and numbers separately; never default missing to zero.",
        "prediction":"For ALL 85 original image bytes, call real /api/ingredient-photo-portion for ALL eight fixed source-mapped names before reading the reference weight labels. Request only image and approved USDA class id. Inference receives no labels/boxes/scale/detection or observations of another method. Verify the model's class, target, confirm-needed flag and finite grams. Single HTTP attempt; store failures and leave output missing. No retries based on output. Active UI rounds a proposal to one decimal on adoption; score that value and publish raw predictions.",
        "methods":"Café1 same-name median of positive per-photo grams for each specific pre-existing model target, using exactly the frozen 1873 training photos, no FPB values. Separately sum every original FPB CPU detector box of the exact SOURCE class and its positive raw FPB regression grams. A missing or truncated detection, any invalid same-class prediction, or no same-class output for that target yields unavailable mass. No filtered/assisted GT-box predictions. Also report a stricter complete-localization subset requiring one-to-one same-name IoU >=0.5 for every true and predicted box.",
        "report":"Show eligible/computable plate-name denominators, missed cases and MAE/signed error on all web+median and common with FPB; show by source food. Primary coarse base-food groups are broccoli, egg, onion, potato and spinach. Rice is reported as separate white and brown scenarios on identical original plates; pasta as separate dish proxy. Optional all mapped policies report one fixed rice choice and exclude pasta. Never pool both rice choices. Full USDA preparation match and independent calories are unavailable: no nutrient-accuracy metric. Paired bootstrap percentile intervals with original group clusters (10000 draws, seed 20261126) when at least 2 groups; identify small samples and counted repeats.",
        "locked":{str(p.relative_to(ROOT)):digest(p) for p in (OUT/"image_inputs.json",CPU/"lock.json",CPU/"predictions.json",
            OLD/"external_predictions.json",ROOT/"runs/multidomain_food_mass_v1/fpb_official_external/photos.json",
            TRAIN,MENU,ROOT/"models/ingredient-photo-portion/head.pt",ROOT/"models/ingredient-photo-portion/config.json",
            ROOT/"foodcal/ingredient_photo_portion.py",Path(__file__))},
    }
    write(path,protocol)
    print("Frozen",digest(path),len(inputs),"photos and",len(decisions),"queries per photo.")


if __name__ == "__main__":
    freeze()
