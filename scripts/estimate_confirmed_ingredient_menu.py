"""Estimate portions for an explicitly confirmed complete English ingredient menu on a single RGB photo."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch

from infer_nutrition5k_single_rgb import load_model, one
from study_cafe2_confirmed_menu_weight import OUT, ROOT, SRC, TOTAL, check, medians, read
from study_sourced_meal_energy import MealEnergy

DICTIONARY = ROOT / "data/raw/nutrition5k/metadata/ingredients_metadata.csv"


def positive(value):
    quantity = float(value)
    if not math.isfinite(quantity) or quantity <= 0:
        raise ValueError("Weight must be finite and greater than zero.")
    return quantity


class ConfirmedMenuEstimator:
    def __init__(self):
        protocol = read(OUT/"protocol.json")
        for source in (SRC/"train.json", DICTIONARY):
            check(source, protocol["source_sha256"][str(source.relative_to(ROOT))])
        summary = read(OUT/"selection.json")
        check(OUT/"selection.json",read(OUT/"prediction_lock.json")["selection_sha256"])
        self.selected = summary["chosen"]
        self.medians, self.generic = medians(read(SRC/"train.json"))
        self.named, self.head, self.encoder = load_model("cpu")
        by_name = defaultdict(set)
        with DICTIONARY.open(newline="") as f:
            for r in csv.DictReader(f):
                by_name[r["ingr"].strip().casefold()].add(float(r["cal/g"]))
        self.densities = {k:next(iter(v)) for k,v in by_name.items() if len(v)==1}
        self.total_head = None

    def predicted_total(self, tokens):
        if self.total_head is None:
            spec = read(TOTAL/"model.json")
            path = TOTAL/"ingredient_sum.safetensors"
            if spec["per_arm"]["ingredient_sum"] != "ingredient_sum_15":
                raise ValueError("The training-selected whole-meal mass head changed.")
            check(path,spec["weights"]["ingredient_sum"])
            state = load_file(str(path))
            self.total_head = MealEnergy("ingredient_sum",state["anchors"].numpy(),state["density"].numpy(),state["typical"])
            self.total_head.load_state_dict(state)
            self.total_head.eval()
        with torch.inference_mode():
            return float(self.total_head(tokens)[0].item())

    def estimate(self, image, ingredients, *, net_grams=None, weighed_item=None, use_photo_total=False):
        menu = sorted(n.strip().casefold() for n in ingredients)
        if not menu or not all(menu) or len(menu)!=len(set(menu)):
            raise ValueError("Supply unique nonempty ingredient names for the complete menu.")
        if (net_grams is not None) + (weighed_item is not None) + bool(use_photo_total) > 1:
            raise ValueError("Choose one weight condition.")
        grams, tokens = one(image,self.encoder,self.head,"cpu")
        rgb = dict(zip(self.named["names"],map(float,grams),strict=True))
        raw = {"median":{}, "rgb":{}, "blend":{}}
        for n in menu:
            base = self.medians.get(n,self.generic)
            learned = rgb[n] if n in self.medians else self.generic
            raw["median"][n], raw["rgb"][n], raw["blend"][n] = base, learned, math.sqrt(base*learned)
        def base_for(condition):
            method = self.selected[condition].removeprefix(condition+"_")
            return raw[method].copy()
        weights = base_for("raw")
        suggested = min(menu,key=lambda n:(-weights[n],n))
        checked_name = None
        condition = "menu_only"
        if net_grams is not None or use_photo_total:
            using_scale = net_grams is not None
            condition = "scale_total" if using_scale else "photo_total"
            target = positive(net_grams) if using_scale else self.predicted_total(tokens)
            weights = base_for(condition)
            denominator = sum(weights.values())
            weights = {n: w*target/denominator for n,w in weights.items()}
        elif weighed_item is not None:
            checked_name = weighed_item[0].strip().casefold()
            if checked_name not in weights:
                raise ValueError("The weighed ingredient must be present in the confirmed menu.")
            weights[checked_name] = positive(weighed_item[1])
            condition = "one_weighed_item"
        items = []
        for n, g in weights.items():
            density = self.densities.get(n)
            items.append({"name":n,"grams":g,"training_name_available":n in self.medians,
                          "user_weighed":n==checked_name,"kcal_per_100g":100*density if density is not None else None,
                          "portion_based_kcal":g*density if density is not None else None})
        complete = all(v["portion_based_kcal"] is not None for v in items)
        return {"condition":condition, "items":items, "sum_g":sum(weights.values()), "suggested_single_item":suggested,
                "estimated_meal_kcal":sum(v["portion_based_kcal"] for v in items) if complete else None,
                "research_estimate":True, "requires_confirmation_of_estimated_portions":len(items)>int(checked_name is not None),
                "nutrition_source":"Nutrition5k ingredients_metadata.csv, cal/g multiplied by 100 for display.",
                "source_url":"https://github.com/google-research-datasets/Nutrition5k",
                "unsupported_weight_prior_g":self.generic}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--ingredient",action="append",required=True,help="Supply once per confirmed ingredient, e.g. --ingredient sausage")
    settings = parser.add_mutually_exclusive_group()
    settings.add_argument("--net-grams",type=float,help="Edible food weight after subtracting the empty plate.")
    settings.add_argument("--weighed-item",nargs=2,metavar=("NAME","GRAMS"),help="Replace only this confirmed ingredient's estimate.")
    settings.add_argument("--photo-total",action="store_true",help="Estimate total grams from the photo before allocating.")
    args=parser.parse_args()
    torch.set_num_threads(2)
    try:
        with Image.open(args.image) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        result = ConfirmedMenuEstimator().estimate(image,args.ingredient,net_grams=args.net_grams,
                                                  weighed_item=args.weighed_item,use_photo_total=args.photo_total)
    except (OSError, ValueError) as error:
        parser.exit(2,str(error)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
