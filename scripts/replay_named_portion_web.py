"""Recheck the delivered known-dish reference lookup starting from original development images."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from foodcal.named_portion import GALLERY, NamedPortionReference
from prepare_named_rgb_mass import HISTORY, MENU, ROOT, digest, read, write_new
from replay_dfood_photo_to_meal import OUT as BASE


OUT = ROOT / "runs/named_portion_runtime_development_v1"
PREVIOUS = ROOT / "runs/dfood_named_neighbors_development_v1"


def main():
    torch.set_num_threads(2)
    model = NamedPortionReference(device="cpu")
    codes = set(model.info()["foods"])
    previous = PREVIOUS / "predictions.json"
    if digest(previous) != read(PREVIOUS/"prediction_receipt.json")["sha256"]:
        raise ValueError("Previous known-name input list changed")
    original = read(previous)
    by_photo = {r["photo"]:r for r in read(BASE/"images_only.json")}
    by_name = defaultdict(list)
    for r in original:
        by_name[r["photo"]].append(r["food_id"])
    if set(by_name) != by_photo.keys() or not codes:
        raise ValueError("Missing known-dish queries or model assets")
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json", {"sources": {
        str(p.relative_to(ROOT)):digest(p) for p in
        (Path(__file__), ROOT/"foodcal/named_portion.py", previous, BASE/"images_only.json", GALLERY, MENU)},
        "scope":"All 89 original RGBs from the reused development split and their known dish names. The production "
        "service supports names with nine training people; run the actual automatic plate locator and visual retrieval "
        "for these queries. Log unsupported, unlocated and successful cases. Seal output before reading development grams."})
    records = []
    for i,(p,names) in enumerate(by_name.items()):
        row = by_photo[p]
        path = ROOT / row["path"]
        if digest(path) != row["image_sha256"]:
            raise ValueError("Changed case RGB")
        with Image.open(path) as image:
            for food in names:
                code = f"dfood_{food:03d}"
                r = model.predict(image, code) if code in codes else None
                records.append({"photo":p,"person":row["group"],"food_id":food,"supported":r is not None,
                                "reference":r["reference"] if r else None})
        if i % 10 == 0: print("replayed", i+1, flush=True)
    write_new(OUT/"predictions.json",records)
    write_new(OUT/"receipt.json",{"sha256":digest(OUT/"predictions.json")})
    truth = {}
    src = HISTORY / "cohort_development.jsonl"
    if digest(src) != read(HISTORY/"cohort_receipt.json")["role_artifact_hashes"][src.name]:
        raise ValueError("Changed reference weights")
    for line in src.read_text().splitlines():
        r=json.loads(line)
        truth[r["id"],r["food_id"]]=r["grams"]
    previous = {(r["photo"],r["food_id"]):r for r in original}
    densities = {r["id"]:r["kcal_per_100g"]/100 for r in read(MENU)}
    differences, controls, energy, in_span = [],[],[],[]
    people, dishes, photos = set(),set(),set()
    same=0
    for r in read(OUT/"predictions.json"):
        if not r["reference"]: continue
        key = (r["photo"],r["food_id"])
        ref = r["reference"]; target = truth[key]; old = previous[key]
        same += ref["grams"] == old["neighbors_9"]
        differences.append(abs(ref["grams"] - target))
        controls.append(abs(old["name_median"] - target))
        energy.append(differences[-1]*densities[r["food_id"]])
        in_span.append(ref["range"][0] <= target <= ref["range"][1])
        people.add(r["person"]); dishes.add(r["food_id"]); photos.add(r["photo"])
    write_new(OUT/"metrics.json",{"queries":len(records),"total_meals":len(by_name),"available_menu_names":len(codes),
        "supported_queries":sum(r["supported"] for r in records),"returned":len(differences),"returned_meals":len(photos),
        "returned_people":len(people),"returned_unique_names":len(dishes),"identical_to_offline":same,
        "mae_g":float(np.mean(differences)),"same_dish_training_median_mae_g":float(np.mean(controls)),
        "mae_kcal_from_grams":float(np.mean(energy)),"within_reference_min_max":sum(in_span),
        "truth_sha256":digest(src)})
    print(read(OUT/"metrics.json"))


if __name__ == "__main__":
    main()
