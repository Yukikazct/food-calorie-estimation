"""Compare the confirmed-name web path and Food-R1 with disjoint cafeteria weighings."""
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.ingredient_photo_portion import TARGETS
from prepare_food_r1_referred_ingredients import make_prompt
from prepare_named_rgb_mass import digest, read, write_new

RUNS = ROOT/"runs"
OUT = RUNS/"ingredient_photo_portion_v1/external"
CAFE = RUNS/"nutrition5k_cafe2_external_v1"
SIDE = RUNS/"nutrition5k_cafe2_paired_angle_v1"
TRUTH = CAFE/"answer_key/full_menus.json"
TRAIN = RUNS/"named_rgb_grams_v1/nutrition5k/train.json"
REFERENCES = ROOT/"data/recipe_ingredients.json"
PUBLIC_PROTOCOL = RUNS/"nutrition5k_named_ensemble_v1/protocol.json"


def freeze():
    OUT.mkdir(exist_ok=False, parents=True)
    if digest(TRUTH) != read(CAFE/"full_menu_lock.json")["full_menu_key_sha256"]:
        raise ValueError("Published dish menu collection changed")
    existing = read(TRUTH)
    keys = {name:key for key,name in TARGETS.items()}
    if len(keys) != len(TARGETS):
        raise ValueError("One model name must represent only one approved food")
    jobs = []
    for view, manifest in (("overhead",CAFE/"photos.json"), ("camera_a",SIDE/"photos.json")):
        for photo in read(manifest):
            # Only presence names are exposed. Magnitudes, ranks and other foods never enter a prompt.
            names = {i["name"] for i in existing[photo["photo"]]["ingredients"]}
            for name in sorted(names & keys.keys()):
                tag = (view, photo["photo"], name)
                identifier = sha256(json.dumps(tag).encode()).hexdigest()[:20]
                jobs.append({**make_prompt(identifier, photo["photo"], photo["group"], photo["path"],
                                           photo["image_sha256"], name), "view":view, "class_name":keys[name]})
    write_new(OUT/"queries.json", jobs)
    sources = (Path(__file__), ROOT/"foodcal/ingredient_photo_portion.py", ROOT/"models/ingredient-photo-portion/head.pt",
               ROOT/"models/ingredient-photo-portion/config.json", TRAIN, REFERENCES, TRUTH, OUT/"queries.json",
               CAFE/"photos.json", SIDE/"photos.json", ROOT/"scripts/study_named_mass_ensemble.py",
               ROOT/"scripts/prepare_food_r1_referred_ingredients.py", PUBLIC_PROTOCOL)
    write_new(OUT/"protocol.json", {"scope":"The optional local product accepts a user-selected visible ingredient and exact USDA food entry. The sixteen entries and the trained 25-epoch geometry model were fixed without using the commercial benchmark labels to choose any entry or weight. Reuse the historical 48 Cafe2 overhead photos and 34 paired camera A first frames. Include every source-positive menu ingredient whose name exactly matches the full product target map, irrespective of rank, including small portions. The role is retrospective external confirmation of this product path. Supplying a true single name simulates correct user input; neither system gets ground truth weights, other ingredients, portions or ranks.",
        "comparators":"Product's actual HTTP endpoint and each original source image. Published original Food-R1 BF16, same user name and photo, standard author-style single-target prompt/generation settings. A third, image-free baseline uses the unweighted median of the same named food among the 1,873 eligible Cafe1 training photos. Do not recalibrate, change matching or select a model on these external targets.",
        "scores":"Separate overhead and side main rows; pair the 34 physical plates for the view comparison without double counting. Report photos and queried names/portions, model coverage, mean/median absolute/signed gram errors, same-ingredient density-induced absolute kcal errors, product USDA-energy preview discrepancy separately (specific preparation is simulated), per-name values and 95% photo-session bootstrap for mean error differences, 10000 seed 20261126. Also split >=100g. These are positive-name estimates and never whole-meal or presence accuracy.",
        "mapping":TARGETS, "hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources}})
    print("Fixed eligible ingredient requests", len(jobs), flush=True)


def inputs():
    protocol = read(OUT/"protocol.json")
    if any(digest(ROOT/path) != expected for path,expected in protocol["hashes"].items()):
        raise ValueError("External protocol, model, or data changed")
    return read(OUT/"queries.json")


def predict(arm, url):
    jobs = inputs()
    path = OUT/(arm+".jsonl")
    previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [r["query_id"] for r in previous] != [q["query_id"] for q in jobs[:len(previous)]]:
        raise ValueError("Journal mismatch")
    remaining = jobs[len(previous):]
    if arm == "web":
        with urlopen(url+"/api/info", timeout=15) as reply:
            info = json.load(reply)
        status = info["ingredient_photo_portion"]
        if not status["ready"] or set(status["foods"]) != set(TARGETS):
            raise ValueError("Running web service differs from the registered food mapping")
    elif remaining:
        from study_named_mass_ensemble import load_public, predict_public
        network, processor, mx = load_public()
        settings = read(PUBLIC_PROTOCOL)
    last = None
    with path.open("a") as out:
        for i,q in enumerate(remaining,len(previous)+1):
            if arm == "web":
                if last != q["image_sha256"]:
                    raw = (ROOT/q["path"]).read_bytes()
                    if sha256(raw).hexdigest() != q["image_sha256"]:
                        raise ValueError("Input photo changed")
                    image = base64.b64encode(raw).decode("ascii")
                    last = q["image_sha256"]
                data = json.dumps({"image":image, "class_name":q["class_name"]}).encode()
                request = Request(url+"/api/ingredient-photo-portion", data,
                                  {"Content-Type":"application/json","X-Food-Token":info["token"]})
                with urlopen(request, timeout=90) as reply:
                    response = json.load(reply)
                if (response["class_name"] != q["class_name"] or response["target_name"] != q["target_name"]
                        or response["confirmation_required"] is not True):
                    raise ValueError("Unexpected portion provenance")
                result = {"grams":response["estimated_g"], "response":response}
            else:
                prediction = predict_public(q, network, processor, mx, settings)
                result = {"grams":prediction["public_g"], "response":prediction["raw"]}
            out.write(json.dumps({"query_id":q["query_id"], "image_sha256":q["image_sha256"], **result},
                                 allow_nan=False)+"\n")
            out.flush()
            if i%20 == 0 or i == len(jobs):
                print(arm, i, "/", len(jobs), flush=True)
    write_new(OUT/(arm+"_lock.json"), {"sha256":digest(path), "queries":len(jobs),
              "protocol":digest(OUT/"protocol.json")})


def describe(rows):
    groups = sorted({r["group"] for r in rows})
    if not rows:
        return {"n":0, "groups":0}
    modes = ("web","food_r1","median")
    errors = np.array([[r[k]-r["truth_g"] for k in modes] for r in rows])
    densities = np.array([r["kcal_per_g"] for r in rows])
    by_group = np.array([np.abs(errors)[[r["group"]==g for r in rows]].sum(0) for g in groups])
    counts = np.array([sum(r["group"]==g for r in rows) for g in groups])
    sample = np.random.default_rng(20261126).integers(len(groups),size=(10000,len(groups)))
    means = by_group[sample].sum(1)/counts[sample].sum(1)[:,None]
    return {"n":len(rows),"groups":len(groups),"names":len({r["name"] for r in rows}),
            "mae_g":dict(zip(modes,np.abs(errors).mean(0))), "median_absolute_g":dict(zip(modes,np.median(abs(errors),axis=0))),
            "signed_g":dict(zip(modes,errors.mean(0))), "mass_induced_kcal_mae":dict(zip(modes,(abs(errors)*densities[:,None]).mean(0))),
            "web_selected_usda_kcal_mae_to_source":float(np.mean([abs(r["web"]*r["usda_per_g"]-r["truth_g"]*r["kcal_per_g"]) for r in rows])),
            "paired_95_g":{f"web_minus_{m}":np.quantile(means[:,0]-means[:,j],[.025,.975]).tolist() for j,m in enumerate(modes) if j}}


def score():
    jobs = inputs()
    results = {}
    for mode in ("web","food_r1"):
        p = OUT/(mode+".jsonl")
        if digest(p) != read(OUT/(mode+"_lock.json"))["sha256"]:
            raise ValueError("Predictions must be sealed before scoring")
        results[mode] = {r["query_id"]:r for line in p.read_text().splitlines() if (r:=json.loads(line))}
    foods = read(REFERENCES)["entries"]
    priors = defaultdict(list)
    for r in read(TRAIN):
        for name,g in r["grams"].items():
            if g>0:
                priors[name].append(g)
    sources = read(TRUTH)
    rows = []
    for q in jobs:
        ordered = [r for r in sources[q["photo"]]["ingredients"] if r["name"]==q["target_name"]]
        grams = sum(r["grams"] for r in ordered)
        density = sum(r["kcal_per_g"]*r["grams"] for r in ordered)/grams
        predictions = {m:values[q["query_id"]]["grams"] for m,values in results.items()}
        rows.append({"photo":q["photo"],"query_id":q["query_id"],"group":q["group"],"view":q["view"],
                     "name":q["target_name"],"class_name":q["class_name"],"truth_g":grams,"kcal_per_g":density,
                     "usda_per_g":foods[q["class_name"]]["kcal_per_100g_low"]/100,
                     "median":median(priors[q["target_name"]]), **predictions})
    metrics = {}
    shared = {r["photo"] for r in rows if r["view"]=="camera_a"}
    for key, data in (("overhead",[r for r in rows if r["view"]=="overhead"]),
                      ("camera_a",[r for r in rows if r["view"]=="camera_a"]),
                      ("paired_overhead",[r for r in rows if r["view"]=="overhead" and r["photo"] in shared])):
        common = [r for r in data if all(r[k] is not None for k in ("web","food_r1"))]
        metrics[key] = {"eligible":len(data),"web_returned":sum(r["web"] is not None for r in data),
                        "public_returned":sum(r["food_r1"] is not None for r in data),"common":describe(common),
                        "heavy":describe([r for r in common if r["truth_g"] >= 100]),
                        "by_name":{n:describe([r for r in common if r["name"]==n]) for n in sorted({r["name"] for r in common})}}
    write_new(OUT/"scored.json",rows)
    write_new(OUT/"metrics.json",metrics)
    print({k:v["common"].get("mae_g") for k,v in metrics.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","web","food_r1","score"))
    parser.add_argument("--url", default="http://127.0.0.1:8802")
    args = parser.parse_args()
    if args.phase == "freeze": freeze()
    elif args.phase == "score": score()
    else: predict(args.phase,args.url)
