"""Compare same-photo native whole-meal mass and kcal outputs with Café 2's published measurements."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image

from prepare_named_rgb_mass import digest, read, write_new
from foodcal.dpf_mass import (
    DEPTH_DIGESTS, DEPTH_DIR, GRAPH_REVISION, GRAPH_SHA256,
    HUB_REVISION, MODEL_DIR, WEIGHTS_SHA256, DpfMealEstimator,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CAFE = RUNS / "nutrition5k_cafe2_external_v1"
SOURCE = ROOT / "data/raw/nutrition5k"
MENU = SOURCE / "metadata/dish_metadata_cafe2.csv"
FOODS = SOURCE / "metadata/ingredients_metadata.csv"
NATIVE = RUNS / "foodlmm_native_energy_v1"
LOCAL = RUNS / "cafe1_sourced_meal_energy_v1"
EARLIER = RUNS / "nutrition5k_cafe2_auto_vs_foodlmm_v1"
OUTPUT = RUNS / "nutrition5k_cafe2_native_meal_v1"
SEED = 20261126


def check(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Source checksum differs for {path}")


def lock_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing locked file disagrees for {path}")
    else:
        write_new(path, value)


def freeze():
    OUTPUT.mkdir(exist_ok=True)
    key_lock = read(CAFE / "full_menu_lock.json")
    check(CAFE / "photos.json", key_lock["image_only_sha256"])
    images = read(CAFE / "photos.json")
    if len(images) != 48 or len({r["photo"] for r in images}) != 48 or len({r["group"] for r in images}) != 48:
        raise ValueError("The frozen 48 independent plates are incomplete")
    for img in images:
        if set(img) != {"photo","group","path","image_sha256"}:
            raise ValueError("Predictors must see image pixels only")
    upstream = {v["name"]:v for v in read(SOURCE / "source_inventory.json")["objects"]}
    google = {}
    for path in (MENU, FOODS):
        key = "nutrition5k_dataset/" + path.relative_to(SOURCE).as_posix()
        google[key] = {k:upstream[key][k] for k in ("md5Hash","size","generation")}
    specs = [Path(__file__), CAFE/"photos.json", CAFE/"full_menu_lock.json",
             LOCAL/"protocol.json", LOCAL/"model.json", LOCAL/"selection.json", LOCAL/"cafe2_lock.json",
             NATIVE/"protocol.json", SOURCE/"source_inventory.json", MENU, FOODS,
             ROOT/"scripts/replay_foodlmm_native_energy.py", ROOT/"scripts/study_sourced_meal_energy.py",
             ROOT/"foodcal/dpf_mass.py", EARLIER/"foodlmm_receipt.json"]
    write_new(OUTPUT/"input_images.json",images)
    write_new(OUTPUT/"protocol.json",{
        "objective":"Fixed, whole-meal output comparison on all 48 original Café 2 full RGBs. This is supplementary after the earlier named and automatic ingredient tasks. No Café2 model fitting, selection, adjustment, or new VLM generation. Do not inspect commercial labels.",
        "methods":"Primary FoodCal method and epochs chosen on the 1873 Café1 training images, with separate medians/direct/additive ablations. DPF-Nutrition unaltered Food2K checkpoint and published graph with a single RGB and Depth Anything V2 Small relative-depth preprocessing, evaluate native mass and calorie heads via a read-only hook in the existing application inference entry point, fixed CPU and two PyTorch/OMP threads. FoodLMM frozen original Q2 responses with learned total_mass_head/total_calorie_head; authorize only a single positive finite native total marker. Do not use individual ingredient sums as a surrogate FoodLMM whole-meal head.",
        "references":"Primary mass is the author's dish CSV total grams when finite/positive. Primary kcal is the author's dish CSV total calories when finite/positive. Zero kcal with positive reconstructed ingredient energy is missing for ranking and counted explicitly. Verify original GCS objects, source CSV row digests and measured mass and dictionary ingredients against the existing sealed complete-menu reference. Disclose positive official rows that differ from grams times dictionary density by more than max(1 kcal, 1% of the reconstructed kcal), and retain the official result on its original denominator. Additionally show agreement-filtered positive official reference as sensitivity, and the independent all-ingredients reconstructed proxy for all valid rows. The latter is never named measured calorimetry or the author's official total.",
        "scoring":"Use every eligible photo and report total-output coverage for each method. Separately compare all methods on the same nonmissing mass and kcal intersection for each endpoint, paired MAE/bias/median absolute error and 10,000 48-session-bootstrap resamples on paired eligible sessions with seed 20261126. Report local-minus-DPF, local-minus-FoodLMM and DPF-minus-FoodLMM on each common subset, with kcal and grams separated. Native missing/duplicate/nonpositive markers stay missing, no accuracy credit for a missing output.",
        "dpf":{"code_revision":GRAPH_REVISION,"release_revision":HUB_REVISION,"weight_sha256":WEIGHTS_SHA256,
               "graph_sha256":GRAPH_SHA256,"predicted_depth_sha256":DEPTH_DIGESTS,"OMP_NUM_THREADS":2},
        "upstream_source_objects":google, "images_sha256":digest(OUTPUT/"input_images.json"),
        "sources":{str(p.relative_to(ROOT)):digest(p) for p in specs}})


def plan():
    rules = read(OUTPUT/"protocol.json")
    for name,sha in rules["sources"].items():
        check(ROOT/name,sha)
    check(OUTPUT/"input_images.json",rules["images_sha256"])
    return rules,read(OUTPUT/"input_images.json")


def dpf():
    import torch
    if os.environ.get("OMP_NUM_THREADS") != "2":
        raise ValueError("Run DPF with OMP_NUM_THREADS=2")
    rules,images = plan()
    expected = rules["dpf"]
    check(MODEL_DIR/"dpf_nutrition_food2k.pt",expected["weight_sha256"])
    check(MODEL_DIR/"dpf_nutrition.py",expected["graph_sha256"])
    for f,h in expected["predicted_depth_sha256"].items():
        check(DEPTH_DIR/f,h)
    torch.set_num_threads(2)
    estimator = DpfMealEstimator("cpu")
    estimator._load()
    history = OUTPUT/"dpf_predictions.jsonl"
    prior = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    if [(r["photo"],r["image_sha256"]) for r in prior] != [(i["photo"],i["image_sha256"]) for i in images[:len(prior)]]:
        raise ValueError("DPF journal rows changed")
    captured = {}
    def save_heads(module,tensors,heads):
        captured.update({name:float(t.item()) for name,t in heads.items()})
    hook = estimator.model.register_forward_hook(save_heads)
    try:
        with history.open("a",encoding="utf8") as stream:
            for index,img in enumerate(images[len(prior):],len(prior)+1):
                captured.clear()
                path = ROOT/img["path"]
                check(path,img["image_sha256"])
                with Image.open(path) as raw:
                    try:
                        web = estimator.estimate(raw)
                    except RuntimeError:
                        if "mass" not in captured or math.isfinite(captured["mass"]) and captured["mass"]>0:
                            raise
                        web = None
                if not {"mass","calories"} <= captured.keys():
                    raise ValueError("Original network failed to produce both heads")
                if web and round(captured["mass"],1) != web["grams_estimate"]:
                    raise ValueError("Web result and native mass head differ")
                native = {k:(v if math.isfinite(v) else None) for k,v in captured.items()}
                fields = {k:v if v is not None and v>0 else None for k,v in (("grams",native["mass"]),("kcal",native["calories"]))}
                record = {"photo":img["photo"],"group":img["group"],"image_sha256":img["image_sha256"],"native_heads":native,**fields}
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                stream.flush()
                if index % 8==0 or index==len(images):print("DPF CPU",index,"/",len(images),flush=True)
    finally:
        hook.remove()
    lock_once(OUTPUT/"dpf_lock.json",{"device":str(estimator.device),"threads":torch.get_num_threads(),"photos":len(images),
              "predictions_sha256":digest(history),"protocol_sha256":digest(OUTPUT/"protocol.json"),
              "graph_sha256":GRAPH_SHA256,"checkpoint_sha256":WEIGHTS_SHA256})


def marker_value(markers, name):
    vals = [r["value"] for r in markers if r["marker"]==name]
    if not vals:
        return None,"absent"
    if len(vals)!=1:
        return None,"repeated"
    if vals[0] is None or not math.isfinite(vals[0]) or vals[0]<=0:
        return None,"nonpositive_or_nonfinite"
    return vals[0],"one_positive"


def locked_predictions():
    rules,images = plan()
    dpf_lock = read(OUTPUT/"dpf_lock.json")
    local_lock = read(LOCAL/"cafe2_lock.json")
    native_lock = read(NATIVE/"prediction_lock.json")
    check(OUTPUT/"dpf_predictions.jsonl",dpf_lock["predictions_sha256"])
    check(OUTPUT/"protocol.json",dpf_lock["protocol_sha256"])
    check(NATIVE/"predictions.jsonl",native_lock["sha256"])
    check(NATIVE/"protocol.json",native_lock["protocol"])
    check(LOCAL/"cafe2.json",local_lock["sha256"])
    check(CAFE/"photos.json",local_lock["inputs"])
    check(LOCAL/"model.json",local_lock["model"])
    check(EARLIER/"foodlmm_predictions.jsonl",read(EARLIER/"foodlmm_receipt.json")["sha256"])
    if dpf_lock["photos"]!=48 or dpf_lock["device"]!="cpu" or dpf_lock["threads"]!=2:
        raise ValueError("Unexpected DPF run conditions")
    expected = {r["photo"]:r for r in images}
    native={}
    for line in (NATIVE/"predictions.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row.get("cohort")!="cafe2":continue
        ident=row["photo"]
        if ident in native or ident not in expected or expected[ident]["image_sha256"]!=row["sha256"]:
            raise ValueError("FoodLMM Café2 image identity changed")
        native[ident]=row
    original={r["photo"]:r for line in (EARLIER/"foodlmm_predictions.jsonl").read_text().splitlines() if (r:=json.loads(line))}
    local={v["photo"]:v for v in read(LOCAL/"cafe2.json")}
    external={v["photo"]:v for line in (OUTPUT/"dpf_predictions.jsonl").read_text().splitlines() if (v:=json.loads(line))}
    if not expected.keys()==native.keys()==local.keys()==external.keys()==original.keys():
        raise ValueError("Native predictions lack one or more originally frozen image IDs")
    selection=read(LOCAL/"selection.json");model=read(LOCAL/"model.json")
    check(LOCAL/"train_oof.json",selection["oof_hash"])
    check(LOCAL/"selection.json",model["selection"])
    if selection["chosen"]!=model["best"]:
        raise ValueError("The chosen arm differs from the training-only decision")
    choices=selection["oof"]
    best=min(choices,key=lambda k:(choices[k]["criterion"],choices[k]["session_mass"],k))
    if best!=selection["chosen"]:raise ValueError("Training-based selection irreproducible")
    results={};counts={"grams":Counter(),"kcal":Counter()}
    for i,img in expected.items():
        loc,ext,vlm,old=local[i],external[i],native[i],original[i]
        if loc["sha256"]!=img["image_sha256"] or ext["image_sha256"]!=img["image_sha256"] or ext["group"]!=img["group"]:
            raise ValueError("Photograph or source group differs in another predictor")
        indexed=[{"marker":m["marker"],"token":m["token"],"grams":m["value"]} for m in vlm["markers"] if re.fullmatch(r"\[MASS\d+\]",m["marker"])]
        if not vlm["same_original_transcript_and_portions"] or vlm["raw_text"]!=old["raw_text"] or vlm["tokens"]!=old["tokens"] or indexed!=old["markers"]:
            raise ValueError("Replayed Q2 transcript does not match its sealed original")
        vals={}
        for field,tag,stored in (("grams","[MASS_TOTAL]","meal_g"),("kcal","[CAL_TOTAL]","meal_kcal")):
            val,reason=marker_value(vlm["markers"],tag)
            if val!=vlm[stored]:raise ValueError("Native FoodLMM single-marker numerical rule differs")
            counts[field][reason]+=1
            vals[field]=val
        if loc["selected"]!=best:raise ValueError("Selected FoodCal arm was not used")
        models={name:{k:value[k] for k in ("grams","kcal")} for name,value in loc["results"].items()}
        results[i]=models|{"dpf":{k:ext[k] for k in ("grams","kcal")},"foodlmm":vals}
    return rules,images,results,best,counts


def source_values(rules, images):
    import base64
    manifest = read(CAFE/"full_menu_lock.json")
    source = CAFE/"answer_key/full_menus.json"
    check(source,manifest["full_menu_key_sha256"])
    check(FOODS,manifest["ingredient_dictionary_sha256"])
    full=read(source)
    for path in (MENU,FOODS):
        obj=rules["upstream_source_objects"]["nutrition5k_dataset/"+path.relative_to(SOURCE).as_posix()]
        with path.open("rb") as stream:
            md5=base64.b64encode(hashlib.file_digest(stream,"md5").digest()).decode()
        if md5!=obj["md5Hash"] or path.stat().st_size!=int(obj["size"]):raise ValueError("Unverified Google metadata object")
    with FOODS.open(newline="") as stream:
        densities={int(r["id"]):float(r["cal/g"]) for r in csv.DictReader(stream)}
    groups={r["photo"]:r["group"] for r in images}
    values={}
    with MENU.open(newline="") as stream:
        for line,r in enumerate(csv.reader(stream),1):
            photo=r[0]
            if photo not in groups:continue
            if photo in values:raise ValueError("Duplicate official total")
            kcal,grams=map(float,r[1:3])
            if not all(math.isfinite(v) and v>=0 for v in (kcal,grams)):
                raise ValueError("Invalid source total")
            key=full[photo]
            checksum=hashlib.sha256(json.dumps(r,separators=(",",":")).encode()).hexdigest()
            if key["source_csv_row_sha256"]!=checksum or key["label_source_line"]!=line or key["published_total_grams"]!=grams:
                raise ValueError("Prior receipt and original total values disagree")
            stored={v["ingredient_id"]:v for v in key["ingredients"]}
            dietary=0.;recorded=0.;positive=0;uncounted=[]
            for j in range(6,len(r),7):
                idx=int(r[j].split("_")[1]);g=float(r[j+2]);source_kcal=float(r[j+3]);density=densities[idx]
                if g<=0:continue
                positive+=1
                if g!=stored[idx]["grams"] or density!=stored[idx]["kcal_per_g"]:
                    raise ValueError("Frozen positive measured portion changed")
                dietary+=g*density;recorded+=source_kcal
                if g*density>1 and source_kcal==0:uncounted.append(idx)
            if positive!=len(stored) or not math.isclose(key["reference_food_weighted_kcal"],dietary,rel_tol=1e-10):
                raise ValueError("Food-composition reconstruction differs")
            agree=kcal>0 and abs(kcal-dietary)<=max(1.,.01*dietary)
            values[photo]={"group":groups[photo],"official_mass_g":grams if grams>0 else None,
                    "official_energy_kcal":kcal if kcal>0 else None,"reported_total_kcal":kcal,
                    "ingredient_density_kcal":dietary,"official_positive_and_density_agree_kcal":kcal if agree else None,
                    "official_minus_reconstructed_kcal":kcal-dietary,"sum_reported_ingredient_kcal":recorded,
                    "positive_weight_ingredients":positive,"ingredients_with_positive_dictionary_energy_but_zero_row_kcal":uncounted,
                    "csv_line":line,"source_row_sha256":checksum}
    if groups.keys()!=values.keys():raise ValueError("Missing official Café 2 totals")
    return values


def summarize(values):
    if not values:return {"n":0,"mae":None,"bias":None,"median_abs_error":None,"p90_abs_error":None}
    z=np.asarray(values,dtype=float)
    return {"n":len(values),"mae":float(np.abs(z).mean()),"bias":float(z.mean()),"median_abs_error":float(np.median(np.abs(z))),
            "p90_abs_error":float(np.quantile(np.abs(z),.9))}


def paired_delta(rows, field, source, a, b):
    keep=[r for r in rows if r["truth"][source] is not None and r["predictions"][a][field] is not None and r["predictions"][b][field] is not None]
    if not keep:return {"n":0,"delta_mae":None,"lo_hi_95":None}
    groups=defaultdict(list)
    for r in keep:
        truth=r["truth"][source]
        delta=abs(r["predictions"][a][field]-truth)-abs(r["predictions"][b][field]-truth)
        groups[r["group"]].append(delta)
    ordered=[groups[k] for k in sorted(groups)]
    masses=np.array([sum(v) for v in ordered]);sizes=np.array([len(v) for v in ordered])
    pick=np.random.default_rng(SEED).integers(len(ordered),size=(10000,len(ordered)))
    resampled=masses[pick].sum(1)/sizes[pick].sum(1)
    return {"n":len(keep),"sessions":len(groups),"delta_mae":float(masses.sum()/sizes.sum()),
            "lo_hi_95":np.quantile(resampled,[.025,.975]).tolist() if len(groups)>2 else None}


def score():
    rules,images,pred,best,counts=locked_predictions()
    actual=source_values(rules,images)
    rows=[{"photo":r["photo"],"group":r["group"],"truth":actual[r["photo"]],"predictions":pred[r["photo"]]} for r in images]
    methods=tuple(rows[0]["predictions"])
    results={}
    for label,field in (("official_mass_g","grams"),("official_energy_kcal","kcal"),
                       ("official_positive_and_density_agree_kcal","kcal"),("ingredient_density_kcal","kcal")):
        eligible=[r for r in rows if r["truth"][label] is not None]
        shared=[r for r in eligible if all(r["predictions"][m][field] is not None for m in (best,"dpf","foodlmm"))]
        sets={}
        for mode,group in (("all_eligible",eligible),("three_model_intersection",shared)):
            metrics={}
            for m in methods:
                e=[r["predictions"][m][field]-r["truth"][label] for r in group if r["predictions"][m][field] is not None]
                metrics[m]=summarize(e)
            comparisons={a+"_minus_"+b:paired_delta(group,field,label,a,b) for a,b in ((best,"dpf"),(best,"foodlmm"),("dpf","foodlmm"),(best,"median"))}
            sets[mode]={"photos":len(group),"methods":metrics,"paired":comparisons,"ids":[r["photo"] for r in group]}
        results[label]=sets
    source_meta={"official_mass_eligible":sum(v["official_mass_g"] is not None for v in actual.values()),
          "official_positive_kcal":sum(v["official_energy_kcal"] is not None for v in actual.values()),
          "zero_official_kcal_with_positive_reconstruction":sum(v["reported_total_kcal"]==0 and v["ingredient_density_kcal"]>0 for v in actual.values()),
          "positive_official_kcal_agrees_with_density":sum(v["official_positive_and_density_agree_kcal"] is not None for v in actual.values()),
          "missing_ingredient_energies_despite_positive_source_density":sum(len(v["ingredients_with_positive_dictionary_energy_but_zero_row_kcal"]) for v in actual.values()),
          "all_reconstructed_mean_kcal":float(np.mean([v["ingredient_density_kcal"] for v in actual.values()])),
          "positive_official_vs_reconstructed_mae":summarize([v["official_minus_reconstructed_kcal"] for v in actual.values() if v["official_energy_kcal"] is not None])}
    write_new(OUTPUT/"scored_rows.json",rows)
    write_new(OUTPUT/"results.json",{"primary":best,"all_photos":len(rows),"source_quality":source_meta,
              "foodlmm_native_total_tokens":{k:dict(v) for k,v in counts.items()},"results":results,
              "predictions":{"foodlmm_sha256":digest(NATIVE/"predictions.jsonl"),"dpf_sha256":digest(OUTPUT/"dpf_predictions.jsonl"),
                             "foodcal_cafe2_sha256":digest(LOCAL/"cafe2.json")},"scored_source_sha256":digest(OUTPUT/"scored_rows.json")})
    print(json.dumps(source_meta,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","dpf","score"))
    {"freeze":freeze,"dpf":dpf,"score":score}[cli.parse_args().phase]()
