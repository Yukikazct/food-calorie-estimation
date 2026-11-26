"""Compare fixed FoodCal and Food-R1 ingredients on the same Café 2 scans viewed by two cameras."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from prepare_food_r1_referred_ingredients import make_prompt
from prepare_named_rgb_mass import digest, read, write_new
from prepare_nutrition5k_cafe2_named import MANIFEST, MODEL, SIDE, TRAIN, overlap, views
from prepare_nutrition5k_mass import PREFIX, download_object, list_objects, verify_object
from replay_nutrition5k_side_named_ensemble import lock_once
from score_nutrition5k_external_named import BAND, clustered, fraction
from study_named_mass_ensemble import OUT as FIT, load_public, predict_public

ROOT = Path(__file__).resolve().parents[1]
CAFE = ROOT / "runs/nutrition5k_cafe2_external_v1"
OVER = ROOT / "runs/nutrition5k_cafe2_named_ensemble_v1"
OUT = ROOT / "runs/nutrition5k_cafe2_paired_angle_v1"
VIDEOS = ROOT / "data/raw/nutrition5k_cafe2_paired_angle_v1"
FRAMES = ROOT / "data/processed/nutrition5k_cafe2_paired_angle_v1"


def plan():
    ids = [r["photo"] for r in read(CAFE / "photos.json")]
    if len(ids)!=48 or len(set(ids))!=48:
        raise ValueError("Changed first Café2 sample")
    objects = list_objects(PREFIX+"imagery/side_angles/dish_157")
    available = {r["name"].rsplit("/",2)[-2]:r for r in objects if r["name"].endswith("/camera_A.h264")}
    picked = {i:available[i] for i in ids if i in available}
    OUT.mkdir(exist_ok=True)
    write_new(OUT / "source_objects.json",picked)
    dependencies=(Path(__file__),CAFE/"queries.json",CAFE/"photos.json",OVER/"prediction_lock.json",FIT/"selection.json",
                  FIT/"protocol.json",BAND/"calibration.json",MODEL/"model.json",MANIFEST,SIDE,TRAIN,
                  ROOT/"scripts/prepare_nutrition5k_cafe2_named.py",ROOT/"scripts/prepare_nutrition5k_mass.py",
                  ROOT/"scripts/study_named_mass_ensemble.py",ROOT/"scripts/score_nutrition5k_external_named.py")
    write_new(OUT / "protocol.json",{
       "scope":"Post-overhead-analysis repeated-measures camera sensitivity. Retain every one of the original 48 independent Café2 scans with an officially listed camera-A side video, provided its first decoded frame passes the historical/within-side exact, decoded and three-view dHash screens. Same plate, weighed portion, group, queried name and trained weights on both views. Images are from a paired camera, not new independent plates.",
       "sampling":"Enumerate the entire published dish_157 side-video prefix. Freeze camera A and the very first decoded video frame. No averaging, choice of camera/instant, visibility selection, new food labels, depth, reference card, other images, or overhead estimate given to the side-view estimator. Do not fill missing A videos from B/C/D. Retain all three names, including out-of-local-vocabulary ones. Record actual Google object hashes and compare both methods only on identical targets.",
       "comparison":"Apply the prior Café1-trained 75% public mixture, raw settings and training-only interval calibration, without using Café2 outcomes to choose parameters. Report paired side-minus-overhead gram/kcal absolute errors and absolute prediction change, same-photo rank strata and vocabulary subgroups. Bootstrap complete paired scan sessions 10,000 times. Test whether the earlier calibration actually covers the same portion at both angles.",
       "timing":"This paired-camera extension was planned after the original overhead Café2 result and the separate Café1 side scores were known. It was fixed before running a predictor on these Café2 side views. Use for controlled sensitivity, not a new prospective external population.",
       "eligible_before_pixel_checks":len(picked),"missing_camera_a":[i for i in ids if i not in picked],"video_bytes":sum(int(r["size"]) for r in picked.values()),
       "all_source_side_objects":len(objects),"objects_sha256":digest(OUT/"source_objects.json"),
       "hashes":{str(p.relative_to(ROOT)):digest(p) for p in dependencies}})


def checked_plan():
    settings = read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in settings["hashes"].items()) or digest(OUT/"source_objects.json")!=settings["objects_sha256"]:
        raise ValueError("Paired camera sample or settings changed")
    return settings


def frame(item):
    ident,obj=item
    video=download_object(obj,VIDEOS)
    if not verify_object(video,obj):
        raise ValueError("Unverified Google source video")
    cap=cv2.VideoCapture(str(video))
    try:
        success,bgr=cap.read()
    finally:
        cap.release()
    if not success or bgr.dtype!=np.uint8 or bgr.ndim!=3:
        raise ValueError("Invalid first decoded frame")
    target=FRAMES/(ident+".png")
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if target.exists():
        with Image.open(target) as im:
            if not np.array_equal(np.asarray(im.convert("RGB")),rgb):
                raise ValueError("Changed extracted frame")
    else:
        Image.fromarray(rgb).save(target)
    return ident,{"path":str(target.relative_to(ROOT)),"image_sha256":digest(target),
                  "video_path":str(video.relative_to(ROOT)),"video_sha256":digest(video),"google_md5":obj["md5Hash"]}


def fetch():
    checked_plan()
    FRAMES.mkdir(parents=True,exist_ok=True)
    objects=read(OUT/"source_objects.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts=dict(pool.map(frame,objects.items()))
    write_new(OUT/"video_receipts.json",receipts)
    with MANIFEST.open(newline="") as stream:
        seen=[(r["dish_id"],ROOT/r["image_path"],r["sha256"]) for r in csv.DictReader(stream)]
    seen.extend((r["id"],ROOT/r["path"],r["image_sha256"]) for r in read(SIDE)["sample"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        history=dict(pool.map(lambda x:(x[0],views(x[1],x[2])),seen))
    accepted={}
    exclusions={}
    photos=read(CAFE/"photos.json")
    for old in photos:
        ident=old["photo"]
        if ident not in receipts:continue
        rec=receipts[ident]
        signature=views(ROOT/rec["path"],rec["image_sha256"])
        hit=next(((n,reason) for n,v in history.items() if (reason:=overlap(signature,v))),None)
        if hit:
            exclusions[ident]={"matching_scan":hit[0],"match_type":hit[1]}
            continue
        accepted[ident]={k:old[k] for k in ("photo","group")}|{k:rec[k] for k in ("path","image_sha256")}
        history["accepted_side/"+ident]=signature
    jobs=[]
    for q in read(CAFE/"queries.json"):
        if q["photo"] in accepted:
            img=accepted[q["photo"]]
            job=make_prompt(q["query_id"],q["photo"],q["group"],img["path"],img["image_sha256"],q["target_name"])
            if (job["prompt"],job["system"])!=(q["prompt"],q["system"]):
                raise ValueError("The twin photograph must use the identical text")
            jobs.append(job)
    write_new(OUT/"photos.json",list(accepted.values()))
    write_new(OUT/"queries.json",jobs)
    write_new(OUT/"input_lock.json",{"photos":len(accepted),"queries":len(jobs),"historical_comparators":len(seen),
              "excluded":exclusions,"video_receipts_sha256":digest(OUT/"video_receipts.json"),"photos_sha256":digest(OUT/"photos.json"),
              "queries_sha256":digest(OUT/"queries.json"),"protocol_sha256":digest(OUT/"protocol.json")})


def jobs():
    lock=read(OUT/"input_lock.json")
    for k,p in (("queries_sha256","queries.json"),("photos_sha256","photos.json"),("protocol_sha256","protocol.json")):
        if digest(OUT/p)!=lock[k]:raise ValueError("Paired input lock mismatch")
    return read(OUT/"queries.json")


def local_predict():
    import torch
    from infer_nutrition5k_single_rgb import load_model,one
    inputs=jobs()
    config,model,encoder=load_model("cpu")
    known={n:k for k,n in enumerate(config["names"])}
    grouped=defaultdict(list)
    for target in inputs:grouped[target["photo"]].append(target)
    torch.set_num_threads(2)
    result={}
    with torch.inference_mode():
        for targets in grouped.values():
            q=targets[0]
            path=ROOT/q["path"]
            if digest(path)!=q["image_sha256"]:raise ValueError("Side raw pixels changed")
            with Image.open(path) as im:
                prediction,_=one(im.convert("RGB"),encoder,model,"cpu")
            for targ in targets:
                n=targ["target_name"]
                result[targ["query_id"]]=float(prediction[known[n]]) if n in known else None
    write_new(OUT/"local_predictions.json",result)
    write_new(OUT/"local_lock.json",{"sha256":digest(OUT/"local_predictions.json"),"covered":sum(g is not None for g in result.values()),"targets":len(result),
              "head_sha256":config["head_sha256"],"input_lock_sha256":digest(OUT/"input_lock.json")})


def public_predict():
    checked_plan()
    inputs=jobs()
    local=read(OUT/"local_predictions.json")
    if digest(OUT/"local_predictions.json")!=read(OUT/"local_lock.json")["sha256"]:
        raise ValueError("Local side predictions changed")
    selected=read(FIT/"selection.json")
    w=selected["public_fraction"]
    settings=read(FIT/"protocol.json")
    plan={"fraction":w,"settings_sha256":digest(FIT/"protocol.json"),"weight_selection_sha256":digest(FIT/"selection.json"),"inputs_sha256":digest(OUT/"queries.json")}
    lock_once(OUT/"generation_plan.json",plan)
    path=OUT/"predictions.jsonl"
    rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["query_id"] for r in rows]!=[q["query_id"] for q in inputs[:len(rows)]]:
        raise ValueError("Invalid partial paired-angle journal")
    if len(rows)<len(inputs):
        model,processor,mx=load_public()
        with path.open("a",encoding="utf8") as stream:
            for i,q in enumerate(inputs[len(rows):],len(rows)+1):
                rec=predict_public(q,model,processor,mx,settings)
                a=local[q["query_id"]];b=rec["public_g"]
                record={k:q[k] for k in ("query_id","photo","group","target_name")}
                record.update(food_r1=b,local=a,ensemble=fraction(a,b,w),raw=rec["raw"])
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                stream.flush()
                if i%12==0 or i==len(inputs):print(i,"/",len(inputs),flush=True)
    lock_once(OUT/"prediction_lock.json",{"predictions_sha256":digest(path),"generation_plan_sha256":digest(OUT/"generation_plan.json"),
              "queries":len(inputs),"photos":len({r["photo"] for r in inputs})})


def score():
    from replay_referred_portion_prompt import parse
    spec=read(OUT/"prediction_lock.json")
    if digest(OUT/"predictions.jsonl")!=spec["predictions_sha256"] or digest(OUT/"generation_plan.json")!=spec["generation_plan_sha256"]:
        raise ValueError("Unsealed paired-angle estimates")
    over_path=OVER/"independent_named_score_rows.json"
    if digest(over_path)!=read(OVER/"independent_named_score.json")["scored_rows_sha256"]:raise ValueError("Overhead source changed")
    overhead={r["query_id"]:r for r in read(over_path)}
    side=[json.loads(s) for s in (OUT/"predictions.jsonl").read_text().splitlines()]
    inputs=jobs()
    if [v["query_id"] for v in side] != [q["query_id"] for q in inputs]:
        raise ValueError("Measured and predicted populations differ")
    blend=read(FIT/"selection.json")["public_fraction"]
    cal=read(BAND/"calibration.json")
    rows=[]
    for q,s in zip(inputs,side,strict=True):
        o=overhead[q["query_id"]]
        if (s["photo"],s["target_name"],s["group"])!=(o["photo"],o["name"],o["group"]) or s["food_r1"]!=parse(s["raw"]):
            raise ValueError("Paired target or response differs")
        if s["ensemble"]!=fraction(s["local"],s["food_r1"],blend):raise ValueError("Changed paired-angle mixture")
        rows.append({"photo":o["photo"],"group":o["group"],"name":o["name"],"rank":o["rank"],"grams":o["grams"],"density":o["kcal_per_g"],
                     "overhead":{k:o["point"][k] for k in ("local","ensemble","food_r1")},"side":{k:s[k] for k in ("local","ensemble","food_r1")}})
    summary={}
    for subset in ("all","supported","unsupported","rank_1","rank_2","rank_3"):
        if subset.startswith("rank_"): selected=[r for r in rows if r["rank"]==int(subset[-1])]
        elif subset=="supported": selected=[r for r in rows if r["overhead"]["local"] is not None]
        elif subset=="unsupported": selected=[r for r in rows if r["overhead"]["local"] is None]
        else:selected=rows
        methods={}
        for m in ("local","food_r1","ensemble"):
            data=defaultdict(list)
            for r in selected:
                a,b=r["overhead"][m],r["side"][m]
                if a is None or b is None:continue
                ea,eb=abs(a-r["grams"]),abs(b-r["grams"])
                exposure={}
                for k,v in (("overhead",a),("side",b)):
                    source=m
                    if m=="ensemble" and r[k]["local"] is None: source="food_r1"
                    elif m=="ensemble" and r[k]["food_r1"] is None: source="local"
                    radius=cal["bands"][source]["log_radius"]
                    exposure[k]=abs(np.log((r["grams"]+1.)/(v+1.)))<=radius
                values={"overhead_g_mae":ea,"side_g_mae":eb,"side_minus_overhead_abs_g":eb-ea,
                        "overhead_weight_induced_kcal":ea*r["density"],"side_weight_induced_kcal":eb*r["density"],
                        "side_minus_overhead_abs_kcal":(eb-ea)*r["density"],"paired_absolute_change_g":abs(b-a),
                        "overhead_band_coverage":float(exposure["overhead"]),"side_band_coverage":float(exposure["side"]),
                        "side_minus_overhead_coverage":int(exposure["side"])-int(exposure["overhead"])}
                for key,val in values.items(): data[key].append((r["group"],val))
            methods[m]={k:clustered(v) for k,v in data.items()}
        summary[subset]={"n":len(selected),"sessions":len({r["group"] for r in selected}),"methods":methods}
    write_new(OUT/"paired_rows.json",rows)
    write_new(OUT/"paired_results.json",{"prediction_lock_sha256":digest(OUT/"prediction_lock.json"),"overhead_source_sha256":digest(over_path),
              "paired_rows_sha256":digest(OUT/"paired_rows.json"),"results":summary})
    print(json.dumps(summary["all"]["methods"].get("ensemble",{}),indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    phases={"plan":plan,"fetch":fetch,"local":local_predict,"public":public_predict,"score":score}
    cli.add_argument("phase",choices=phases)
    phases[cli.parse_args().phase]()
