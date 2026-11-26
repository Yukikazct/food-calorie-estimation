"""Score unlabelled individual market-study photographs through the existing local open-food HTTP workflow."""
import argparse
import base64
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from replay_fpb_open_web import references
from prepare_clip_named_portions import digest, read, write

OUT=ROOT/"runs/market_open_web_nutrients_2024_v1"
DOI="10.3390/nu16152573"
CORE=("foodcal/open_food.py","foodcal/instance_mass.py","foodcal/fpb.py","foodcal/fused_portion.py",
      "foodcal/nutrition.py","scripts/replay_fpb_open_web.py")
METHODS=("original","fusion")
RULES=("unique_entry","first_displayed_entry")


def freeze(output):
    output.mkdir(parents=True,exist_ok=True)
    path=output/"protocol.json"
    config={"study_doi":DOI,"question":"Can the unchanged local open-food product offer a sourced confirmable complete candidate-meal "
            "energy estimate on the very same meal photos as the published commercial-app study?",
            "blind_input":"Accept only unlabelled photo case ID, file path and SHA-256. The model receives only original image bytes, "
            "the existing static open-food prompt and the current output for that image. Never supply article menu, participant intake, "
            "dish labels, true weight, energy or app results to recognition, selection or imputation. No resizing, cropping or replacement.",
            "source_policy":"Report provenance of the matched study photo and whether it is identical to the original commercial input "
            "separately. Count all study cases at final comparison, including unavailable input, no output and partial results. Only "
            "directly accessible identical inputs support commercial-product paired accuracy. Unknown reference or unavailable app "
            "per-photo value cannot be imputed from aggregate statistics.",
            "operation":"Use real /api/detect in open_food mode. Record the complete response, removing only transient request keys. "
            "Capture exact-name menu buttons plus same-name course menu entries in the existing display order. Normalization is the "
            "unchanged 85-image helper. Store all eligible IDs. Report both unique matching entry and first same-name entry (secondary). "
            "A unique entry need not mean only one source URL or one recipe; count these separately. On the fixed chosen entry record "
            "original FPB and, if allowed by the server's unique match key, the opt-in frozen 25/75 comparison output. Test script "
            "simulates accepting the displayed one-decimal weight and explicitly confirming; never impersonate a user or save the meal.",
            "aggregates":"Primary unique entries. For both original and opted-in fusion compute source-based meal via real /api/estimate-meal "
            "only if some displayed regions have adopted grams. Other visible regions are excluded with a reason. No listed region, "
            "no valid weight/entry or error = no output, never zero. Partial = at least one changeable estimate but any unresolved/excluded "
            "or truncated detection. Candidate-complete = at least one region; no truncation; every displayed region adopted, server "
            "returns a complete meal. This cannot establish extra unrecognized dishes. A full actual-plate comparison additionally "
            "requires independent post-lock review that the returned candidates correspond to the actual plate. Preserve ranges; "
            "only equal lower/upper bounds count as a scalar comparable with a scalar app result. Never subtract an incomplete total "
            "from a full-plate reference as an accuracy comparison.",
            "timing":"One attempt per route per case. Preserve actual HTTP, errors and elapsed times. Treat a response later than the "
            "browser's 90 second wait as an unavailable step for that case. No candidate-based or result-based retry. Explicit manual "
            "restart may resume only fully unprocessed cases and retains sealed prior per-case outputs.",
            "source_hashes":{p:digest(ROOT/p) for p in CORE},"runner_sha256":digest(Path(__file__).resolve())}
    config["created_utc"]=read(path)["created_utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    write(path,config)


def manifest(source,output):
    proto=read(output/"protocol.json")
    listing=read(source)
    rows=listing["photos"] if isinstance(listing,dict) else listing
    if not isinstance(rows,list) or not rows:
        raise ValueError("Supply a nonempty list of study photos.")
    entries=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)-{"case_id","id","path","sha256"}:
            raise ValueError("Blind manifest rows accept only opaque id, path and sha256.")
        path=Path(row["path"])
        if not path.is_absolute():
            path=ROOT/path
        if digest(path)!=row.get("sha256"):
            raise ValueError("Study photograph digest mismatch.")
        key=row.get("case_id",row.get("id"))
        if not isinstance(key,str) or not key.isascii() or not key.replace("-","").replace("_","").isalnum() or len(key)>64:
            raise ValueError("Supply opaque ASCII case IDs.")
        entries.append({"case_id":key,"path":str(path.resolve().relative_to(ROOT)),"sha256":row["sha256"]})
    if len({r["case_id"] for r in entries})!=len(entries):
        raise ValueError("Duplicate study case ID.")
    write(output/"blind_inputs.json",{"photos":entries,"protocol_sha256":digest(output/"protocol.json"),
                                      "source_manifest_sha256":digest(source),"study_doi":proto["study_doi"]})


def post(url,path,payload,token):
    req=urllib.request.Request(url+path,data=json.dumps(payload).encode(),headers={
        "Content-Type":"application/json","X-Food-Token":token})
    begin=time.monotonic()
    try:
        with urllib.request.urlopen(req,timeout=100) as response:
            data=json.load(response); status=response.status
    except urllib.error.HTTPError as exc:
        status=exc.code
        data=json.load(exc)
    except (urllib.error.URLError,socket.timeout,TimeoutError,ConnectionError) as exc:
        status=None; data={"error":type(exc).__name__}
    elapsed=time.monotonic()-begin
    return {"http_status":status,"elapsed_seconds":elapsed,"within_browser_timeout":elapsed<=90,"data":data}


def passed(response):
    return response["http_status"]==200 and response["within_browser_timeout"]


def read_grams(region,method):
    mass=region["detection"].get("mass_estimate")
    if method=="original":
        return mass["grams_estimate"] if mass else None
    result=region.get("fusion_call")
    return result["data"]["estimated_g"] if result and passed(result) else None


def displayed_grams(value):
    if not isinstance(value,(int,float)) or not 0<value<=5000:
        return None
    # Match JavaScript Number.toFixed(1) on the actual binary input, including positive ties.
    grams=float(Decimal.from_float(float(value)).quantize(Decimal(".1"),rounding=ROUND_HALF_UP))
    return grams if grams>0 else None


def make_meal(regions,method,rule):
    items=[]
    for observed in regions:
        r=observed["detection"]; rid=r["id"]; choices=observed["candidate_entry_ids"]
        grams=displayed_grams(read_grams(observed,method))
        same_entry=bool(choices) and (rule=="first_displayed_entry" or len(choices)==1)
        if grams is not None and same_entry:
            items.append({"id":rid,"region_ids":[rid],"class_name":choices[0],"grams":grams,"confirmed":True})
        else:
            items.append({"id":rid,"region_ids":[rid],"status":"excluded","reason":"pending_weighing"})
    return items


def meal_summary(receipt,detected_count,truncated):
    if receipt is None or not passed(receipt):
        return {"state":"no_output","included":0,"visible_unestimated":detected_count,"scalar_kcal":None}
    meal=receipt["data"]
    included=len(meal["items"])
    complete=included>0 and included==detected_count and not truncated and not meal["is_partial"]
    low,high=meal["kcal_low"],meal["kcal_high"]
    return {"state":"candidate_complete" if complete else "partial","included":included,"visible_unestimated":detected_count-included,
            "total_low_kcal":low,"total_high_kcal":high,"scalar_kcal":low if low==high else None,
            "source_url_counts":[len(set(item["sources"])) for item in meal["items"]],
            "reference_counts":[item["reference_count"] for item in meal["items"]]}


def run_case(row,url,info):
    path=ROOT/row["path"]; image=path.read_bytes()
    if sha256(image).hexdigest()!=row["sha256"]:
        raise ValueError("Source photograph changed")
    with Image.open(path) as picture:
        size=list(picture.size)
    base={"case_id":row["case_id"],"image_sha256":row["sha256"],"file_size":len(image),"dimensions":size}
    if len(image)>8_000_000 or min(size)<1 or size[0]*size[1]>20_000_000:
        return base|{"upload_error":"Outside normal web upload limits","regions":[],"meals":{}}
    encoded=base64.b64encode(image).decode()
    det=post(url,"/api/detect",{"profile":"open_food","image":encoded},info["token"])
    raw=det["data"]
    regions=[]
    truncated=raw.get("selection",{}).get("truncated",False)
    for r in raw.get("regions",[]):
        key=r.pop("fused_match_key",None)
        matched=bool(r.get("mass_estimate"))
        choices=list(dict.fromkeys(references(r["detected_name"],info)))
        region={"detection":r,"fpb_raw_match":matched,"unique_fusion_key":bool(key),"candidate_entry_ids":choices,
                "unique_nutrition_entry":len(choices)==1}
        if passed(det) and key and choices:
            fused=post(url,"/api/compare-fused-portion",{"image":encoded,"match_key":key,
                       "region_id":r["id"],"class_name":choices[0]},info["token"])
            if passed(fused):
                data=fused["data"]
                assert data["confirmed"] is False and data["region_id"]==r["id"] and data["class_name"]==choices[0]
                assert data["original_g"]==r["mass_estimate"]["grams_estimate"]
            region["fusion_call"]=fused
        regions.append(region)
    incomplete_matching=any(r["fpb_raw_match"] and not r["unique_fusion_key"] for r in regions)
    meals={}; cache={}
    for rule in RULES:
        for method in METHODS:
            choices=make_meal(regions,method,rule)
            query_key=json.dumps(choices,sort_keys=True)
            if query_key not in cache:
                cache[query_key]=(post(url,"/api/estimate-meal",{"items":choices},info["token"])
                                  if passed(det) and any(item.get("confirmed") for item in choices) else None)
            rec=cache[query_key]
            meals[rule+"/"+method]={"summary":meal_summary(rec,len(regions),truncated or incomplete_matching),"response":rec,
                                    "simulated_confirmed_entries":[i for i in choices if i.get("confirmed")]}
    return base|{"detection_call":det,"regions":regions,"meals":meals,"detected_candidates":len(regions),
                 "known_truncated_open_list":truncated,"matched_region_without_complete_authority":incomplete_matching}


def run(url,output):
    resolved=urllib.parse.urlsplit(url)
    if resolved.scheme!="http" or resolved.hostname not in {"127.0.0.1","localhost","::1"}:
        raise ValueError("Only the local food application may receive the photographs.")
    spec=read(output/"protocol.json"); inputs=read(output/"blind_inputs.json")
    if spec["runner_sha256"]!=digest(Path(__file__).resolve()) or any(digest(ROOT/k)!=v for k,v in spec["source_hashes"].items()):
        raise ValueError("Frozen inference or evaluation code changed.")
    if inputs["protocol_sha256"]!=digest(output/"protocol.json"):
        raise ValueError("Manifest belongs to another protocol.")
    info=json.load(urllib.request.urlopen(url+"/api/info",timeout=10))
    if not info["open_food_recognizer"]["ready"] or not info["instance_mass_model"]["fused_portion_available"]:
        raise ValueError("The real open-food and fusion models must be installed.")
    records=output/"cases"; records.mkdir(exist_ok=True)
    signatures={}
    for row in inputs["photos"]:
        path=records/(row["case_id"]+".json")
        if not path.exists():
            result=run_case(row,url,info)
            result["implementation_sha256"]=info.get("instance",{}).get("implementation_sha256")
            write(path,result)
        result=read(path)
        if result["image_sha256"]!=row["sha256"]:
            raise ValueError("A case ID collides with an earlier photograph.")
        signatures[row["case_id"]]=digest(path)
        print("Sealed",row["case_id"],flush=True)
    write(output/"lock.json",{"inputs_sha256":digest(output/"blind_inputs.json"),"protocol_sha256":digest(output/"protocol.json"),
                             "case_sha256":signatures,"menu_weight_or_calorie_answer_inputs":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","manifest","run"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--url")
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.output)
    elif args.phase=="manifest":
        if args.manifest is None:
            parser.error("--manifest is required")
        manifest(args.manifest,args.output)
    else:
        if not args.url:
            parser.error("--url is required")
        run(args.url.rstrip("/"),args.output)
