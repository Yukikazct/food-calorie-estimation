"""Submit the native FPB menu's full sealed cohort to the live meal calculator, then check coverage."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import urllib.request

from replay_fpb_open_web import COHORT, EXPECTED, ROOT, references
from replay_market_open_web import displayed_grams, post
from score_fpb_all_dishes import checked_predictions, indexed
from study_fpb_detected_mass import DETECTOR, external_rows, match, read
from verify_fpb_web_fusion import checked_archive, store
from foodcal.runtime import file_sha256

DEFAULT = ROOT/"runs/fpb_menu_energy_coverage_v1"
HTTP = ROOT/"runs/fpb_menu_web_v1/http_final"


def collect(url, out, web):
    plan,detected = checked_predictions(web)
    if plan["cohort_sha256"] != EXPECTED or file_sha256(COHORT) != EXPECTED:
        raise ValueError("Sealed RGB-only cohort differs")
    images = {r["photo"]:r for r in read(COHORT)["cohort"]}
    indexed(detected,images)
    with urllib.request.urlopen(url+"/api/info",timeout=15) as resp:
        info=json.load(resp)
    if info["instance"]["implementation_sha256"] != plan["implementation_sha256"]:
        raise ValueError("Estimator and sealed menu application versions differ")
    out.mkdir(parents=True,exist_ok=False)
    store(out/"protocol.json",{"detector_predictions_sha256":file_sha256(web/"predictions.json"),
        "detector_lock_sha256":file_sha256(web/"lock.json"),"implementation_sha256":plan["implementation_sha256"],
        "source_matcher_sha256":file_sha256(ROOT/"scripts/replay_fpb_open_web.py"),"study_sha256":file_sha256(Path(__file__)),
        "source_rule":"First exact same-name returned by frozen references(). Browser one-decimal fused weight; simulate explicit confirmation "
            "for that candidate only. All other detected candidates remain excluded. POST each full menu once. For zero detections submit "
            "an empty list as an intentional API boundary check and expect HTTP 400. Never invent an item. No source annotations during requests.",
        "matching":"Exact FPB class and IoU >= 0.50, one-to-one, maximize cardinality then IoU before examining weight or source. "
            "Primary coverage: positive weighed target with matching box and class plus confirmed weight and sourced calorie reference. "
            "Separately count perfect detection of all annotated boxes without extras; photoreference conversion uses shared density only."})
    records=[]
    for row in detected:
        refs=[]
        items=[]
        for i,region in enumerate(row["regions"]):
            rid=f"r{i+1}"
            choices=list(dict.fromkeys(references(region["detected_name"],info)))
            grams=displayed_grams(region["estimated_g"])
            item={"id":rid,"region_ids":[rid]}
            if choices and grams is not None:
                item.update(class_name=choices[0],grams=grams,confirmed=True)
            else:
                item.update(status="excluded",reason="nutrition_source_pending" if not choices else "pending_weighing")
            refs.append(choices)
            items.append(item)
        response=post(url,"/api/estimate-meal",{"items":items},info["token"])
        body=response["data"]
        if not items:
            if response["http_status"] != 400 or "请提供1至" not in body.get("error",""):
                raise ValueError("Empty-menu boundary changed")
            state="no_detections"
        else:
            if response["http_status"] != 200 or not response["within_browser_timeout"]:
                raise ValueError(f"Valid menu failed: {row['photo']}")
            expected={item["id"]:item for item in items if item.get("confirmed")}
            emitted={r["id"]:r for r in body["items"]}
            if set(expected)!=set(emitted) or len(expected)!=body["estimated_count"] or len(items)-len(expected)!=body["excluded_count"]:
                raise ValueError("Confirmed items or exclusions changed")
            if any(r["class_name"]!=expected[rid]["class_name"] or r["grams"]!=expected[rid]["grams"]
                   or not r["sources"] or not r["reference_count"] for rid,r in emitted.items()):
                raise ValueError("Class, weight or nutritional source differs from the submitted item")
            if not expected:
                if body["kcal_low"] is not None or body["kcal_high"] is not None:
                    raise ValueError("Empty estimate has calories")
                state="no_sourced_candidate"
            elif body["is_partial"] or row["selection"]["truncated"]:
                state="partial"
            else:
                state="all_candidates_sourced"
        records.append({"photo":row["photo"],"sha256":row["sha256"],"candidate_references":refs,"sent":items,
                        "state":state,"http_status":response["http_status"],"returned":body})
    store(out/"responses.json",records)
    store(out/"lock.json",{"protocol_sha256":file_sha256(out/"protocol.json"),"responses_sha256":file_sha256(out/"responses.json")})


def score(out,web):
    protocol,lock=read(out/"protocol.json"),read(out/"lock.json")
    if (file_sha256(out/"protocol.json")!=lock["protocol_sha256"] or file_sha256(out/"responses.json")!=lock["responses_sha256"] or
            file_sha256(web/"predictions.json")!=protocol["detector_predictions_sha256"]):
        raise ValueError("Sealed input or response changed")
    _,predictions=checked_predictions(web)
    archive=checked_archive()
    truth={r["photo"]:r for r in read(archive)}
    names={int(k):v for k,v in read(DETECTOR/"config.json")["id2label"].items()}
    source=indexed(list(external_rows(names)),truth)
    if any(source[k]["truth"] != r["truth"] for k,r in truth.items()):
        raise ValueError("Archived annotations differ from upstream class/box/weight rows")
    records=indexed(read(out/"responses.json"),truth)
    detected=indexed(predictions,truth)
    totals=Counter()
    cohort=Counter()
    sources=defaultdict(Counter)
    portions=[]
    photos=[]
    for name,row in detected.items():
        target=truth[name]["truth"]
        regions=row["regions"]
        pairs=match(target,regions)
        assignment={p["guess"]:p for p in pairs}
        receipt=records[name]
        sent=receipt["sent"]
        included={r["id"]:r for r in receipt["returned"].get("items",[])}
        state=receipt["state"]
        cohort[state]+=1
        npositive=sum(t["measured_grams"] is not None for t in target)
        mpos=0
        accepted_pos=0
        for j,r in enumerate(regions):
            proposal=assignment.get(j)
            target_item=target[proposal["truth"]] if proposal is not None else None
            actual=target_item["measured_grams"] if target_item else None
            mpos+=actual is not None
            rid=sent[j]["id"]
            if rid not in included:
                continue
            item=included[rid]
            category="positive_match" if actual is not None else "unknown_weight_match" if target_item else "unmatched"
            accepted_pos+=actual is not None
            sources[r["detected_name"]][category]+=1
            # These are equivalent-recipe energy references, not independent FPB calorie measurements.
            entry={"photo":name,"region_index":j,"class_name":r["detected_name"],"class_id":r["source_class_id"],
                   "target_index":proposal["truth"] if proposal else None,"iou":proposal["iou"] if proposal else None,
                   "reference":item["class_name"],"accepted_g":item["grams"],"source_grams":actual,
                   "reference_count":item["reference_count"],"source_urls":item["sources"],"category":category,
                   "kcal_low":item["kcal_low"],"kcal_high":item["kcal_high"]}
            portions.append(entry)
        candidates_full=(state=="all_candidates_sourced")
        exact_all=len(target)>0 and len(pairs)==len(target)==len(regions)
        exact_pos_sourced=(npositive>0 and npositive==len(target) and accepted_pos==len(target)==len(included))
        no_extra_candidates=exact_all and exact_pos_sourced
        photo_counts={"annotations":len(target),"weighed":npositive,"predictions":len(regions),"same_class_iou_matches":len(pairs),
            "matched_weighed":mpos,"unmatched_predictions":len(regions)-len(pairs),"unmatched_annotations":len(target)-len(pairs),
            "sourced":len(included),"sourced_matched_weighed":accepted_pos,"candidate_complete":int(candidates_full),
            "untruncated":int(not row["selection"]["truncated"]),"perfect_detection":int(exact_all),"photos_with_correct_sourced_item":int(accepted_pos>0),
            "all_truth_items_sourced_without_false_inclusions":int(exact_pos_sourced),
            "perfect_detection_and_complete_sourced_weighed_plate":int(no_extra_candidates)}
        totals.update(photo_counts)
        photos.append({"photo":name,"state":state,**photo_counts})
    valid=[r for r in portions if r["source_grams"] is not None]
    if len(records)!=85 or sum(cohort.values())!=85 or len(valid)!=totals["sourced_matched_weighed"]:
        raise ValueError("Population changed")
    report={"photos":len(records),"physical_groups":len({r["group"] for r in truth.values()}),"http_statuses":dict(Counter(r["http_status"] for r in records.values())),
        "response_states":dict(cohort),"metrics":dict(totals),"confirmed_by_food":dict(sources),
        "confirmed_correct_portion_mae_g":sum(abs(r["accepted_g"]-r["source_grams"]) for r in valid)/len(valid) if valid else None,
        "unknown_weight_annotations":totals["annotations"]-totals["weighed"],"source_archive_sha256":file_sha256(archive),
        "response_lock_sha256":file_sha256(out/"lock.json"),"scope":"Nutrition-reference coverage and user-confirmation simulation. The FPB source carries no observed meal energy."}
    store(out/"photo_coverage.json",photos)
    store(out/"confirmed_portions.json",portions)
    store(out/"metrics.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("collect","score"))
    cli.add_argument("--output",type=Path,default=DEFAULT)
    cli.add_argument("--web",type=Path,default=HTTP)
    cli.add_argument("--port",type=int,default=8815)
    args=cli.parse_args()
    if args.step=="collect":
        collect(f"http://127.0.0.1:{args.port}",args.output,args.web)
    else:
        score(args.output,args.web)
