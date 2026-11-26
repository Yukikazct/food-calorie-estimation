"""Check native FPB HTTP arithmetic and classify unmatched candidates without using weights to match."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path

from audit_fpb_menu_energy_coverage import DEFAULT, HTTP
from foodcal.instance_mass import box_iou
from foodcal.runtime import file_sha256
from study_fpb_detected_mass import read
from verify_fpb_web_fusion import checked_archive, store


def verify(out, web):
    stats=read(out/"metrics.json")
    receipts=read(out/"responses.json")
    regions={r["photo"]:r["regions"] for r in read(web/"predictions.json")}
    truth={r["photo"]:r["truth"] for r in read(checked_archive())}
    known=read(out/"confirmed_portions.json")
    classes=Counter()
    scoped=[]
    complete=[]
    recipe=defaultdict(list)
    for receipt in receipts:
        name=receipt["photo"]
        actual=truth[name]
        predicted=regions[name]
        matrix=[[box_iou(t["bbox"],p["bbox"]) if t["source_class_id"]==p["source_class_id"] else 0.
                 for t in actual] for p in predicted]
        @lru_cache(maxsize=None)
        def best(j, used):
            if j==len(predicted):
                return 0,0.,()
            choices=[best(j+1,used)]
            for i,iou in enumerate(matrix[j]):
                if iou<.50 or (1<<i)&used:
                    continue
                count,total,rest=best(j+1, used|(1<<i))
                choices.append((count+1,total+iou,((j,i),)+rest))
            return max(choices)
        _,_,matches=best(0,0)
        matches=dict(matches)
        for j,p in enumerate(predicted):
            if j in matches:
                continue
            same=[(i,box_iou(t["bbox"],p["bbox"])) for i,t in enumerate(actual) if t["source_class_id"]==p["source_class_id"]]
            i,iou=max(same,key=lambda item:item[1]) if same else (None,None)
            cause="class_absent" if not same else "same_class_low_iou" if iou<.5 else "competes_for_same_truth_box"
            classes[cause]+=1
            if receipt["sent"][j].get("confirmed"):
                scoped.append({"photo":name,"predicted_name":p["detected_name"],"cause":cause,"closest_same_class_iou":iou})
        if len(matches)==len(actual)==len(predicted) and actual:
            complete.append(name)
        if receipt["http_status"]!=200:
            continue
        body=receipt["returned"]
        sums=[Decimal(0),Decimal(0)]
        for item in body["items"]:
            submitted=next(r for r in receipt["sent"] if r["id"]==item["id"])
            j=int(item["id"][1:])-1
            if j in matches:
                projected=next(r for r in known if r["photo"]==name and r["region_index"]==j)
                if projected["target_index"]!=matches[j]:
                    raise ValueError("Independent one-to-one match differs")
            weight=Decimal(str(submitted["grams"]))
            for i,key in enumerate(("low","high")):
                energy=Decimal(str(item["kcal_per_100g_"+key])) * weight / 100
                if abs(Decimal(str(item["kcal_"+key]))-energy)>Decimal(".005001"):
                    raise ValueError("Incorrect energy multiplication")
                sums[i]+=energy
            recipe[item["class_name"]].append({"landed":j in matches,"sources":item["sources"]})
        for i,key in enumerate(("low","high")):
            returned=body["kcal_"+key]
            if body["items"] and Decimal(str(returned))!=sums[i].quantize(Decimal(".01")):
                raise ValueError("Meal total differs from per-100g sources")
            if not body["items"] and returned is not None:
                raise ValueError("Nonempty calories without accepted references")
    if sum(classes.values())!=stats["metrics"]["unmatched_predictions"] or len(complete)!=stats["metrics"]["perfect_detection"]:
        raise ValueError("Independent assignment counts differ")
    report={"unmatched_all":dict(classes),"unmatched_among_simulated_confirmations":scoped,
            "exact_whole_plate_detection_photos":len(complete),"source_calculations_verified":sum(len(r) for r in recipe.values()),
            "meals_with_valid_body_verified":sum(r["http_status"]==200 for r in receipts),
            "source_urls":{k:sorted({src for r in rows for src in r["sources"]}) for k,rows in recipe.items()},
            "metrics_sha256":file_sha256(out/"metrics.json"),"responses_sha256":file_sha256(out/"responses.json")}
    store(out/"independent_verification.json",report)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=DEFAULT)
    cli.add_argument("--web",type=Path,default=HTTP)
    args=cli.parse_args()
    verify(args.output,args.web)
