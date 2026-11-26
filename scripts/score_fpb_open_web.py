"""Score the locked open-food web requests against separately held FPB measurements."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from replay_fpb_open_web import DEFAULT, ROOT, digest, dump
from verify_fpb_web_fusion import checked_archive
from foodcal.instance_mass import ALIASES, box_iou
from study_fpb_detected_mass import scores, paired_delta


def agreements(truth, visible):
    if not truth or not visible:
        return []
    quality = np.zeros((len(truth), len(visible)))
    for i, actual in enumerate(truth):
        for j, candidate in enumerate(visible):
            region = candidate["region"]
            mass = region["mass_estimate"]
            if actual["source_class"] == mass["source_class"]:
                quality[i,j] = min(box_iou(actual["bbox"], region["bbox"]), box_iou(actual["bbox"], mass["source_bbox"]))
    ok = quality >= .5
    weights = np.where(ok, min(quality.shape) + 1 + quality, 0.)
    rows, cols = linear_sum_assignment(weights,maximize=True)
    return [(int(i),int(j),float(quality[i,j])) for i,j in zip(rows,cols,strict=True) if ok[i,j]]


def score(output):
    lock=json.loads((output/"lock.json").read_text())
    plan=(output/"plan.json").read_bytes()
    assert digest(plan) == lock["plan_sha256"]
    cohort=json.loads(plan)["photos"]
    truths=json.loads(checked_archive().read_text())
    assert [r["sha256"] for r in truths] == [r["sha256"] for r in cohort] == list(lock["records"])
    totals, classes, groups, errors, energy, times, pairs = Counter(),Counter(),[],[],[],[],[]
    source_modes=Counter()
    for ref in truths:
        sha=ref["sha256"]
        raw=(output/(sha+".json")).read_bytes()
        assert digest(raw) == lock["records"][sha]
        row=json.loads(raw)
        assert row["image_sha256"] == sha
        regions=row["regions"]
        truth=ref["truth"]
        weighed=sum(t["measured_grams"] is not None for t in truth)
        offered=[r for r in regions if r["eligible"]]
        selected=[r for r in regions if r.get("fusion") and "error" not in r["fusion"]]
        matched=agreements(truth,selected)
        totals.update(photos=1,truth_boxes=len(truth),positive_weighed_boxes=weighed,open_regions=len(regions),
                      truth_boxes_with_supported_alias=sum(t["source_class"] in ALIASES for t in truth),
                      original_name_and_box_matches=sum(bool(r["region"]["mass_estimate"]) for r in regions),
                      live_fusion_keys=len(offered),photos_with_live_keys=bool(offered),
                      fused_with_verified_source=len(selected),photos_with_sourced_fusion=bool(selected),
                      complete_sourced_matches=len(matched),unmatched_sourced_outputs=len(selected)-len(matched),
                      photos_with_complete_sourced_matches=bool(matched),request_errors=bool(row["detection_error"]),
                      rows_with_failed_fusion=sum("error" in r.get("fusion",{}) for r in regions))
        meal = row["simulated_confirmation_meal"]
        calories={item["id"]:item for item in (meal or {}).get("items",[])}
        assert len(calories) == len(selected)
        times.append(row["elapsed_seconds"])
        for ti,gi,iou in matched:
            item,obs=truth[ti],selected[gi]
            grams=item["measured_grams"]
            if grams is None:
                continue
            fusion=obs["fusion"]
            portion=calories[obs["region"]["id"]]
            assert portion["class_name"] == fusion["class_name"] and portion["sources"]
            groups.append(ref["group"])
            errors.append([abs(fusion[m]-grams) for m in ("original_g","estimated_g")])
            class_name=item["source_class"]
            classes[class_name]+=1
            source_modes[portion["class_name"]]+=1
            for attr in ("low","high"):
                density=portion["kcal_per_100g_"+attr]
                assert abs(portion["kcal_"+attr]-portion["grams"]*density/100)<.00501
            ref_interval=[round(grams*portion["kcal_per_100g_"+s]/100,2) for s in ("low","high")]
            reported=[portion["kcal_low"],portion["kcal_high"]]
            energy.append([abs(a-b) for a,b in zip(ref_interval,reported,strict=True)])
            pairs.append({"image_sha256":sha,"group":ref["group"],"fpb_class":class_name,"min_iou":iou,
                          "true_g":grams,"raw_g":fusion["original_g"],"fused_g":fusion["estimated_g"],
                          "adopted_g":portion["grams"],"source":portion["sources"],"source_id":portion["class_name"],
                          "at_measured_g_kcal_interval":ref_interval,"at_adopted_g_kcal_interval":reported})
    errors=np.asarray(errors)
    report={"coverage":dict(totals),"distinct_positive_groups":len(set(groups)),"matched_positive_dishes":len(groups),
            "true_classes_of_matched_positive_dishes":dict(classes),"selected_source_counts_on_matches":dict(source_modes),
            "seconds_per_photo":{"median":float(np.median(times)),"p90":float(np.quantile(times,.9)),"total":sum(times)},
            "all_fusion_hints_score_rule":"Both the displayed Qwen box and the FPB source box must have IoU >= 0.5 with "
                 "the same true FPB class; one-to-one maximum-cardinality assignment. Unknown, ambiguous and unsourced remain unestimated.",
            "conditional_energy_scope":"Use the selected reference for both estimated and measured grams. Nutrition density "
                 "is not independently measured for these FPB dishes, so these are weight-induced reference-kcal differences."}
    if len(groups):
        report.update(original_mass=scores(errors[:,0],groups),fused_mass=scores(errors[:,1],groups),
                      paired_change=paired_delta(errors[:,1]-errors[:,0],groups),
                      absolute_reference_kcal_differences_low_high=np.mean(energy,axis=0).tolist())
    dump(output/"positive_pairs.json",pairs)
    dump(output/"verification.json",report)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    score(parser.parse_args().output)
