"""Assign the first failed web gate to every external FPB truth box using only sealed predictions."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment

from replay_fpb_open_web import DEFAULT, digest, dump
from verify_fpb_web_fusion import checked_archive
from foodcal.instance_mass import ALIASES, MIN_MATCH_IOU, associate_masses, box_iou


def read(path):
    return json.loads(path.read_bytes())


def assigned(overlap):
    if not overlap.size:
        return {}
    valid = overlap >= MIN_MATCH_IOU
    weights = np.where(valid, min(overlap.shape) + 1. + overlap, 0.)
    actual, observed = linear_sum_assignment(weights, maximize=True)
    return {i:j for i,j in zip(actual, observed, strict=True) if valid[i,j]}


def normalized(text):
    return unicodedata.normalize("NFKC", text).strip()


def audit(output):
    cpu=output.parent/"cpu_external"
    cpu_lock=read(cpu/"lock.json")
    assert digest((cpu/"predictions.json").read_bytes()) == cpu_lock["predictions_sha256"]
    raw_fpb=read(cpu/"predictions.json")
    cohort=read(checked_archive())
    receipt=read(output/"lock.json")
    assert list(receipt["records"]) == [ref["sha256"] for ref in cohort]
    reasons, reason_groups, all_five, examples = defaultdict(Counter),defaultdict(set),[],defaultdict(list)
    for ref, boxes in zip(cohort,raw_fpb,strict=True):
        assert boxes["photo"] == ref["photo"]
        raw=(output/(ref["sha256"]+".json")).read_bytes()
        assert digest(raw) == receipt["records"][ref["sha256"]]
        row=json.loads(raw)
        assert row["detection_error"] is None
        truth, guesses, observed=ref["truth"], boxes["guesses"], row["regions"]
        qwen=[r["region"] for r in observed]
        reassociated=associate_masses([{"name_zh":r["detected_name"],"bbox":r["bbox"]} for r in qwen],
                                      {"regions":guesses})
        # Independent CPU rerun of FPB was done separately from the served Qwen+FPB run.
        for i,(reg,recomputed) in enumerate(zip(qwen,reassociated,strict=True)):
            actual=reg["mass_estimate"]
            assert (actual is None) == (recomputed is None)
            if actual is not None:
                assert actual["source_class"] == recomputed["source_class"]
                assert box_iou(actual["source_bbox"],recomputed["source_bbox"]) > .9999
                assert abs(actual["grams_estimate"]-recomputed["grams_estimate"]) < .002
                all_five.append({"sha256":ref["sha256"], "dish":reg["detected_name"], "class":actual["source_class"],
                                 "open_fpb_iou":actual["match_iou"], "references":observed[i]["same_named_references"]})

        # Name and spatial assignment are computed simultaneously across all regions to avoid double counting.
        shape=(len(truth),len(qwen))
        text=np.zeros(shape, dtype=bool)
        overlap=np.zeros(shape)
        for i,t in enumerate(truth):
            for j,o in enumerate(qwen):
                text[i,j] = normalized(o["detected_name"]) in ALIASES.get(t["source_class"],())
                if text[i,j]:
                    overlap[i,j] = box_iou(t["bbox"],o["bbox"])
        open_assignment = assigned(overlap)
        for i,t in enumerate(truth):
            food=t["source_class"]
            if food not in ALIASES:
                reason="class_has_no_reviewed_open_alias"
            elif not text[i].any():
                reason="no_open_region_has_reviewed_name"
            elif not (overlap[i]>=MIN_MATCH_IOU).any():
                reason="same_name_open_boxes_miss_truth"
            elif i not in open_assignment:
                reason="open_region_assigned_to_another_true_dish"
            else:
                j=open_assignment[i]
                obs,reg=observed[j],qwen[j]
                matching=[g for g in guesses if g["source_class"]==food]
                nearby=[g for g in matching if box_iou(t["bbox"],g["bbox"]) >= MIN_MATCH_IOU]
                mass=reg["mass_estimate"]
                if not matching:
                    reason="fpb_omits_the_correct_class"
                elif not nearby:
                    reason="same_class_fpb_boxes_miss_truth"
                elif not mass and not any(box_iou(reg["bbox"],g["bbox"]) >= MIN_MATCH_IOU for g in nearby):
                    reason="open_and_fpb_boxes_do_not_overlap_enough"
                elif not mass:
                    reason="cross_model_match_ambiguous_or_without_mass"
                elif box_iou(t["bbox"],mass["source_bbox"]) < MIN_MATCH_IOU or mass["source_class"] != food:
                    reason="assigned_fpb_box_misses_truth"
                elif not obs["eligible"]:
                    reason="incomplete_list_or_fusion_unavailable"
                elif not obs["same_named_references"]:
                    reason="no_same_named_verified_nutrition_reference"
                elif "estimated_g" not in obs.get("fusion",{}):
                    reason="fusion_request_failed"
                else:
                    reason="sourced_weight_and_calorie_hint"
            reasons[reason][food]+=1
            reason_groups[reason].add(ref["group"])
            if len(examples[reason]) < 4:
                examples[reason].append({"image":ref["sha256"],"true_class":food,"open_names":[o["detected_name"] for o in qwen]})
    summaries={k:{"count":sum(v.values()),"groups":len(reason_groups[k]),"by_true_class":dict(v),"examples":examples[k]}
               for k,v in reasons.items()}
    assert sum(r["count"] for r in summaries.values()) == sum(len(r["truth"]) for r in cohort)
    assert len(all_five)==read(output/"verification.json")["coverage"]["original_name_and_box_matches"]
    assert summaries["sourced_weight_and_calorie_hint"]["count"]==read(output/"verification.json")["matched_positive_dishes"]
    report={"unit":"All 260 annotated individual food boxes, including five without positive weighed grams.",
            "rule":"Each true item is assigned its first failed gate in the documented order. Recognition here is an exact "
            "reviewed alias, so semantic or preparation variants count as unavailable. No trial of a new alias or threshold.",
            "by_first_failure":summaries,"all_actual_cross_model_pairs_reconstructed_from_independent_cpu_fpb":all_five}
    dump(output/"first_failure_audit.json",report)
    print({k:v["count"] for k,v in summaries.items()})


if __name__=="__main__":
    audit(DEFAULT)
