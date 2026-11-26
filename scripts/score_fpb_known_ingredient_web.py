"""Compare locked product estimates with unfiltered original FPB scale labels and same-name CPU detections."""
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment

from prepare_fpb_known_ingredient_web import COMMIT, CPU, GIT, OLD, OUT, ROOT, TRAIN, author_classes, digest, read, write


def source_parts(meta, names):
    raw = subprocess.check_output(["git","--git-dir",str(GIT),"show",COMMIT+":"+meta["label_path"]])
    assert sha256(raw).hexdigest() == meta["label_sha256"]
    parts = []
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) not in (5,6):
            raise ValueError("Unrecognized original annotation")
        label = int(values[0])
        cx, cy, w, h = map(Decimal,values[1:5])
        box = [float(max(0,min(1,x))) for x in (cx-w/2,cy-h/2,cx+w/2,cy+h/2)]
        grams = Decimal(values[5]) if len(values) == 6 else None
        valid = grams is not None and grams.is_finite()
        status = "missing" if not valid else "positive" if grams > 0 else "zero" if grams == 0 else "negative"
        parts.append({"source_class":names[label],"index":len(parts),"bbox":box,"status":status,
                      "source_grams":str(grams) if valid else None})
    signature = sorted((int(c),Decimal(g)) for c,g in (p.split(":") for p in meta["signature"].split(";")))
    if all(p["source_grams"] is not None for p in parts):
        assert sorted((names.index(p["source_class"]),Decimal(p["source_grams"])) for p in parts) == signature
    return parts


def intersection(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union if union > 0 else 0.


def fpb_estimate(boxes, predictions, truncated):
    matrix = np.array([[intersection(b["bbox"],p["bbox"]) for p in predictions] for b in boxes])
    pairs = []
    if matrix.size:
        i,j = linear_sum_assignment((matrix >= .5)*(len(boxes)+1)+matrix,maximize=True)
        pairs = [float(matrix[a,b]) for a,b in zip(i,j) if matrix[a,b]>=.5]
    shape_complete = len(boxes) == len(predictions) == len(pairs)
    valid = [r["grams_estimate"] for r in predictions if r.get("mass_valid") is True
             and isinstance(r["grams_estimate"],(int,float)) and math.isfinite(r["grams_estimate"]) and r["grams_estimate"]>0]
    reason = ("truncated" if truncated else "no_same_class" if not predictions else
              "invalid_same_class_grams" if len(valid) != len(predictions) else None)
    return {"sum_g":None if reason else sum(valid),"reason":reason,"complete_box_matching":shape_complete,
            "same_class_output_count":len(predictions),"matched_iou":pairs,
            "original_guesses":[{k:p[k] for k in ("bbox","grams_estimate","score")} for p in predictions]}


def score_rows(rows, methods):
    if not rows:
        return {"n":0,"photos":0,"groups":0,"methods":{},"paired_differences":{}}
    groups = sorted({r["group"] for r in rows})
    result = {"n":len(rows),"photos":len({r["photo"] for r in rows}),"groups":len(groups),
              "methods":{},"paired_differences":{}}
    by_group = {}
    for m in methods:
        errors = [(r["group"],r[m]-r["truth_g"]) for r in rows]
        sums = {g:sum(abs(e) for k,e in errors if k==g) for g in groups}
        by_group[m] = np.array([sums[g] for g in groups])
        result["methods"][m] = {"mae_g":mean(abs(e) for _,e in errors),"median_absolute_g":median(abs(e) for _,e in errors),
             "mean_signed_estimate_minus_actual_g":mean(e for _,e in errors),
             "group_equal_mae_g":mean(sums[g]/sum(k==g for k,_ in errors) for g in groups)}
    if "web" in methods:
        for other in methods:
            if other == "web":
                continue
            gap = (by_group["web"]-by_group[other])
            diff = {"mean_absolute_error_web_minus_"+other+"_g":float(gap.sum()/len(rows))}
            if len(groups)>=2:
                count = np.array([sum(r["group"]==g for r in rows) for g in groups])
                draws = np.random.default_rng(20261126).integers(len(groups),size=(10000,len(groups)))
                diff["photo_group_bootstrap_95_g"] = np.quantile(gap[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()
            result["paired_differences"][other] = diff
    return result


def summarize(rows):
    weighed = [r for r in rows if r["truth_g"] is not None]
    web = [r for r in weighed if r["web"] is not None and r["median"] is not None]
    fpb = [r for r in weighed if r["fpb"] is not None]
    common = [r for r in web if r["fpb"] is not None]
    strict = [r for r in common if r["fpb_evidence"]["complete_box_matching"]]
    return {"source_photo_name_targets":len(rows),"source_photos":len({r["photo"] for r in rows}),
            "source_boxes":sum(len(r["source_boxes"]) for r in rows),"weighed_targets":len(weighed),
            "targets_with_repeated_source_boxes":sum(len(r["source_boxes"])>1 for r in rows),
            "missing_fpb_reason":dict(Counter(r["fpb_evidence"]["reason"] for r in weighed if r["fpb"] is None)),
            "product_and_cafe1_on_all_weighed":score_rows(web,("web","median")),
            "original_fpb_on_available":score_rows(fpb,("fpb",)),
            "common_three":score_rows(common,("web","median","fpb")),
            "common_three_with_complete_box_matching":score_rows(strict,("web","median","fpb"))}


def score():
    spec = read(OUT/"protocol.json")
    lock = read(OUT/"web_lock.json")
    assert all(digest(ROOT/k) == v for k,v in spec["locked"].items())
    assert lock["protocol"] == digest(OUT/"protocol.json") and lock["http_journal"] == digest(OUT/"web.jsonl")
    assert lock["replay"] == digest(Path(__file__).with_name("replay_fpb_known_ingredient_web.py"))
    grid = {}
    for line in (OUT/"web.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["image_sha256"],row["class_name"])
        assert key not in grid
        grid[key] = row
    photos = read(OUT/"image_inputs.json")
    assert len(grid) == len(photos)*len(spec["mapped"])
    medians = defaultdict(list)
    for row in read(TRAIN):
        for name,g in row["grams"].items():
            if g > 0:
                medians[name].append(g)
    sources = {r["photo"]:r for r in read(ROOT/"runs/multidomain_food_mass_v1/fpb_official_external/photos.json")}
    legacy = {r["photo"]:r for r in read(OLD/"external_predictions.json")}
    cpu = {r["photo"]:r for r in read(CPU/"predictions.json")}
    assert sources.keys() == legacy.keys() == cpu.keys() == {r["photo"] for r in photos}
    names,_ = author_classes()
    all_classes = Counter()
    status = Counter()
    same_name_counts = Counter()
    rows = []
    for photo in photos:
        p = photo["photo"]
        meta = sources[p]
        assert all(photo[k] == meta[k] == legacy[p][k] for k in ("path","group","sha256"))
        annotation = source_parts(meta,names)
        archived = legacy[p]["truth"]
        assert len(annotation) == len(archived)
        for part, old in zip(annotation,archived,strict=True):
            assert part["source_class"] == old["source_class"] and np.allclose(part["bbox"],old["bbox"],rtol=0,atol=1e-12)
            if part["source_grams"] is not None:
                assert Decimal(part["source_grams"]) == Decimal(old["measured_grams_decimal"])
        all_classes.update(b["source_class"] for b in annotation)
        status.update(b["status"] for b in annotation)
        same_name_counts.update(Counter(b["source_class"] for b in annotation).values())
        for mapping in spec["mapped"]:
            source_name = mapping["fpb_name"]
            endpoint = grid[photo["sha256"],mapping["class_name"]]
            assert endpoint["target"] == mapping["target_name"]
            boxes = [b for b in annotation if b["source_class"]==source_name]
            if not boxes:
                continue
            positive_sum = sum((Decimal(b["source_grams"]) for b in boxes if b["status"]=="positive"),Decimal(0))
            truth = float(positive_sum) if all(b["status"]=="positive" for b in boxes) else None
            guesses = [r for r in cpu[p]["guesses"] if r["source_class"]==source_name]
            f = fpb_estimate(boxes,guesses,cpu[p]["selection"]["truncated"])
            raw = endpoint.get("response",{}).get("estimated_g")
            rounded = float(Decimal.from_float(raw).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)) if raw is not None else None
            available = medians[mapping["target_name"]]
            rows.append({"photo":p,"image_sha256":photo["sha256"],"group":photo["group"],"source_name":source_name,
                         "target":mapping["target_name"],"class_name":mapping["class_name"],"scope":mapping["scope"],
                         "source_label_sha256":meta["label_sha256"],"source_boxes":boxes,"valid_positive_subtotal_g":float(positive_sum),
                         "truth_g":truth,"web_raw":raw,"web":rounded if rounded and rounded>0 else None,
                         "median":median(available) if available else None,"training_median_n":len(available),
                         "fpb":f["sum_g"],"fpb_evidence":f})
    per = {m["target_name"]:summarize([r for r in rows if r["target"]==m["target_name"]]) for m in spec["mapped"]}
    base = [r for r in rows if r["scope"]=="base_food"]
    by_policy = {"base_food_only":summarize(base)}
    for choice in ("rice_white_scenario","rice_brown_scenario"):
        by_policy["base_plus_"+choice] = summarize(base+[r for r in rows if r["scope"]==choice])
    overview = {"source_photos":len(photos),"source_groups":len({r["group"] for r in photos}),
        "total_original_boxes":sum(status.values()),"source_status":{key:status[key] for key in ("positive","zero","negative","missing")},
        "source_classes_in_cohort":len(all_classes),"any_mapped_source_photo":len({r["photo"] for r in rows}),
        "distinct_mapped_photo_names_including_proxy":len({(r["photo"],r["source_name"]) for r in rows}),
        "source_photo_name_box_multiplicities_all_classes":dict(sorted(same_name_counts.items())),
        "full_usda_preparation_verified_from_authors":0,"junction":"Product confirmation is simulated using the annotated base name; automatic recognizer outputs were not consulted.",
        "per_target":per,"distinct_policies":by_policy,"web_lock":digest(OUT/"web_lock.json"),
        "source_class_counts":dict(sorted(all_classes.items()))}
    write(OUT/"scored.json",rows)
    write(OUT/"results.json",overview)
    print({k:(v["weighed_targets"],v["common_three"]["n"]) for k,v in per.items()})


if __name__ == "__main__":
    score()
