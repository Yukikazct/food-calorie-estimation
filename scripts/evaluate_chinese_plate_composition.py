"""Measure whether the user's complete dish list improves portions on mixed Chinese plates."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate_chinese_portion_menu import q80
from prepare_dishseg_pilot import digest_file, write_json
from study_chinese_plate_depth import EXPERIMENT, corrected, load
from train_chinese_portion_menu import STUDY, error_stats, read

OUT = STUDY.parent / "composition"
TASKS = ("photo_total", "weighed_total")


def protocol():
    return {"parent":digest_file(EXPERIMENT/"protocol.json"), "code":digest_file(Path(__file__)),
            "eligible":"Located plates with two or more distinct named foods, all with >=10 training photos/3 training participants and positive predicted portions. Supply the complete true set of names as user input. No quantities enter this list.",
            "candidate":"Normalize the development-chosen single-plate visual estimates over the confirmed foods. Scale to the visual total for photo_total, or the user-supplied measured total for weighed_total. No model changes or fits.",
            "baselines":"Compare unscaled visual portions, unscaled training same-dish medians, normalized training same-dish medians using the SAME total, and equal allocation using the SAME total.",
            "gate":"On development and held-out, >=30 eligible mixed plates, >=5 participants, at least 5% lower portion MAE and lower participant-equal MAE than EACH baseline. User-supplied measured total is evaluated separately. Report exclusions and pooled empirical 80% error radius on separate calibration participants; primary task gates also required for release."}


def observations(role):
    sample=load(role)
    data, _, stats, _, _=sample
    total, portions, _=corrected(sample,read(EXPERIMENT/"corrections.json"))
    names=data["y"].numpy()>0
    rows=[]
    counts=Counter()
    for i,key in enumerate(data["id"]):
        ids=np.flatnonzero(names[i])
        if len(ids)<2:
            counts["one_dish"]+=1
            continue
        if not all(stats["supported"][j] for j in ids):
            counts["insufficient_named_support"]+=1
            continue
        visual=portions[i,ids].astype(float)
        med=np.asarray(stats["medians"])[ids]
        if not (np.isfinite(visual).all() and np.all(visual>0) and np.isfinite(total[i]) and total[i]>0):
            raise ValueError("Invalid source prediction")
        counts["eligible"]+=1
        for task, supplied in (("photo_total",total[i]),("weighed_total",data["total"][i])):
            mass=visual/visual.sum()*supplied
            prior=med/med.sum()*supplied
            if not np.isclose(mass.sum(),supplied):
                raise AssertionError("Composition lost mass")
            for k,j in enumerate(ids):
                rows.append({"task":task,"photo":key,"group":data["patient"][i],"food_id":data["codes"][j],
                             "actual":float(data["y"][i,j]),"estimated":mass[k],"visual":visual[k],"median":med[k],
                             "scaled_median":prior[k],"equal":supplied/len(ids)})
    counts["not_located"]=data["all_photos"]-len(data["id"])
    return rows,counts


def scores(rows):
    metrics={}
    for task in TASKS:
        use=[r for r in rows if r["task"]==task]
        y=np.array([r["actual"] for r in use])
        group=np.array([r["group"] for r in use])
        stats={k:error_stats(y,np.array([r[k] for r in use]),group)
               for k in ("estimated","visual","median","scaled_median","equal")}
        current=stats["estimated"]
        plates=len({r["photo"] for r in use})
        gate=bool(plates>=30 and len(set(group))>=5 and
                  all(current["mae"] <= .95*other["mae"] and current["patient_mae"]<other["patient_mae"]
                      for k,other in stats.items() if k!="estimated"))
        metrics[task]={"metrics":stats,"plates":plates,"gate":gate}
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","calibrate","evaluate"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="plan":
        write_json(OUT/"protocol.json",protocol())
        return
    if read(OUT/"protocol.json")!=protocol():
        raise ValueError("Composition protocol changed")
    torch.set_num_threads(4)
    if args.stage=="calibrate":
        rows,counts=observations("development")
        result=scores(rows)
        cal,_=observations("calibration")
        radius={}
        for task in TASKS:
            errors=[abs(r["estimated"]-r["actual"]) for r in cal if r["task"]==task]
            radius[task]=q80(errors) if errors else None
        write_json(OUT/"locked.json",{"primary_lock":digest_file(EXPERIMENT/"locked.json"),"counts":dict(counts),
                   "tasks":{t:result[t]["gate"] and radius[t] is not None for t in TASKS},"development":result,"calibration_radius":radius})
        print(result)
        return
    lock=read(OUT/"locked.json")
    if lock["primary_lock"]!=digest_file(EXPERIMENT/"locked.json"):
        raise ValueError("Primary release selection changed")
    rows,counts=observations("held_out")
    result=scores(rows)
    primary=read(EXPERIMENT/"decision.json")["passed"]
    for t in TASKS:
        result[t]["release"]=bool(lock["tasks"][t] and result[t]["gate"] and primary["portion"]
                 and read(EXPERIMENT/"locked.json")["tasks"]["portion_scope"]=="all" and (t=="weighed_total" or primary["total"]))
        errors=[abs(r["estimated"]-r["actual"]) for r in rows if r["task"]==t]
        radius = lock["calibration_radius"][t]
        result[t]["band_coverage"]=float(np.mean(np.array(errors)<=radius)) if errors and radius is not None else None
    with (OUT/"held_out.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["task","photo","group","food_id","actual","estimated","visual","median","scaled_median","equal"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT/"held_out.json",{"counts":dict(counts),"tasks":result,"lock_sha256":digest_file(OUT/"locked.json")})
    print(result)


if __name__=="__main__":
    main()
