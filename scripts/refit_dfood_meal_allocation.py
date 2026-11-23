"""Repeat the fixed allocation recipe after foreground component decontamination."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit_dfood_plate_reuse import OUT as SOURCE_AUDIT
from fetch_dfood_portion_images import save
from study_weighed_meal_allocation import (
    BASELINES, MENU, MODEL_PATH, PHOTOS, ROOT, allocate_meal, digest_file,
    exact_check, fit, meal_rows, predict, read, report, save_csv,
)


OUT = ROOT / "runs/weighed_meal_allocation_v3"
PREVIOUS = ROOT / "runs/weighed_meal_allocation_v2"
CELLS = ("4/0", "4/1", "4/2")


def dump(path, body):
    raw = (json.dumps(body,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=raw:
        raise FileExistsError("Frozen evidence conflicts: "+str(path))
    save(path,raw)


def contract():
    source = read(SOURCE_AUDIT/"component_audit.json")
    protocol = read(SOURCE_AUDIT/"protocol.json")
    extension = read(SOURCE_AUDIT/"exhaustive_extension.json")
    lock = read(PREVIOUS/"lock.json")
    if (source["preview"] or not source["component_disjoint"] or not source["food_only_evidence"]
            or source["checked_pairs"]!=extension["all_pairs"]
            or source["direct_decisions_sha256"]!=digest_file(SOURCE_AUDIT/"direct_visual_checks/decisions.json")
            or protocol["original_lock_sha256"]!=digest_file(PREVIOUS/"lock.json")
            or protocol["original_fit_sha256"]!=digest_file(PREVIOUS/"fit.json")
            or lock["selected"]!={"context":True,"ridge":4,"power":1}):
        raise ValueError("Incomplete component audit or previously selected model changed")
    return source,lock["selected"]


def sensitivity_held_ids(source):
    evidence=read(SOURCE_AUDIT/"apparatus_sensitivity.json")
    prior={k for role in ("train","development","calibration") for k in source["retained"][role]}
    held=set(source["retained"]["held_out"])
    keep=set(held)
    for group in evidence["conflicting_representative_groups"]:
        members={group["kept"],*group["excluded"]}
        candidates=members & held
        if candidates:
            keep-=candidates
            if not (prior & members):
                keep.add(min(candidates))
    return sorted(keep)


def clean_rows(role, source):
    original,_ = meal_rows(role)
    ids = set(source["retained"][role])
    rows = [r for r in original if r["id"] in ids]
    if len(rows)!=len(ids) or not ids:
        raise ValueError("Component filter differs from original representative samples")
    counts = {"original_meals":len(original),"retained_meals":len(rows),"people":len({r["person"] for r in rows}),
              "plate_sizes":dict(Counter(len(r["grams"]) for r in rows))}
    return rows,counts


def develop():
    source,arm=contract()
    OUT.mkdir(exist_ok=True)
    if (OUT/"lock.json").exists():
        raise FileExistsError("Development was already frozen")
    train,train_counts=clean_rows("train",source)
    dev,dev_counts=clean_rows("development",source)
    if {r["person"] for r in train}&{r["person"] for r in dev}:
        raise ValueError("Participant leaked across roles")
    model=fit(train,arm)
    obs,coverage=predict(dev,model)
    details=report(obs,coverage,detail=True)
    dump(OUT/"fit.json",model)
    dump(OUT/"development.json",{"source":dev_counts,"training":train_counts,"cells":details})
    save_csv(OUT/"development.csv",obs)
    dump(OUT/"lock.json",{
        "arm":arm, "no_hyperparameter_search":True, "source_audit_sha256":digest_file(SOURCE_AUDIT/"component_audit.json"),
        "audit_protocol_sha256":digest_file(SOURCE_AUDIT/"protocol.json"),
        "prior_fit_sha256":digest_file(PREVIOUS/"fit.json"),
        "model_sha256":digest_file(OUT/"fit.json"), "development_sha256":digest_file(OUT/"development.json"),
        "evaluation_code_sha256":digest_file(Path(__file__)),
        "runtime_sha256":digest_file(ROOT/"foodcal/meal_allocation.py"),
        "apparatus_sensitivity_sha256":digest_file(SOURCE_AUDIT/"apparatus_sensitivity.json"),
        "sensitivity_held_ids":sensitivity_held_ids(source),
        "retained_role_counts":source["retained_role_counts"], "candidate_cells":list(CELLS),
        "development_gates":{c:details[c]["gate"] for c in CELLS},
        "acceptance":"Same fixed pass gates for all three candidate configurations and all three baselines on development and independent-role retrospective re-evaluation. No retuning after the previous label access.",
    })
    print("Training",train_counts,"development",dev_counts,"support",len(model["foods"]))
    print("Development gates",{c:details[c]["gate"] for c in CELLS})


def locked():
    source,_=contract()
    p=read(OUT/"lock.json")
    for key,file in (("model_sha256",OUT/"fit.json"),("development_sha256",OUT/"development.json"),
                     ("runtime_sha256",ROOT/"foodcal/meal_allocation.py"),
                     ("apparatus_sensitivity_sha256",SOURCE_AUDIT/"apparatus_sensitivity.json"),
                     ("source_audit_sha256",SOURCE_AUDIT/"component_audit.json"),("evaluation_code_sha256",Path(__file__))):
        if p[key]!=digest_file(file):
            raise ValueError("Locked source differs: "+key)
    return source,p,read(OUT/"fit.json")


def verify_runtime(rows, observations, model):
    plates={r["meal"]:r for r in rows}
    cache={}
    for r in observations:
        key = r["meal"],r["known"]
        if key not in cache:
            known=set(filter(None,r["known"].split(",")))
            foods=plates[r["meal"]]["grams"]
            items=[{"id":code,"class_name":code,"measured_grams":g if code in known else None} for code,g in foods.items()]
            got=allocate_meal(r["total_input_g"],items,complete=True,model=model)
            if not got["available"] or round(sum(i["grams"] for i in got["items"])*100)!=round(sum(foods.values())*100):
                raise ValueError("Runtime failed to conserve confirmed plate weight")
            cache[key]={i["class_name"]:i["grams"] for i in got["items"]}
        if cache[key][r["food"]]!=r["estimate"] or plates[r["meal"]]["grams"][r["food"]]!=r["actual"]:
            raise ValueError("Runtime prediction or original weighed target differs")
    return len(cache)


def evaluate():
    source,lock,model=locked()
    if (OUT/"evaluation.json").exists():
        raise FileExistsError("Completed retrospective evaluation already exists")
    passing={c for c in CELLS if lock["development_gates"][c]}
    if not passing:
        dump(OUT/"evaluation.json",{"release_scopes":[],"reason":"No cell passed frozen development gate; held-out not scored."})
        return
    byrole={}
    participants={}
    for role in ("train","development","calibration","held_out"):
        rows,counts=clean_rows(role,source)
        people={r["person"] for r in rows}
        if any(people & other for other in participants.values()):
            raise ValueError("Participant overlaps original roles")
        participants[role]=people
        if role in {"train","development"}:
            continue
        # Predict the prespecified development-approved cells only on evaluation roles.
        eligible=lambda cell,total,remaining:cell in passing
        obs,coverage=predict(rows,model,accept_input=eligible)
        computed=report(obs,coverage,detail=True)
        byrole[role]={
            "source":counts,"cells":{c:computed[c] for c in sorted(passing)},
            "verified_scenarios":verify_runtime(rows,obs,model), "arithmetic":exact_check(rows),
        }
        if role=="held_out":
            admitted=set(lock["sensitivity_held_ids"])
            extra=[r for r in rows if r["id"] in admitted]
            narrower,counts_extra=predict(extra,model,accept_input=eligible)
            extra_cells=report(narrower,counts_extra)
            byrole["background_quarantine_sensitivity"]={
                "meals_after_quarantine":len(extra),"meals_before":len(rows),
                "source_participants":len({r["person"] for r in extra}),
                "cells":{c:extra_cells[c] for c in sorted(passing)},
                "meaning":"Same fixed fitted model. Keep held-out plates only when their larger, apparatus-sensitive component contains no retained training, development or calibration plate. Same sample, coverage, MAE and participant gates. Potential background-only links deliberately reduce this sensitivity sample.",
            }
            if narrower:save_csv(OUT/"held_out_sensitivity.csv",narrower)
        if obs:
            save_csv(OUT/(role+".csv"),obs)
        else:
            (OUT/(role+".csv")).write_text("cell,person,meal,image,known,food,actual,estimate\n")
    release=[c for c in CELLS if c in passing and byrole["held_out"]["cells"][c]["gate"]
             and byrole["background_quarantine_sensitivity"]["cells"][c]["gate"]]
    dump(OUT/"evaluation.json", {
        **byrole,"release_scopes":release,"role_history":"Retrospective correction of a previously used held-out role with an image-only exclusion audit and unchanged model recipe, input gates, and pass thresholds.",
        "model_sha256":lock["model_sha256"],"audit_sha256":lock["source_audit_sha256"],
    })
    print("Eligible on development",sorted(passing),"qualified after correction",release)


def release_payload():
    source,lock,model=locked()
    result=read(OUT/"evaluation.json")
    scopes=result["release_scopes"]
    if not scopes:
        raise ValueError("No independently verified release scope")
    held=result["held_out"]["cells"]
    for cell in scopes:
        if cell not in CELLS or not (lock["development_gates"][cell] and held[cell]["gate"]
                and result["background_quarantine_sensitivity"]["cells"][cell]["gate"]):
            raise ValueError("Nonqualifying cell at export")
    rows,_=clean_rows("held_out",source)
    bymeal={r["meal"]:r for r in rows}
    with (OUT/"held_out.csv").open(newline="") as f:
        observations=list(csv.DictReader(f))
    density={f"dfood_{r['id']:03d}":r["kcal_per_100g"]/100 for r in read(MENU)["foods"]}
    val,energy={},{}
    for cell in scopes:
        obs=[r for r in observations if r["cell"]==cell]
        errors=[]
        scenarios=defaultdict(list)
        for r in obs:
            actual=bymeal[r["meal"]]["grams"][r["food"]]
            if actual!=float(r["actual"]):
                raise ValueError("Published measured target differs")
            errors.append(abs(float(r["estimate"])-actual))
            scenarios[r["meal"],r["known"]].append(r)
        mae,p90=mean(errors),float(np.quantile(errors,.9))
        spec=held[cell]
        if abs(mae-spec["metrics"]["estimate"]["mae_g"])>1.e-8 or abs(p90-spec["metrics"]["estimate"]["p90_ae_g"])>1.e-8:
            raise ValueError("Published unknown-only metrics cannot be independently reproduced")
        val[cell[-1]]={"mae_g":round(mae,2),"p90_absolute_error_g":round(p90,2),"unknown_predictions":len(obs),
                       "distinct_meals":spec["coverage"]["accepted_meals"],"participants":spec["people"],
                       "covered_scenarios":len(scenarios),"candidate_scenarios":spec["coverage"]["candidate_scenarios"]}
        energy[cell]={}
        for arm in ("estimate",*BASELINES):
            errors_kcal=[abs(sum((float(r[arm])-float(r["actual"]))*density[r["food"]] for r in group)) for group in scenarios.values()]
            energy[cell][arm]={"scenario_count":len(errors_kcal),"mae_kcal":mean(errors_kcal),
                               "p90_absolute_error_kcal":float(np.quantile(errors_kcal,.9))}
    first=held[scopes[0]]
    validation={
        "dataset":"DFood-TJ V3","split":"held_out","participants":first["people"],
        "four_dish_meals":first["coverage"]["candidate_meals"], "covered_four_dish_meals":first["coverage"]["accepted_meals"],
        "total_input":"sum_of_weighed_dish_labels","by_weighed_count":val,
        "source_overlap_audit":{
            "method":source["method"],"component_disjoint":True,"audit_sha256":lock["source_audit_sha256"],
            "original_clean_photos":source["original_clean_photos"],"verified_source_photos":source["verified_dishware_crops"],
            "compared_pairs":source["checked_pairs"],"retained_roles":source["retained_role_counts"],
            "retrospective_evaluation":True,"unchanged_previous_configuration":True,
            "food_only_mask_audit_sha256":source["food_only_evidence"]["mask_audit_sha256"],
            "broader_background_quarantine_also_passed":True,
        },
    }
    model.update(scopes=scopes,evaluation_sha256=digest_file(OUT/"evaluation.json"),
                 source_photos_sha256=digest_file(PHOTOS),validation=validation)
    return model,{"recomputed_validation":validation,"energy_at_source_density":energy}


def export(*, activate):
    model,recalculated=release_payload()
    dump(OUT/"exported_model.json",model)
    dump(OUT/"independent_verification.json",recalculated)
    if activate:
        save(MODEL_PATH,(OUT/"exported_model.json").read_bytes())
    print("Eligible scopes",model["scopes"],"supported foods",len(model["foods"]),"model",digest_file(OUT/"exported_model.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","evaluate","export"))
    parser.add_argument("--activate",action="store_true")
    args=parser.parse_args()
    if args.stage=="develop": develop()
    elif args.stage=="evaluate":evaluate()
    else:export(activate=args.activate)
