"""Independently account for reported errors, energy impact, and already weighed input noise."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from study_weighed_meal_allocation import DEFAULT, MENU, MODEL_PATH, allocate_meal, digest_file, meal_rows, read
from fetch_dfood_portion_images import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEFAULT.with_name("weighed_meal_allocation_v2"))
    p.add_argument("--add-validation",action="store_true")
    args=p.parse_args(); out=args.output
    metrics=read(out/"evaluation.json")["held_out"]; model=read(MODEL_PATH)
    core=read(out/"fit.json")
    if (any(model[k] != v for k,v in core.items() if k!="scopes") or
          model["evaluation_sha256"]!=digest_file(out/"evaluation.json")):
        raise ValueError("Release differs from frozen experiment")
    density={f"dfood_{p['id']:03d}":p["kcal_per_100g"]/100 for p in read(MENU)["foods"]}
    roles,_=meal_rows("held_out")
    truth={r["meal"]:r for r in roles}
    info={"dataset":"DFood-TJ V3","split":"held_out","participants":metrics["source"]["people"],
          "four_dish_meals":metrics["cells"]["4/0"]["coverage"]["candidate_meals"],
          "covered_four_dish_meals":metrics["cells"]["4/0"]["coverage"]["accepted_meals"],
          "total_input":"sum_of_weighed_dish_labels", "by_weighed_count":{}}
    with (out/"held_out.csv").open() as stream:
        observed=list(csv.DictReader(stream))
    energy={}; perturb={}
    for c in model["scopes"]:
        known_n=int(c.split("/")[1]); obs=[r for r in observed if r["cell"]==c]; verified=metrics["cells"][c]
        areas=defaultdict(list)
        for r in obs:
            actual=truth[r["meal"]]["grams"][r["food"]]
            if actual!=float(r["actual"]):raise ValueError("Source weight mismatch")
            areas[r["meal"],r["known"]].append(r)
        errors=[abs(float(r["estimate"])-float(r["actual"])) for r in obs]
        mae=mean(errors); p90=float(np.quantile(errors,.9))
        expected=verified["metrics"]["estimate"]
        if abs(mae-expected["mae_g"])>1e-8 or abs(p90-expected["p90_ae_g"])>1e-8:
            raise ValueError("Recalculated metrics differ")
        info["by_weighed_count"][str(known_n)]={"mae_g":round(mae,2),"p90_absolute_error_g":round(p90,2),
                "unknown_predictions":len(obs),"distinct_meals":len({r["meal"] for r in obs})}
        energy[c]={}
        for arm in ("estimate","training_median","proportional_median","equal_share"):
            # Already-supplied dish weights cancel exactly in the native comparison.
            calorie_errors=[abs(sum((float(r[arm])-float(r["actual"]))*density[r["food"]] for r in rows))
                            for rows in areas.values()]
            energy[c][arm]={"scenario_count":len(calorie_errors),"meal_mae_kcal":mean(calorie_errors),
                            "meal_p90_absolute_error_kcal":float(np.quantile(calorie_errors,.9))}
        if not known_n:continue
        perturb[c]={}
        for offset in (-20,-10,0,10,20):
            errs=[]; skipped=defaultdict(int)
            for r in roles:
                original=r["grams"]
                if len(original)!=4:continue
                names=sorted(original)
                for known in combinations(names,known_n):
                    items=[]
                    for name in names:
                        val=None
                        if name in known:
                            val=original[name]+(offset if name==known[0] else 0)
                        items.append({"id":name,"class_name":name,"measured_grams":val})
                    try: got=allocate_meal(sum(original.values()),items,complete=True,model=model)
                    except ValueError:
                        skipped["invalid_input"]+=1;continue
                    if not got["available"]:
                        skipped["outside_model_scope"]+=1;continue
                    errs.extend(abs(x["grams"]-original[x["class_name"]]) for x in got["items"]
                                if x["method"]=="conditional_menu")
            perturb[c][offset]={"accepted_scenarios":len(errs)//(4-known_n),"skipped_scenarios":dict(skipped),
                                "unknown_dish_mae_g":mean(errs),"unknown_p90_absolute_error_g":float(np.quantile(errs,.9))}
    if "validation" in model and model["validation"]!=info:
        raise ValueError("Conflicting release validation metadata")
    if args.add_validation:
        model["validation"]=info
        save(MODEL_PATH,(json.dumps(model,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    evidence={"validation":info,"energy_from_same_source":energy,"one_already_weighed_input_shift_g":perturb,
              "perturbation_scope":"Hypothetically shift the lexicographically first already-weighed confirmed dish by the specified grams while keeping the exact supplied net total fixed. Other measured input values stay exact. MAE counts only unsupplied dishes.",
              "energy_scope":"Convert source dish masses and conditional estimates with the same official per-100g references. Meal kcal MAE measures portion-allocation error at those reference densities, not independently calorimetry-tested recipe energy."}
    save(out/"independent_measurement_audit.json",(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n").encode())
    print(json.dumps(evidence,ensure_ascii=False))


if __name__=="__main__":main()
