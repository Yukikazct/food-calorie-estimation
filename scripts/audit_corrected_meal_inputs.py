"""Measure changes in the corrected allocation when one supplied weighing is perturbed."""

from collections import Counter
from itertools import combinations
from statistics import mean

import numpy as np

from refit_dfood_meal_allocation import OUT, clean_rows, dump, locked
from study_weighed_meal_allocation import allocate_meal, read


def main():
    source,_,_=locked()
    rows,_=clean_rows("held_out",source)
    model=read(OUT/"exported_model.json")
    result={}
    for cell in model["scopes"]:
        known_count=int(cell[-1]);out={}
        for field in ["net_total"] + (["one_known"] if known_count else []):
            by_shift={}
            for shift in (-20,-10,0,10,20):
                errors=[];counts=Counter()
                for r in rows:
                    foods=r["grams"]
                    if len(foods)!=4:continue
                    for known in combinations(sorted(foods),known_count):
                        total=sum(foods.values())+(shift if field=="net_total" else 0)
                        items=[]
                        for food,val in foods.items():
                            val=val if food in known else None
                            if val is not None and field=="one_known" and food==known[0]:
                                val+=shift
                            items.append({"id":food,"class_name":food,"measured_grams":val})
                        try:
                            got=allocate_meal(total,items,complete=True,model=model)
                        except ValueError:
                            counts["invalid_input"]+=1
                            continue
                        if not got["available"]:
                            counts["outside_scope"]+=1
                            continue
                        counts["accepted_scenarios"]+=1
                        for pred in got["items"]:
                            if pred["method"]=="conditional_menu":
                                errors.append(abs(foods[pred["id"]]-pred["grams"]))
                by_shift[str(shift)]={**counts,"unknown_predictions":len(errors),"mae_g":mean(errors) if errors else None,
                                      "p90_absolute_error_g":float(np.quantile(errors,.9)) if errors else None}
            out[field]=by_shift
        result[cell]=out
    dump(OUT/"corrected_input_sensitivity.json",{
        "definition":"The measured source labels are unchanged. Shift only the net total or the lexicographically first supplied measured dish in each known subset by the listed grams. Score only unweighed targets. These are hypothetical input errors, not a second scale reading.",
        "cells":result,
    })
    print(result.get("4/2"))


if __name__=="__main__":main()
