"""Test conservatively calibrated gram and energy ranges for a measured whole plate."""

from collections import defaultdict
import csv
from decimal import Decimal
import json
import math
from statistics import mean, median

import numpy as np

from refit_dfood_meal_allocation import OUT, SOURCE_AUDIT, clean_rows, dump, locked
from study_weighed_meal_allocation import MENU, digest_file, read


def ticks(grams):
    return int((Decimal(str(grams))*100).to_integral_exact())


def feasible_bounds(estimates, radius):
    total = sum(estimates)
    upper_physical = total - len(estimates) + 1
    lows = [max(1, g-radius) for g in estimates]
    highs = [min(upper_physical,g+radius) for g in estimates]
    low_sum,high_sum = sum(lows),sum(highs)
    return [(max(lo,total-high_sum+hi),min(hi,total-low_sum+lo)) for lo,hi in zip(lows,highs,strict=True)]


def energy_extrema(bounds, grams_ticks, kcal_per_100g):
    # Per-100g densities multiply centigrams/10000. Start from all lower bounds, then
    # spend the exact residual in order of density; the bounded linear extrema are attained.
    start=sum(lo*r/10000 for (lo,_),r in zip(bounds,kcal_per_100g,strict=True))
    remaining=grams_ticks-sum(lo for lo,_ in bounds)
    result=[]
    for descending in (False,True):
        left=remaining;value=start
        for i in sorted(range(len(bounds)), key=lambda i:kcal_per_100g[i],reverse=descending):
            allocated=min(left,bounds[i][1]-bounds[i][0])
            value+=allocated*kcal_per_100g[i]/10000
            left-=allocated
        if left:
            raise ValueError("Mass bounds cannot attain the source plate total")
        result.append(value)
    return tuple(result)


def scenarios(role,cell):
    with (OUT/(role+".csv")).open(newline="") as f:
        subsets=defaultdict(list)
        for row in csv.DictReader(f):
            if row["cell"]==cell:
                subsets[row["person"],row["meal"],row["known"]].append(row)
    return subsets


def calibration(cell):
    scores=defaultdict(int)
    people=set()
    for (person,meal,_),rows in scenarios("calibration",cell).items():
        people.add(person)
        largest=max(abs(ticks(r["estimate"])-ticks(r["actual"])) for r in rows)
        scores[meal]=max(scores[meal],largest)
    n=len(scores)
    if not n: return None
    k=min(n,math.ceil(.8*(n+1)))
    return {"meals":n,"people":len(people),"rank":k,"radius_ticks":sorted(scores.values())[k-1]}


def evaluate(cell,cal,truth,density):
    meals=defaultdict(list);energy_meals=defaultdict(list);spans=[];norm=[];target_hit=[]
    kcal_spans=[];scenario_count=0
    for (person,meal,known),rows in scenarios("held_out",cell).items():
        estimates=[ticks(r["estimate"]) for r in rows]
        actual=[ticks(r["actual"]) for r in rows]
        if sum(estimates)!=sum(actual):
            raise ValueError("Point values cannot attain the measured residual")
        bounds=feasible_bounds(estimates,cal["radius_ticks"])
        covered=[lo<=g<=hi for g,(lo,hi) in zip(actual,bounds,strict=True)]
        target_hit.extend(covered);meals[person,meal].append(all(covered))
        width=max(1,sum(actual)-len(actual))
        for lo,hi in bounds:
            spans.append((hi-lo)/100); norm.append((hi-lo)/width)
        names=[r["food"] for r in rows]
        foods=truth[meal]["grams"]
        known_names=set(filter(None,known.split(",")))
        if set(names) | known_names != set(foods) or set(names) & known_names:
            raise ValueError("Missing measured dish in energy bounds")
        measured=sum(foods[code]*density[code]/100 for code in known_names)
        low,high=energy_extrema(bounds,sum(actual),[density[code] for code in names])
        reference=sum(g*density[c]/100 for c,g in foods.items())
        energy_meals[person,meal].append(measured+low-1.e-7<=reference<=measured+high+1.e-7)
        kcal_spans.append(high-low);scenario_count+=1
    if not meals: return {"passed":False,"reason":"No eligible retrospective scenarios"}
    by_person=defaultdict(list)
    for (p,_),hit in meals.items():by_person[p].append(all(hit))
    covered=sum(all(v) for v in meals.values())
    fraction=covered/len(meals);balanced=mean(mean(v) for v in by_person.values())
    median_norm=median(norm);p90_norm=float(np.quantile(norm,.9))
    return {
        "passed":cal["meals"]>=25 and cal["people"]>=5 and len(meals)>=25 and len(by_person)>=5 and
                  fraction>=.8 and balanced>=.75 and median_norm<=.5 and p90_norm<=.85,
        "meals":len(meals),"people":len(by_person),"covered_meals":covered,"meal_fraction":fraction,
        "participant_balanced_fraction":balanced,"unknown_target_observations":len(target_hit),
        "covered_target_observations":sum(target_hit),"target_fraction":mean(target_hit),"scenarios":scenario_count,
        "median_gram_width":median(spans),"p90_gram_width":float(np.quantile(spans,.9)),
        "median_fraction_of_possible_width":median_norm,"p90_fraction_of_possible_width":p90_norm,
        "energy_at_source_density":{"covered_meals":sum(all(v) for v in energy_meals.values()),
                                   "meals":len(meals),"median_kcal_width":median(kcal_spans),
                                   "p90_kcal_width":float(np.quantile(kcal_spans,.9))},
    }


def main():
    source,_,_=locked()
    release=read(OUT/"evaluation.json")["release_scopes"]
    if not release:
        raise ValueError("Corrected point estimator did not pass")
    if (OUT/"intervals.json").exists():
        raise FileExistsError("Interval confirmation already completed")
    rows,_=clean_rows("held_out",source)
    truth={r["meal"]:r for r in rows}
    density={f"dfood_{r['id']:03d}":r["kcal_per_100g"] for r in read(MENU)["foods"]}
    res={}
    for c in release:
        cal=calibration(c)
        res[c]={"calibration":cal,"held_out":evaluate(c,cal,truth,density)} if cal else {"passed":False}
    dump(OUT/"intervals.json",{
        "protocol_sha256":digest_file(SOURCE_AUDIT/"mass_interval_protocol.json"),
        "evaluation_sha256":digest_file(OUT/"evaluation.json"),"cells":res,
    })
    print(json.dumps(res,ensure_ascii=False))


if __name__=="__main__": main()
