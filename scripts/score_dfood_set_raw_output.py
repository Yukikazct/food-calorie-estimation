"""Verify frozen raw-image set predictions against the two allowed historical score cohorts."""

from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_dfood_single_dish_views import allowed_table_rows
from prepare_named_rgb_mass import MENU, digest, read, write_new
from score_dfood_photo_menus import references
from study_dfood_set_prediction import OUTPUT


def summarize(scale,guess,density):
    common=scale.keys() & guess.keys()
    missed=scale.keys()-guess.keys()
    extra=guess.keys()-scale.keys()
    residual={c:guess.get(c,0.)-scale.get(c,0.) for c in scale.keys()|guess.keys()}
    matched=sum(abs(residual[c]) for c in common)
    missing=sum(scale[c] for c in missed)
    spurious=sum(guess[c] for c in extra)
    return np.array((len(scale),len(guess),len(common),not missed and not extra,matched,missing,spurious,
                     sum(abs(v)*density[c] for c,v in residual.items()),abs(sum(v*density[c] for c,v in residual.items())),1.))


def totals(values):
    n,reported,hits,exact,matched,missed,extra,kcal,meal,meals=values
    return {"parts":int(n),"reported":int(reported),"hits":int(hits),"correct_menus":int(exact),"matched_grams_sum_absolute":float(matched),
            "missed_grams":float(missed),"extra_grams":float(extra),"mass_inclusive_g":(matched+missed+extra)/n,
            "energy_inclusive_kcal":kcal/n,"energy_per_meal_mae_kcal":meal/meals}


def main():
    folder=OUTPUT/"rgb"
    journal=folder/"responses.jsonl"
    if read(folder/"prediction_lock.json")["responses_sha256"]!=digest(journal):
        raise ValueError("Single-image forecasts must be locked before scoring")
    all_rows=[json.loads(s) for s in journal.read_text().splitlines()]
    verified={}
    density={r["id"]:r["kcal_per_100g"]/100. for r in read(MENU)}
    for role in ("development","calibration"):
        rows=[r for r in all_rows if r["role"]==role]
        work=read(OUTPUT/role/"predictions.json")
        by_photo={r["photo"]:r for r in work}
        assert len(rows)==len(by_photo) and {r['photo'] for r in rows}==set(by_photo)
        if role=="development":
            true=references()[0]
        else:
            true={r["id"]:{v["food_id"]:v["grams"] for v in r["portions"]} for r in allowed_table_rows(set(by_photo))}
        assert set(by_photo)==set(true)
        data={k:[] for k in ("incumbent","raw_rgb")};people=[]
        for r in rows:
            p=r["photo"];common=by_photo[p]["suggestions"]["incumbent"]
            for k,pred in (("incumbent",common),("raw_rgb",r["candidates"])):
                d={v["food_id"]:v["estimated_g"] for v in pred}
                assert len(d)==len(pred) and all(val>0 for val in d.values())
                data[k].append(summarize(true[p],d,density))
            people.append(by_photo[p]["person"])
        table={k:totals(np.sum(v,axis=0)) for k,v in data.items()}
        groups=sorted(set(people));by_group={k:np.stack([np.array(v)[np.asarray(people)==g].sum(axis=0) for g in groups]) for k,v in data.items()}
        ix=np.random.default_rng(20261126).integers(0,len(groups),size=(4000,len(groups)))
        quantities={}
        for k,stats in by_group.items():
            draws=stats[ix].sum(axis=1)
            quantities[k]=np.stack([(draws[:,4]+draws[:,5]+draws[:,6])/draws[:,0],draws[:,7]/draws[:,0],draws[:,8]/draws[:,9]],axis=1)
        interval=np.percentile(quantities["raw_rgb"]-quantities["incumbent"],[2.5,97.5],axis=0).T.tolist()
        verified[role]={"metrics":table,"paired_people_95": dict(zip(("inclusive_g","inclusive_kcal","meal_kcal"),interval,strict=True))}
    write_new(folder/"direct_scale_score.json",verified)
    print(json.dumps(verified,indent=2))


if __name__=="__main__":
    main()
