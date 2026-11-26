"""Open only training and historical labels after verifying both sealed CPU prediction sets."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from prepare_clip_named_portions import INVALID_NAMES, OUT, RGB, ROOT, TRAIN, digest, read, write


def measured(source, allowed):
    """Parse weight and energy columns only for approved training/historical image IDs."""
    target={}
    for path in sorted((source/"metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as stream:
            for line in stream:
                photo=line.partition(",")[0]
                if photo not in allowed:
                    continue
                if photo in target:
                    raise ValueError("Ambiguous original ingredient receipt")
                cols,=csv.reader([line])
                entries=defaultdict(lambda:[0.,0.])
                for i in range(6,len(cols),7):
                    name=cols[i+1].strip().casefold()
                    weight=float(cols[i+2])
                    if weight>0:
                        entries[name][0]+=weight
                        entries[name][1]+=float(cols[i+3])
                target[photo]=dict(entries)
    assert target.keys()==allowed
    return target


def metrics(rows,method):
    chosen=[r for r in rows if r["values"].get(method) is not None]
    if not chosen:
        return {"n":0,"of":len(rows),"coverage":0.}
    a=np.array([r["values"][method]-r["grams"] for r in chosen])
    abs_error=np.abs(a)
    result={"n":len(chosen),"of":len(rows),"coverage":len(chosen)/len(rows),"mae_g":float(abs_error.mean()),
            "bias_g":float(a.mean()),"p90_absolute_g":float(np.quantile(abs_error,.9)),
            "mae_reference_kcal":float(np.mean(abs_error*[r["density"] for r in chosen]))}
    for field in ("name","session","component"):
        parts=defaultdict(list)
        for r,err in zip(chosen,abs_error,strict=True):
            parts[r[field]].append(err)
        result[field+"_macro_mae"]=float(np.mean([np.mean(v) for v in parts.values()]))
        result[field+"_count"]=len(parts)
    return result


def paired(rows,first,second):
    by=defaultdict(list)
    for r in rows:
        x,y=r["values"].get(first),r["values"].get(second)
        if x is not None and y is not None:
            by[r["component"]].append(abs(x-r["grams"])-abs(y-r["grams"]))
    if not by:
        return {"n":0}
    size=np.array([len(v) for v in by.values()])
    sums=np.array([sum(v) for v in by.values()])
    draw=np.random.default_rng(30402).integers(0,len(size),size=(5000,len(size)))
    interval=np.quantile(sums[draw].sum(axis=1)/size[draw].sum(axis=1),[.025,.975]) if len(by)>1 else None
    return {"n":int(size.sum()),"components":len(by),"delta_mae_g":float(sums.sum()/size.sum()),
            "component_resampling_95":interval.tolist() if interval is not None else None}


def summary(rows):
    if not rows:
        return {"n":0}
    methods=sorted(set().union(*(r["values"] for r in rows)))
    return {"n":len(rows),"methods":{m:metrics(rows,m) for m in methods},
            "fixed_minus_reference":{m:paired(rows,"fixed_blend",m) for m in methods if m!="fixed_blend"},
            "image_neighbors_minus_semantic":paired(rows,"image_neighbors","semantic_prior")}


def breakdown(rows):
    classes=defaultdict(list)
    for r in rows:
        classes[r["name"]].append(r)
    detailed=[]
    for n,records in classes.items():
        labels=Counter(r["neighbor"] for r in records)
        values=metrics(records,"fixed_blend")
        detailed.append({"ingredient":n,"positive_observations":len(records),
                         "nearest_names_and_queries":dict(labels),"fixed_mae_g":values["mae_g"],
                         "fixed_bias_g":values["bias_g"],"semantic_mae_g":metrics(records,"semantic_prior")["mae_g"],
                         "generic_mae_g":metrics(records,"global_median")["mae_g"]})
    return sorted(detailed,key=lambda z:(-z["fixed_mae_g"],z["ingredient"]))


def main():
    locked=read(OUT/"prediction_lock.json")
    assert digest(OUT/"oof_lock.json")==locked["oof_sha256"]
    assert digest(OUT/"model.npz")==locked["model_sha256"]
    assert digest(OUT/"historical_predictions.json")==locked["predictions_sha256"]
    old=read(RGB/"scored.json")
    old_lookup={r["query_id"]:r for r in old}
    train=read(TRAIN/"train.json")
    images={r["photo"]:r for r in train}
    assert len(images)==len(train)
    source=measured(ROOT/"data/raw/nutrition5k",set(images)|{r["photo"] for r in old})
    for name,ref in images.items():
        assert {k:v[0] for k,v in source[name].items()}==ref["grams"]
    expected={(r["photo"],n) for r in train for n in r["grams"] if n not in INVALID_NAMES}
    excluded=Counter(n for r in train for n in r["grams"] if n in INVALID_NAMES)
    oof=read(OUT/"oof_lock.json")
    plan=read(OUT/"protocol.json")
    modes={"ordinary":[],"unseen":[]}
    seen={m:set() for m in modes}
    controls=[]
    legacy_oof={}
    legacy_choice=read(RGB/"model.json")["method"]
    for k in range(4):
        for r in read(RGB/f"fold_{k}.json")["records"]:
            key=(train[r["idx"]]["photo"],r["name"])
            assert key not in legacy_oof
            legacy_oof[key]=(r["values"]["pool_24"],r["values"][legacy_choice],r["rank"])
    for tag,file_hash in oof["folds_sha256"].items():
        file=OUT/(tag+".json")
        assert digest(file)==file_hash
        fold=read(file)
        split=fold["name_fold"]
        mode="ordinary" if split<0 else "unseen"
        allowed=set(plan["vocabulary"]) if split<0 else set(plan["vocabulary"])-set(plan["name_folds"][split])
        assert set(fold["fitted_names"])<=allowed
        for obs in fold["queries"]:
            name=obs["name"]; ref=images[obs["photo"]]
            assert ref["validation_group"] in plan["photo_folds"][fold["scene_fold"]]
            assert all(p["name"] in allowed for p in obs["nearest"])
            if split>=0:
                assert name in plan["name_folds"][split] and obs["predictions"]["closed_name_median"] is None
            if obs["presence"]=="known_absent":
                assert name not in ref["grams"] and mode=="ordinary"
                controls.append(obs["predictions"]["fixed_blend"])
                continue
            key=(obs["photo"],name)
            assert key in expected and key not in seen[mode]
            seen[mode].add(key)
            actual,energy=source[obs["photo"]][name]
            ranking=sorted(source[obs["photo"]],key=lambda n:(-source[obs["photo"]][n][0],n))
            vals=dict(obs["predictions"])
            if mode=="ordinary" and key in legacy_oof:
                vals["legacy_pool"],vals["legacy_direct"],_=legacy_oof[key]
            modes[mode].append({"photo":obs["photo"],"name":name,"grams":actual,"density":energy/actual,
                                "values":vals,"rank":ranking.index(name)+1,"known":name in fold["fitted_names"],
                                "session":ref["group"],"component":ref["validation_group"],
                                "neighbor":obs["nearest"][0]["name"]})
    assert all(keys==expected for keys in seen.values())
    assert len(controls)==len(train)
    historical=[]
    for obs in read(OUT/"historical_predictions.json"):
        ref=old_lookup[obs["query_id"]]
        assert (obs["photo"],obs["name"])==(ref["photo"],ref["name"])
        actual,energy=source[obs["photo"]][obs["name"]]
        assert abs(actual-ref["grams"])<1e-7 and abs(energy/actual-ref["kcal_per_g"])<1e-5
        vals=obs["predictions"]|{"legacy_direct":ref["candidate"],"legacy_pool":ref["pool_24"],"food_r1":ref["food_r1"]}
        historical.append({"photo":obs["photo"],"name":obs["name"],"grams":actual,"density":energy/actual,
                           "values":vals,"rank":ref["rank"],"session":ref["group"],"component":ref["group"]})
    assert len(historical)==len(old_lookup)==90
    report={"protocol":digest(OUT/"protocol.json"),"prediction_lock":digest(OUT/"prediction_lock.json"),
            "nonfood_marker_observations_excluded":dict(excluded),"ordinary_rare_names_absent_from_fit":sum(not r["known"] for r in modes["ordinary"]),
            "absent_controls":{"queries":len(controls),"positive_grams":sum(x>0 for x in controls),"median_g":float(np.median(controls)),
                               "scope":"Names absent from the official ingredient inventory; all models here assume a supplied present item."},
            "modes":{m:{"all":summary(rows),"heaviest":summary([r for r in rows if r["rank"]==1]),
                        "top3":summary([r for r in rows if r["rank"]<=3])} for m,rows in (modes|{"historical":historical}).items()}}
    matched_legacy=[r for r in modes["ordinary"] if "legacy_direct" in r["values"]]
    report["ordinary_exact_legacy_overlap"]=summary(matched_legacy)
    report["by_ingredient_unseen"]=breakdown(modes["unseen"])
    write(OUT/"results.json",report)
    for mode in report["modes"]:
        metrics_by=report["modes"][mode]["all"]["methods"]
        print(mode, {m: round(z["mae_g"],2) if z["n"] else None for m,z in metrics_by.items()})


if __name__=="__main__":
    main()
