"""Read-only independent recomputation of the Café 2 whole-meal reference, coverage and paired comparisons."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs"
OUT = RUN / "nutrition5k_cafe2_native_meal_v1"
STUDENT = RUN / "cafe1_sourced_meal_energy_v1"
PUBLIC = RUN / "foodlmm_native_energy_v1"
RAW = ROOT / "data/raw/nutrition5k/metadata"


def read(p):
    return json.loads(p.read_text())


def file_sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_digest(p, expected):
    if file_sha(p) != expected:
        raise ValueError(f"Different digest for {p}")


def approx(x,y):
    if x is None or y is None:
        if x is not y: raise ValueError(f"Missing value mismatch: {x} versus {y}")
    elif not math.isclose(x,y,rel_tol=1.e-9,abs_tol=1.e-8):
        raise ValueError(f"Difference: {x} versus {y}")


def training():
    spec=read(STUDENT/"selection.json")
    path=STUDENT/"train_oof.json"
    require_digest(path,spec["oof_hash"])
    rows=read(path)
    if len(rows)!=1873 or len({r["photo"] for r in rows})!=1873:
        raise ValueError("Training OOF source incomplete")
    with (RAW/"dish_metadata_cafe1.csv").open(newline="") as handle:
        by_id={r[0]:(float(r[2]),float(r[1])) for r in csv.reader(handle)}
    candidates=tuple(rows[0]["methods"])
    errors={}
    groups=sorted({r["group"] for r in rows})
    for m in candidates:
        accum=defaultdict(list)
        for r in rows:
            orig=np.asarray(by_id[r["photo"]],dtype=np.float32).astype(float)
            if list(orig)!=r["grams_kcal"]:
                raise ValueError("OOF training target differs from official Café 1")
            diff=abs(orig-np.asarray(r["methods"][m]))
            accum[r["group"]].append(diff)
        full=np.concatenate([np.asarray(accum[x]) for x in groups])
        grouped=np.array([np.mean(accum[x],axis=0) for x in groups])
        criterion=.5*(full[:,1].mean()+grouped[:,1].mean())
        approx(criterion,spec["oof"][m]["criterion"])
        approx(full[:,0].mean(),spec["oof"][m]["mass_mae"])
        errors[m]=(criterion,grouped[:,0].mean(),m)
    best=min(errors,key=errors.get)
    if best!=spec["chosen"]: raise ValueError("Training selection failed to reproduce")
    return best


def quantities(photo_ids):
    with (RAW/"ingredients_metadata.csv").open(newline="") as handle:
        density={int(r["id"]):Decimal(r["cal/g"]) for r in csv.DictReader(handle)}
    source={}
    with (RAW/"dish_metadata_cafe2.csv").open(newline="") as handle:
        for row in csv.reader(handle):
            if row[0] not in photo_ids:continue
            mass,energy=Decimal(row[2]),Decimal(row[1])
            components=[row[k:k+7] for k in range(6,len(row),7)]
            rebuilt=sum(Decimal(c[2])*density[int(c[0].split("_")[1])] for c in components)
            ok = energy>0 and abs(energy-rebuilt)<=max(Decimal(1),Decimal(".01")*rebuilt)
            source[row[0]]={"official_mass_g":float(mass) if mass>0 else None,
                "official_energy_kcal":float(energy) if energy>0 else None,"ingredient_density_kcal":float(rebuilt),
                "official_positive_and_density_agree_kcal":float(energy) if ok else None}
    if set(source)!=photo_ids: raise ValueError("Official Café2 labels incomplete")
    return source


def native_total(markers, field):
    tag={"grams":"[MASS_TOTAL]","kcal":"[CAL_TOTAL]"}[field]
    values=[v["value"] for v in markers if v["marker"]==tag]
    if len(values)==1 and values[0] is not None and math.isfinite(values[0]) and values[0]>0:
        return values[0]
    return None


def distribution(err):
    if not err:
        return None,None,None
    return float(np.mean(np.abs(err))),float(np.mean(err)),float(np.median(np.abs(err)))


def check():
    manifest=read(OUT/"protocol.json")
    require_digest(Path(__file__),read(OUT/"verification_plan.json")["checker_sha256"])
    require_digest(OUT/"input_images.json",manifest["images_sha256"])
    images=read(OUT/"input_images.json")
    ids={r["photo"] for r in images}
    dpf_path=OUT/"dpf_predictions.jsonl"
    native_path=PUBLIC/"predictions.jsonl"
    local_path=STUDENT/"cafe2.json"
    require_digest(dpf_path,read(OUT/"dpf_lock.json")["predictions_sha256"])
    require_digest(native_path,read(PUBLIC/"prediction_lock.json")["sha256"])
    require_digest(local_path,read(STUDENT/"cafe2_lock.json")["sha256"])
    result=read(OUT/"results.json")
    require_digest(OUT/"scored_rows.json",result["scored_source_sha256"])
    by_img={s["photo"]:s for s in read(OUT/"scored_rows.json")}
    if set(by_img)!=ids:raise ValueError("Scored data covers different photos")
    source=quantities(ids)
    best=training()
    dpf={r["photo"]:r["native_heads"] for s in dpf_path.read_text().splitlines() if (r:=json.loads(s))}
    by_local={r["photo"]:r["results"] for r in read(local_path)}
    public={}
    with native_path.open() as f:
        for line in f:
            if '"cohort": "cafe2"' in line:
                r=json.loads(line);public[r["photo"]]=r["markers"]
    if public.keys()!=ids or dpf.keys()!=ids or by_local.keys()!=ids:raise ValueError("Incomplete model coverage")
    checks=0
    for which in ("official_mass_g","official_energy_kcal","official_positive_and_density_agree_kcal","ingredient_density_kcal"):
        field="grams" if which=="official_mass_g" else "kcal"
        native_field="mass" if field=="grams" else "calories"
        stems=tuple(next(iter(by_local.values())))
        values={}
        for img in images:
            i=img["photo"]
            y=source[i][which]
            approx(y,by_img[i]["truth"][which])
            forecasts={m:by_local[i][m][field] for m in stems}
            raw_dpf=dpf[i][native_field]
            forecasts["dpf"]=raw_dpf if raw_dpf is not None and raw_dpf>0 else None
            forecasts["foodlmm"]=native_total(public[i],field)
            for m,v in forecasts.items():
                approx(v,by_img[i]["predictions"][m][field])
            if y is not None:
                values[i]=(y,forecasts,img["group"])
        for mode in ("all_eligible","three_model_intersection"):
            subset=values if mode=="all_eligible" else {k:v for k,v in values.items() if all(v[1][m] is not None for m in (best,"dpf","foodlmm"))}
            ref=result["results"][which][mode]
            if set(subset)!=set(ref["ids"]):raise ValueError("Wrong reference denominator")
            for m in (*stems,"dpf","foodlmm"):
                err=[v[m]-y for y,v,_ in subset.values() if v[m] is not None]
                reported=ref["methods"][m]
                if len(err)!=reported["n"]:raise ValueError("Wrong output coverage")
                for v,k in zip(distribution(err),("mae","bias","median_abs_error"),strict=True):
                    approx(v,reported[k])
                checks+=1
            for a,b in ((best,"dpf"),(best,"foodlmm"),("dpf","foodlmm"),(best,"median")):
                paired=sorted((g, abs(guess[a]-y)-abs(guess[b]-y)) for y,guess,g in subset.values() if guess[a] is not None and guess[b] is not None)
                if not paired:
                    approx(None,ref["paired"][a+"_minus_"+b]["delta_mae"]);continue
                if len(paired)!=len({g for g,_ in paired}):raise ValueError("Expected one meal per scan session")
                delta=np.asarray([v for _,v in paired])
                p=ref["paired"][a+"_minus_"+b]
                approx(float(delta.mean()),p["delta_mae"])
                if len(delta)>2:
                    rng=np.random.default_rng(20261126)
                    draws=rng.choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
                    for value,gold in zip(np.percentile(draws,[2.5,97.5]),p["lo_hi_95"],strict=True):
                        approx(float(value),gold)
    print(f"{best}: {len(ids)} paired source meals, 1873 original training labels and {checks} method/denominator metrics independently verified.")


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("phase",choices=("freeze","check"))
    if args.parse_args().phase=="check":
        check()
    else:
        path=OUT/"verification_plan.json"
        value={"checker_sha256":file_sha(Path(__file__)),"input_plan_sha256":file_sha(OUT/"protocol.json"),
               "method":"Independent Decimal calculation from original meal and density tables, native token cardinality/positivity checks, raw DPF heads, full Café1 train-only criterion, and paired session CIs over the same IDs. No write during the check."}
        with path.open("x",encoding="utf8") as f:f.write(json.dumps(value,indent=2)+"\n")
