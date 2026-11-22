"""Verify cohort source identities, group independence, baseline metrics and live model replay."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/direct_mass_models_v1/single"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def equal(x,y, tol=1e-6):
    if not np.isclose(x,y,rtol=0,atol=tol):
        raise ValueError(f"Mismatch {x} / {y}")


def verify():
    protocol=read(OUT/"protocol.json")
    if protocol["cohort_sha256"]!=digest(OUT/"cohort.json"):
        raise ValueError("Cohort digest changed")
    for path,checksum in protocol["sources"].items():
        if digest(ROOT/path)!=checksum: raise ValueError("Source changed: "+path)
    rows=read(OUT/"cohort.json")
    ids=set(); units=set(); groups=defaultdict(set); train=defaultdict(list)
    for row in rows:
        d=row["domain"]; k=row["key"]; u=(d,row["unit"])
        if k in ids or u in units: raise ValueError("Repeated representative")
        if digest(ROOT/row["path"])!=row["sha256"]: raise ValueError("Changed photo")
        units.add(u);ids.add(k);groups[d,row["group"]].add(row["role"])
        if row["role"]=="train":train[d,row["food"]].append(row["grams"])
    if any(len(rs)!=1 for rs in groups.values()):raise ValueError("Mixed group split")
    for row in rows:
        grams=train[row["domain"],row["food"]]
        if row["train_samples"]!=len(grams) or row["train_dish_median"]!=(median(grams) if grams else None):
            raise ValueError("Training reference mismatch")
    for path in sorted(OUT.glob("*_development.json"))+sorted(OUT.glob("*_held_out.json")):
        d=read(path)
        if d["protocol_sha256"]!=digest(OUT/"protocol.json"):raise ValueError(str(path))
        for source,metric in d["scores"].items():
            sc=[r for r in rows if r["domain"]==source and r["role"]==d["role"]]
            predictions=d["predictions"]
            observed=[r for r in sc if predictions.get(r["key"]) is not None]
            paired=[r for r in observed if r["train_dish_median"] is not None]
            if (metric["eligible"],metric["returns"],metric["paired"])!=(len(sc),len(observed),len(paired)):
                raise ValueError("Unexpected sample counts")
            target=defaultdict(list);baseline=defaultdict(list)
            for r in paired:
                target[r["group"]].append(abs(r["grams"]-predictions[r["key"]]))
                baseline[r["group"]].append(abs(r["grams"]-r["train_dish_median"]))
            for values,field in ((target,"model"),(baseline,"same_food_train_median")):
                if values:
                    equal(metric[field]["mae"],mean(v for lst in values.values() for v in lst))
                    equal(metric[field]["group_mae"],mean(mean(v) for v in values.values()))
    cond=OUT/"conditional"
    fit=read(cond/"fit.json");choice=read(cond/"selection.json")
    if fit["features_sha256"]!=digest(cond/"features.npz") or choice["fit_sha256"]!=digest(cond/"fit.json"):
        raise ValueError("Conditional calibration provenance changed")
    if choice["development_sha256"]!=digest(cond/"development.json"):
        raise ValueError("Development changed after selection")
    development=read(cond/"development.json")
    chosen=min(development["decisions"],key=lambda a:development["decisions"][a]["mean_ratio"])
    if choice["candidate"]!=chosen:raise ValueError("Conditional choice was not based on development")
    scores=read(cond/"held_out.json")
    if list(scores["scores"])!=[chosen]:raise ValueError("Held-out evaluated extra choices")
    for role in ("development","held_out"):
        scores=read(cond/(role+".json"))["scores"]
        data=read(cond/(role+"_predictions.json"))
        for arm,records in data.items():
            for source,metrics in scores[arm].items():
                eligible=[r for r in records if r["source"]==source and r["estimate"] is not None]
                if metrics["returns"]!=len(eligible):raise ValueError("Conditional coverage mismatch")
                if eligible:
                    equal(metrics["mae"],mean(abs(r["estimate"]-r["actual"]) for r in eligible))
                    equal(metrics["train_median_mae"],mean(abs(r["median"]-r["actual"]) for r in eligible))
    return {"photos_sha256_verified":len(rows),"group_partitions":len(groups),"fixed_model_result_files":len(list(OUT.glob("*_development.json")))+len(list(OUT.glob("*_held_out.json"))),"independent_scores_verified":True,"conditional_selected_on_development":chosen}


def replay(device):
    from foodcal.chinese_plate import ChinesePlateEstimator
    from foodcal.mass import MassEstimator
    from PIL import Image,ImageOps

    sources=read(OUT/"cohort.json")
    plate=ChinesePlateEstimator(device=device)
    frame=MassEstimator(ROOT/"models/food_mass/best.pt",device=device)
    output=[]
    for role in ("development","held_out"):
        expected_plate=read(OUT/f"plate_{role}.json")["predictions"]
        expected_frame=read(OUT/f"frame_{role}.json")["predictions"]
        for domain in ("dfood","fpb","n5k","ecustfd"):
            sample=sorted((r for r in sources if r["role"]==role and r["domain"]==domain),
                          key=lambda r:sha256(("foodcal-single-runtime/"+r["key"]).encode()).hexdigest())[:2]
            for row in sample:
                with Image.open(ROOT/row["path"]) as photo:
                    image=ImageOps.exif_transpose(photo).convert("RGB")
                full=frame.estimate(image)["grams_estimate"]
                located=plate.predict(image)
                amount=(located.get("total") or {}).get("grams")
                expected=expected_plate[row["key"]]
                equal(full,expected_frame[row["key"]],.25)
                if (amount is None)!=(expected is None):raise ValueError("Plate abstention differs")
                if amount is not None:equal(amount,expected,.25)
                output.append({"id":row["key"],"role":role,"domain":domain,"frame_grams":full,
                               "plate_grams":amount,"frame_cached_grams":expected_frame[row["key"]],"plate_cached_grams":expected})
    return output


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="mps",choices=("mps","cpu"))
    options=ap.parse_args()
    result=verify()
    result["production_replay"]=replay(options.device)
    (OUT/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("verified",result["photos_sha256_verified"],"source image digests and",len(result["production_replay"]),"two-model live inferences",flush=True)
