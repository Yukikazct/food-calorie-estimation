"""Evaluate visual area of independently named, source-aligned rice silhouettes."""
import argparse
from collections import Counter, defaultdict
from statistics import mean, median
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_dfood_weighed_masks import OUT, ROOT, digest, read
from fetch_dfood_portion_images import save

ARMS = ("dish_median","frame_area","plate_area","plate_area_3d")
CHOSEN = ("plate_area","plate_area_3d")


def prepare(rows):
    prepared=[];excluded=Counter()
    for r in rows:
        reason=None; box=r["plate_bbox"]
        if not box: reason="plate_not_located_or_orientation_unconfirmed"
        else:
            path=ROOT/r["mask_path"]
            if digest(path.read_bytes())!=r["mask_sha256"]:raise ValueError("Mask changed")
            with Image.open(path) as f: pixels=np.asarray(f)==r["mask_index"]
            hh,ww=pixels.shape
            l,t,rt,b=np.asarray(box)*[ww,hh,ww,hh]
            area=int(pixels.sum())
            inside=int(pixels[max(int(t),0):min(int(np.ceil(b)),hh),max(int(l),0):min(int(np.ceil(rt)),ww)].sum())
            scaled=area/(np.pi/4*(rt-l)*(b-t))
            if area<64 or inside < .90*area or scaled<=0 or scaled>1:
                reason="rice_mask_or_dishware_geometry_outside_scope"
        if reason:
            excluded[reason]+=1; continue
        prepared.append({**r, "frame_area":area/(ww*hh),"plate_area":float(scaled)})
    return prepared,dict(excluded)


def fit(rows):
    stats={};items=defaultdict(list)
    for r in rows:items[r["food_id"]].append(r)
    for code,group in sorted(items.items()):
        if len(group)<6 or len({r["group"] for r in group})<3:continue
        stats[str(code)]={"grams":median(r["grams"] for r in group), "n":len(group),
                          "groups":len({r["group"] for r in group})}
    viable=[r for r in rows if str(r["food_id"]) in stats]
    model={"codes":stats,"arms":{}}
    for feat in ("frame_area","plate_area"):
        for c in stats:
            group=items[int(c)]
            logs=np.log([r[feat] for r in group])
            stats[c][feat+"_mid"]=float(np.median(logs))
        # Share the slope across codes; use class-specific baseline and observed feature median.
        x=np.array([np.log(r[feat])-stats[str(r["food_id"])][feat+"_mid"] for r in viable])
        y=np.array([np.log(r["grams"]/stats[str(r["food_id"])]["grams"]) for r in viable])
        s=float(np.clip((x@y)/(1.+x@x),0,1.5)) if viable else 0.
        model["arms"][feat]=s
    return model


def predict(rows,model):
    records=[]
    for r in rows:
        if str(r["food_id"]) not in model["codes"]:continue
        spec=model["codes"][str(r["food_id"])]; base=spec["grams"]
        predicted={"dish_median":base}
        for name in ARMS[1:]:
            feat=name if name!="plate_area_3d" else "plate_area"
            power=1.5 if name=="plate_area_3d" else model["arms"][feat]
            predicted[name]=float(np.clip(base*np.exp(power*(np.log(r[feat])-spec[feat+"_mid"])),1,5000))
        records.append({k:r[k] for k in ("id","meal","group","food_id","grams","frame_area","plate_area")} | predicted)
    return records


def summarize(rows):
    if not rows:return {}
    by_group=defaultdict(list)
    for r in rows:by_group[r["group"]].append(r)
    def mae(obs, arm):return mean(abs(r["grams"]-r[arm]) for r in obs)
    return {"meals":len(rows),"people":len(by_group),"foods":dict(Counter(r["food_id"] for r in rows)),
            "metrics":{a:{"mae_g":mae(rows,a),"participant_mae_g":mean(mae(people,a) for people in by_group.values()),
                          "p90_ae_g":float(np.quantile([abs(r["grams"]-r[a]) for r in rows],.9))}
                       for a in ARMS}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("plan","development","confirm"))
    p.add_argument("--manifest",type=Path,default=OUT/"accepted.jsonl")
    p.add_argument("--output",type=Path,default=OUT/"area_geometry")
    args=p.parse_args();dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    script_sha=digest(Path(__file__).read_bytes())
    protocol={"implementation":script_sha,"covariates":"Only mask geometry and detector dishware bbox; no RGB text, weight display or identities as features. The two blinded reviewers independently chose source silhouette IDs. Exclude if orientation or plate missing, <64 mask pixels, <90% of the mask in the detected box, or mask area above ellipse area.",
              "model":"At least 6 independent training meals and 3 participants per rice type. Training dish median, class-centred log frame-area or plate-area with one shared training-only ridge slope (lambda 1, clamped to [0,1.5]), and a fixed 1.5 dimensional power. Compare on same eligible queries. All arms use only the user-confirmed rice type as label. For selection choose between two scaled-area arms by development participant-balanced MAE; break ties toward fitted area.",
              "gate":"Require >=20 development and separately >=20 held-out distinct meals and >=5 participants, >=5% MAE improvement versus BOTH dish median and frame-area, plus lower participant-balanced MAE on both roles. Publicly available previously studied cohort; the held-out role will be scored once only if the locked development gate passes. No app placement on this oracle-mask study."}
    if args.stage=="plan":
        with (dest/"protocol.json").open("x") as f:json.dump(protocol,f,indent=2)
        return
    if read(dest/"protocol.json")!=protocol:raise ValueError("Study changed after freezing")
    raw=[json.loads(line) for line in args.manifest.read_text().splitlines()]
    if len({r["meal"] for r in raw})!=len(raw):raise ValueError("Repeated meals")
    if args.stage=="development":
        tr,e1=prepare([r for r in raw if r["role"]=="train"]);dev,e2=prepare([r for r in raw if r["role"]=="development"])
        model=fit(tr);obs=predict(dev,model);metrics=summarize(obs);choice=None;gate=False
        if metrics:
            arm=metrics["metrics"]; choice=min(CHOSEN,key=lambda k:arm[k]["participant_mae_g"])
            gate=bool(metrics["meals"]>=20 and metrics["people"]>=5 and
                      all(arm[choice]["mae_g"]<=.95*arm[b]["mae_g"] and arm[choice]["participant_mae_g"]<arm[b]["participant_mae_g"] for b in ("dish_median","frame_area")))
        data={"train_input":sum(r["role"]=="train" for r in raw),"train_exclusions":e1,
              "development_input":sum(r["role"]=="development" for r in raw),"development_exclusions":e2,
              "model":model,"development":metrics,"choice":choice,"gate":gate,
              "manifest_sha256":digest(args.manifest.read_bytes()),"development_predictions":obs}
        save(dest/"development.json",(json.dumps(data,indent=2)+"\n").encode())
        print(json.dumps({k:v for k,v in data.items() if k not in ("development_predictions","model")}))
        return
    lock=read(dest/"development.json")
    if lock["manifest_sha256"]!=digest(args.manifest.read_bytes()):raise ValueError("Manifest changed; refreeze on the final reviewed cohort")
    if not lock["gate"]:raise ValueError("Development gate failed; held-out labels remain unscored")
    held,e=prepare([r for r in raw if r["role"]=="held_out"])
    obs=predict(held,lock["model"]);s=summarize(obs);arm=s["metrics"];pick=lock["choice"]
    gate=bool(s["meals"]>=20 and s["people"]>=5 and all(arm[pick]["mae_g"]<=.95*arm[b]["mae_g"] and
              arm[pick]["participant_mae_g"]<arm[b]["participant_mae_g"] for b in ("dish_median","frame_area")))
    with (dest/"held_out.json").open("x") as f:json.dump({"summary":s,"exclusions":e,"passed":gate,"predictions":obs},f,indent=2)
    print(s,gate)


if __name__=="__main__":main()
