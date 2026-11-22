"""Source-disjoint calibration of single-food gram predictions after an exact dish is confirmed."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_single_food_mass import ROOT, OUT as DIRECT, MIXED, SOURCES, image_for, read, save, sha

OUT = DIRECT / "conditional"
ARMS = ("residual", "neighbors", "combined")


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/"protocol.json").exists():
        raise FileExistsError("Conditional model protocol already frozen")
    save(OUT/"protocol.json", {
        "cohort":sha(DIRECT/"cohort.json"), "source_protocol":sha(DIRECT/"protocol.json"),
        "question":"After a user confirms one exact food and a single-food image, do the physical size cues beat a same-food measured training median?",
        "population":"Same preselected capture/participant-disjoint photos as direct study. Include all dish categories with >=2 distinct groups with matching single-food reference in training. No class selected on validation or test. No category guessed for the customer. Only exact within-source annotated IDs used in this study.",
        "features":"Frozen deployed Nutrition5k frame estimate, automatic DFood plate model estimate, and cosine similarity of automatically located Chinese-CLIP plate crops. Preserve no-location as abstention. No gram, source-derived size category, dish code or scale readout is passed to the image models; image backgrounds and visible scale displays can still affect predictions.",
        "labels":"Same-dish training log median, dispersion and model medians available at prediction. A training row never contributes to its own group's references. Physical groups in each source disjoint across training, development and test. The coefficients used to predict any source are fitted on the three other sources only; the target source supplies only its previously measured reference library. Frame/plate encoders and gram heads are unchanged.",
        "candidates":"Fixed robust linear correction on within-dish, standardized frame and plate log-prediction differences; cosine top-3 same-dish measured neighbors; equal geometric average of those two. Shrink neighbor estimate toward the train median when neighbor weights are broad. No hyperparameter search, source/food-specific fitting, or clipping learned using outcomes. Training features standardized within the matching dish, actual-food median in grams defines the comparison.",
        "selection":"Across categories and the adequately represented sources, choose the lowest unweighted across-source group-MAE ratio on development; require ratio <=0.9, improvement on >=2 sources in both ordinary and group-equal MAE. A source is represented when >=10 held-out physical/participant groups and >=12 group-food units return estimates. Require >=70% response among foods with sufficient references, and no represented source >10% worse than its median. All roles show support/coverage denominators separately. Require both development and unchanged final holdout gates plus strictly positive gains in a 95% paired, source-stratified group bootstrap interval for overall group-weighted relative improvement. No eligible source/food subgroup selection on held-out. If gates fail there is no user-facing model.",
        "scope":"Small reference-library evaluation, not a commercial accuracy comparison. Participant group counts and absent class support are explicitly disclosed. Usable only if user explicitly confirms single-food composition and an available food reference."})


def metadata():
    import torch
    from foodcal.chinese_portions import PlateLocator, encoder_tokens, plate_box, plate_image
    from foodcal.mass import load_mass_checkpoint, mass_transform
    from prepare_multidomain_mass import BASELINE, CLIP, LOCATOR, feature_path
    from study_multidomain_mass import prior_head
    from transformers import ChineseCLIPModel

    rows = read(DIRECT/"cohort.json")
    crop_head = prior_head()
    net = detector = frame = None
    transform = mass_transform()
    seen, tokens, values = [], [], []
    with torch.inference_mode():
        for i,r in enumerate(rows):
            if r["domain"] == "ecustfd":
                if detector is None:
                    detector = PlateLocator(model_dir=LOCATOR,device="mps")
                    net = ChineseCLIPModel.from_pretrained(CLIP, local_files_only=True).eval().to("mps")
                    frame,_ = load_mass_checkpoint(BASELINE,"mps")
                image = image_for(r)
                mass = float(frame(transform(image).unsqueeze(0).to("mps")).item())
                box = plate_box(image,detector)
                feats = encoder_tokens(net,[plate_image(image,box)],"clip").cpu().half().float() if box is not None else None
            else:
                with np.load(feature_path(r),allow_pickle=False) as d:
                    if str(d["source_sha"]) != r["sha256"]:
                        raise ValueError("Cached feature points to another photo")
                    mass = float(d["deployed_total"])
                    feats = torch.from_numpy(d["clip"].astype(np.float32)).unsqueeze(0) if d["plate"].size else None
            seen.append(r["key"])
            if feats is None:
                tokens.append(np.zeros(512,np.float32))
                values.append([mass,0.])
            else:
                total = float(crop_head(feats)[0].item())
                embedding = feats[0,0].numpy()
                tokens.append(embedding / max(float(np.linalg.norm(embedding)), 1e-12))
                values.append([mass,total])
            if i % 300 == 0:
                print("features", i+1, len(rows),flush=True)
    np.savez_compressed(OUT/"features.npz", keys=seen, embeddings=np.stack(tokens), mass=np.array(values))
    print("features sha",sha(OUT/"features.npz"),flush=True)


def units():
    rows = read(DIRECT/"cohort.json")
    with np.load(OUT/"features.npz",allow_pickle=False) as data:
        if list(data["keys"]) != [r["key"] for r in rows]:
            raise ValueError("Conditional features do not match locked cohort")
        weights, embeddings = data["mass"], data["embeddings"]
    return rows,weights,embeddings


def anchors(rows):
    mapping = defaultdict(list)
    for i,r in enumerate(rows):
        if r["role"] == "train":
            mapping[r["domain"],r["food"]].append(i)
    return mapping


def inputs(rows, weights, features, index, training, source_map):
    row=rows[index]
    refs=[j for j in source_map[row["domain"],row["food"]]
          if not training or rows[j]["group"] != row["group"]]
    if len({rows[j]["group"] for j in refs}) < 2:
        return None, False
    if weights[index,1] <= 0:
        return None, True
    located=[j for j in refs if weights[j,1]>0]
    if len({rows[j]["group"] for j in located}) < 2:
        return None, True
    baseline = float(np.median([rows[j]["grams"] for j in refs]))
    measured = np.log([rows[j]["grams"] for j in located])
    logs = np.log(weights[located])
    center=np.median(logs,axis=0)
    # Floors limit sensitivity to repeat views and exactly equal logged serving sizes.
    spread=np.maximum(np.median(np.abs(logs-center),axis=0),.12)
    yscale=float(np.clip(np.median(np.abs(measured-math.log(baseline))),.08,.7))
    x=np.clip((np.log(weights[index])-center)/spread,-3.,3.)
    similarity=np.clip(features[located]@features[index],-1.,1.)
    order=np.argsort(-similarity,kind="stable")[:3]
    probabilities=np.exp((similarity[order]-similarity[order].max())/.04)
    probabilities/=probabilities.sum()
    neighbor=float(np.exp(.75*(probabilities@measured[order])+.25*math.log(baseline)))
    return (baseline,yscale,x,neighbor),True


def fit():
    rows,mass,emb=units()
    amap=anchors(rows)
    train=[]
    for index,r in enumerate(rows):
        if r["role"]!="train":
            continue
        data,_=inputs(rows,mass,emb,index,True,amap)
        if data:
            baseline,scale,x,_=data
            y=np.clip(math.log(r["grams"]/baseline)/scale,-4.,4.)
            train.append((r["domain"],r["group"],x,y))
    coefficients={}
    for source in SOURCES:
        other=[t for t in train if t[0]!=source]
        counts=Counter((s,g) for s,g,x,y in other)
        n_groups={s:len({g for domain,g,x,y in other if domain==s}) for s in SOURCES if s!=source}
        w=np.array([1/(counts[s,g]*n_groups[s]) for s,g,x,y in other])
        w /= w.sum()
        x=np.stack([t[2] for t in other])
        y=np.array([t[3] for t in other])
        beta=np.zeros(x.shape[1])
        for _ in range(15):
            residual=np.abs(y-x@beta)
            robust=w/np.maximum(1.,residual)
            beta=np.linalg.solve(x.T@(robust[:,None]*x)+.1*np.eye(x.shape[1]),x.T@(robust*y))
        coefficients[source]=beta.tolist()
    save(OUT/"fit.json",{"cohort_sha256":sha(DIRECT/"cohort.json"),"features_sha256":sha(OUT/"features.npz"),
                         "training_source_counts":dict(Counter(t[0] for t in train)),"coefficients":coefficients})


def metrics(records):
    out={}
    for source in SOURCES:
        source_rows=[r for r in records if r["source"]==source]
        eligible=[r for r in source_rows if r["has_reference"]]
        observed=[r for r in eligible if r.get("estimate") is not None]
        by_group=defaultdict(list)
        for r in observed:
            by_group[r["group"]].append((abs(r["actual"]-r["estimate"]),abs(r["actual"]-r["median"])))
        group_scores=[np.mean(v,axis=0) for v in by_group.values()]
        a,b=np.mean([v for values in by_group.values() for v in values],axis=0) if observed else (None,None)
        ga,gb=np.mean(group_scores,axis=0) if observed else (None,None)
        out[source]={"cohort":len(source_rows),"eligible_food_reference":len(eligible),"returns":len(observed),
                     "independent_groups":len(by_group),"coverage_given_reference":len(observed)/len(eligible) if eligible else 0,
                     "mae":a,"train_median_mae":b,"group_mae":ga,"train_median_group_mae":gb,
                     "represented":len(by_group)>=10 and len(observed)>=12,
                     "paired_group_values":{g:np.mean(v,axis=0).tolist() for g,v in by_group.items()}}
    return out


def decision(summary):
    represented=[v for v in summary.values() if v["represented"]]
    if not represented: return {"pass":False,"mean_ratio":None}
    ratios=[v["group_mae"]/v["train_median_group_mae"] for v in represented]
    rng=np.random.default_rng(12345)
    bootstrap=[]
    for v in represented:
        pairs=np.array(list(v["paired_group_values"].values()))
        resamples=pairs[rng.integers(0,len(pairs),size=(4000,len(pairs)))].mean(axis=1)
        bootstrap.append(resamples[:,0]/np.maximum(resamples[:,1],1e-8))
    improvement=1-np.mean(bootstrap,axis=0)
    ci=np.quantile(improvement,[.025,.975]).tolist()
    enough=sum(v["mae"]<v["train_median_mae"] and v["group_mae"]<v["train_median_group_mae"] for v in represented)>=2
    good=bool(mean(ratios)<=.9 and enough and all(r<=1.1 for r in ratios) and ci[0]>0
              and all(v["coverage_given_reference"]>=.7 for v in represented))
    return {"pass":good,"mean_ratio":mean(ratios),"relative_improvement_group_bootstrap95":ci}


def evaluate(role):
    rows,mass,emb=units()
    amap=anchors(rows)
    weights=read(OUT/"fit.json")
    if sha(OUT/"features.npz")!=weights["features_sha256"]: raise ValueError("Fixed features changed")
    names=list(ARMS)
    if role=="held_out":
        choice=read(OUT/"selection.json")
        if sha(OUT/"fit.json")!=choice["fit_sha256"]: raise ValueError("Fitted parameters changed")
        names=[choice["candidate"]]
    outputs={a:[] for a in names}
    for index,r in enumerate(rows):
        if r["role"]!=role: continue
        data,has_ref=inputs(rows,mass,emb,index,False,amap)
        row={"key":r["key"],"source":r["domain"],"group":r["group"],"food":r["food"],
             "actual":r["grams"],"has_reference":has_ref}
        preds={}
        if data:
            base,scale,x,neighbor=data
            residual=base*math.exp(scale*float(x@weights["coefficients"][r["domain"]]))
            preds={"residual":residual,"neighbors":neighbor,"combined":math.sqrt(residual*neighbor)}
            row["median"]=base
        for name in names: outputs[name].append({**row,"estimate":preds.get(name)})
    scores={arm:metrics(result) for arm,result in outputs.items()}
    d={arm:decision(score) for arm,score in scores.items()}
    save(OUT/(role+"_predictions.json"),outputs)
    save(OUT/(role+".json"),{"scores":scores,"decisions":d})
    if role=="development":
        chosen=min(names,key=lambda a:d[a]["mean_ratio"] if d[a]["mean_ratio"] is not None else float("inf"))
        save(OUT/"selection.json",{"fit_sha256":sha(OUT/"fit.json"),"development_sha256":sha(OUT/(role+".json")),
                                   "candidate":chosen,**d[chosen]})
    print(role,d,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","features","fit","development","held_out"))
    args=parser.parse_args()
    if args.stage=="freeze":
        protocol()
    else:
        lock=read(OUT/"protocol.json")
        if lock["cohort"]!=sha(DIRECT/"cohort.json") or lock["source_protocol"]!=sha(DIRECT/"protocol.json"):
            raise ValueError("Parent single-food cohort changed")
        if args.stage=="features":
            metadata()
        elif args.stage=="fit":
            fit()
        else:
            evaluate(args.stage)
