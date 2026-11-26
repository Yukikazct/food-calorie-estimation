"""Transfer single-dish training photographs to mixed-meal name and gram predictions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import save_file
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_dfood_single_dish_views import OUT as SINGLE, digest, read, write_new
from prepare_named_rgb_mass import MENU
from study_dfood_region_bags import OUT as BASE, RegionBags, SEED, data
from study_named_rgb_mass import priors, retrieval

OUT = ROOT/"runs/dfood_singleton_supervision_v1"
ARMS = ("native", "single", "paired", "mosaic", "paired_mosaic")
EPOCHS = (24,36,60)
THRESHOLDS = (.25,.35,.45,.55,.65)


def freeze():
    deps=(Path(__file__),Path(__file__).with_name("score_dfood_photo_menus.py"),SINGLE/"protocol.json",SINGLE/"crop_receipt.json",
          SINGLE/"mosaic_receipt.json",BASE/"selection.json",BASE/"prediction_receipt.json",MENU)
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json", {"source":"https://github.com/czhang0528/MosaicOS",
        "question":"Can independent single-food views identify the same foods on mixed plates and reduce food-by-food weight error?",
        "method":"Use the established 418 mixed training meals, 490 native labeled region vectors and fixed class-free candidates. "
        "All training settings, classes and nine-person weight retrieval remain the same in the incumbent. For extra-supervision arms, "
        "half the regional cross-entropy examples are drawn from single-food crops. For paired supervision, find mixed and single "
        "views with identical training participant, physical meal, recipe ID, and measured grams. Assign eligible single-food cues "
        "to automatic mixed regions one-to-one by cosine, accept only each other's best unique match with cosine >=.45, and at least .04 "
        "advantage over the second-best region and (if present) second paired dish. Supplement single-view crops with the corresponding "
        "automatic regional features. For mosaic training add .35 times binary dish cross-entropy on a 2x2 tiled RGB image using its "
        "four known regions. The four donors come from different fitting people. Mosaics supply presence labels only; no synthetic weight "
        "forms a target. Pre-registered epochs and decision thresholds chosen on the four original fitting folds using inclusive absolute "
        "dish weight error per actual weighed portion then F1. Freeze the best augmented model, also show each ablation's train-selected "
        "setting, before opening reused development labels. Keep incumbent 36 epochs .55 as control. Compare on 89 historical development "
        "meals, and separately reproduce the fixed candidate on the previously used 69 calibration meals. Never choose from calibration or final labels.",
        "arms":ARMS,"epochs":EPOCHS,"thresholds":THRESHOLDS,"seed":SEED,
        "inputs_sha256":{str(p.relative_to(ROOT)):digest(p) for p in deps}})


def single_data(codes):
    manifest=read(SINGLE/"crop_receipt.json")
    if digest(SINGLE/"single_views.json")!=manifest["views_hash"] or digest(SINGLE/"single_vectors.npz")!=manifest["embeddings_sha256"]:
        raise ValueError("Single-dish examples differ from the frozen plan")
    rows=read(SINGLE/"single_views.json")
    with np.load(SINGLE/"single_vectors.npz",allow_pickle=False) as d:
        if list(d["photos"]) != [r["photo"] for r in rows]:
            raise ValueError("Crop ordering changed")
        vectors=torch.tensor(d["vectors"],dtype=torch.float32)
    idx={code:j for j,code in enumerate(codes)}
    labels=torch.tensor([idx.get(r["food_id"],-1) for r in rows])
    return rows,vectors,labels


def make_pairs(train, grams, regions, mask, single):
    rows, vectors, labels = single
    keyed=defaultdict(list)
    for i, r in enumerate(rows):
        keyed[(r["group"],r["meal"])].append(i)
    pairs=[]
    for i,r in enumerate(train):
        donor=[j for j in keyed[(r["group"],r["meal"])] if labels[j]>=0 and grams[i,labels[j]]==rows[j]["grams"]]
        visible=regions[i,mask[i]]
        if not donor or not len(visible):
            continue
        sim=(vectors[donor]@visible.T).numpy()
        a,b=linear_sum_assignment(sim,maximize=True)
        for si,ri in zip(a,b,strict=True):
            score=sim[si,ri]
            alternatives=np.r_[np.delete(sim[si],ri),np.delete(sim[:,ri],si)]
            if score>=.45 and (not len(alternatives) or score>=alternatives.max()+.04):
                j=donor[si]
                pairs.append({"train_idx":i,"single_idx":j,"region_pos":int(ri),"food_id":rows[j]["food_id"],
                    "photo":r["photo"],"from_single":rows[j]["photo"],"group":r["group"],"cosine":float(score)})
    return pairs


def mosaic_data(fold, fit_people, single):
    views,vectors,labels=single
    fp=SINGLE/f"mosaic_{fold}.npz"
    if digest(fp) != read(SINGLE/"mosaic_receipt.json")["fold_sha256"][fold]:
        raise ValueError("Auxiliary training mosaics changed")
    with np.load(fp,allow_pickle=False) as z:
        idx=z["indices"]
        if any(views[j]["group"] not in fit_people for j in idx.ravel()):
            raise ValueError("A held-out person was used in a training mosaic")
        valid=(labels[idx]>=0).all(1)
        chosen=idx[valid]
        return vectors[chosen],torch.tensor(z["vectors"][valid],dtype=torch.float32),labels[chosen]


def train_arm(arm, fit, check, train, tensors, native, single, pairs, mosaic, epochs):
    regions,mask,whole,truth=tensors
    fit_people={train[i]["group"] for i in fit}
    native_vec,native_people,native_class=native
    valid=np.isin(native_people,list(fit_people))
    x0,y0=native_vec[valid],native_class[valid]
    rows,vec,classes=single
    single_idx=[i for i,r in enumerate(rows) if r["group"] in fit_people and classes[i]>=0]
    x1,y1=vec[single_idx],classes[single_idx]
    if arm in ("paired","paired_mosaic"):
        same=[p for p in pairs if p["train_idx"] in set(fit.tolist())]
        if same:
            rr=torch.stack([regions[p["train_idx"],p["region_pos"]] for p in same])
            cc=classes[[p["single_idx"] for p in same]]
            x1,y1=torch.cat((x1,rr)),torch.cat((y1,cc))
    xr,xw,xc=mosaic
    mosaic_labels=torch.zeros(len(xr),truth.shape[1]).scatter_(1,xc,1.)
    mosaic_mask=torch.ones((len(xr),4),dtype=torch.bool)
    torch.manual_seed(SEED)
    model=RegionBags(truth.shape[1])
    with torch.no_grad():
        model.whole.bias.copy_(torch.logit((truth[fit].sum(0)+.5)/(len(fit)+1)))
    optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    persons=Counter(train[i]["group"] for i in fit)
    weights=np.array([1/persons[train[i]["group"]] for i in fit]); weights/=weights.sum()
    rng=np.random.default_rng(SEED)
    aux_rng=np.random.default_rng(SEED+1)
    scores={}
    for epoch in range(1,max(epochs)+1):
        for pos in range(0,len(fit),48):
            batch=rng.choice(fit,size=min(48,len(fit)-pos),replace=True,p=weights)
            loss=F.binary_cross_entropy_with_logits(model(regions[batch],mask[batch],whole[batch]),truth[batch])
            j=rng.choice(len(x0),size=48)
            xv,yv=x0[j],y0[j]
            if arm!="native":
                k=aux_rng.choice(len(x1),size=24)
                xv,yv=torch.cat((xv[:24],x1[k])),torch.cat((yv[:24],y1[k]))
            loss=loss+.12*F.cross_entropy(model.category(xv*15),yv)
            if arm in ("mosaic","paired_mosaic"):
                k=aux_rng.choice(len(xr),size=24)
                loss=loss+.35*F.binary_cross_entropy_with_logits(model(xr[k],mosaic_mask[k],xw[k]),mosaic_labels[k])
            optim.zero_grad(set_to_none=True)
            loss.backward();optim.step()
        if epoch in epochs:
            with torch.inference_mode():
                scores[epoch]=model(regions[check],mask[check],whole[check]).sigmoid().numpy()
    return scores,model.eval()


def train_select_predict():
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["inputs_sha256"].items()):
        raise ValueError("Supervision protocol changed")
    torch.set_num_threads(2)
    train,dev,codes,grams,whole,folds,tensors,native=data()
    photo=train+dev
    single=single_data(codes)
    pairs=make_pairs(train,grams,tensors[0],tensors[1],single)
    write_new(OUT/"train_pairs.json",pairs)
    cv=defaultdict(lambda:np.zeros(4))
    for fold,held in enumerate(folds):
        fit=np.asarray([i for i,r in enumerate(train) if r["validation_group"] not in held])
        check=np.asarray([i for i,r in enumerate(train) if r["validation_group"] in held])
        fit_people={train[i]["group"] for i in fit}
        mosaic=mosaic_data(fold,fit_people,single)
        masses=retrieval(whole[:,None,:],grams,photo,fit,check,priors(grams,fit))["nearest_9"]
        actual=grams[check]
        for arm in ARMS:
            scores,_=train_arm(arm,fit,check,train,tensors,native,single,pairs,mosaic,EPOCHS)
            for epoch,estimate in scores.items():
                for threshold in THRESHOLDS:
                    present=estimate>=threshold
                    cv[(arm,epoch,threshold)] += [np.abs(masses*present-actual).sum(), (actual>0).sum(),
                                                   np.count_nonzero((actual>0)&present), present.sum()]
        print("completed training fold",fold,flush=True)
    def quality(key):
        err,n,hit,found=cv[key]
        return err/n,-2*hit/(n+found),key
    selected={a:min((k for k in cv if k[0]==a),key=quality) for a in ARMS}
    champion=min((k for a,k in selected.items() if a!="native"),key=quality)
    initial=("native",36,.55)
    frozen_mae=read(BASE/"selection.json")["train_fold_error_g_per_true_portion"]
    if abs(quality(initial)[0]-frozen_mae)>1e-5:
        raise ValueError("Original four-fold training result did not reproduce")
    spec_out={"selected":list(champion),"per_arm":selected,"paired_supervision":len(pairs),
        "paired_meals":len({p["photo"] for p in pairs}),"paired_people":len({p["group"] for p in pairs}),
        "known_single_crops":int(torch.sum(single[2]>=0)),"train_error_and_f1":{
            f"{a}/{e}/{t}":[float(quality((a,e,t))[0]),-float(quality((a,e,t))[1])] for a,e,t in cv}}
    write_new(OUT/"selection.json",spec_out)
    fit=np.arange(len(train));check=np.arange(len(train),len(photo))
    mosaic=mosaic_data(len(folds),{r["group"] for r in train},single)
    masses=retrieval(whole[:,None,:],grams,photo,fit,check,priors(grams,fit))["nearest_9"]
    original={r["photo"]:r["suggestions"]["region_bags"] for r in read(BASE/"predictions.json")}
    rows=[{"photo":r["photo"],"person":r["group"],"meal":r["meal"],"suggestions":{"incumbent":original[r["photo"]]}} for r in dev]
    selected["native"]=initial
    for arm,(_,epoch,t) in selected.items():
        scores,model=train_arm(arm,fit,check,train,tensors,native,single,pairs,mosaic,[epoch])
        if arm==champion[0]:
            save_file(model.state_dict(),str(OUT/"selected.safetensors"))
        for i,row in enumerate(rows):
            score=scores[epoch][i]
            preds=[{"food_id":codes[j],"estimated_g":float(masses[i,j]),"score":float(score[j])}
                   for j in np.argsort(-score,kind="stable") if score[j]>=t]
            if arm=="native":
                if [x["food_id"] for x in preds]!=[x["food_id"] for x in row["suggestions"]["incumbent"]]:
                    raise ValueError("Shipped incumbent name list differs")
            else:
                row["suggestions"][arm]=preds
    write_new(OUT/"predictions.json",rows)
    write_new(OUT/"prediction_receipt.json",{"sha256":digest(OUT/"predictions.json"),"selection":digest(OUT/"selection.json"),
        "model_sha256":digest(OUT/"selected.safetensors"),"training_augmentations":digest(OUT/"train_pairs.json")})
    print("challenger",champion,"training",quality(champion)[:2],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train"))
    (freeze if parser.parse_args().phase=="freeze" else train_select_predict)()
