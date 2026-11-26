"""Fit reference-portion and visual regression alternatives solely on supported Cafe1 ingredients."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.ingredient_photo_portion import TARGETS
from prepare_named_rgb_mass import DINO, digest, read, write_new

RUNS = ROOT/"runs"
OUT = RUNS/"confirmed_ingredient_retrieval_v1"
TRAIN = RUNS/"named_rgb_grams_v1/nutrition5k"
TOKENS = RUNS/"nutrition5k_named_mass_single_rgb_v2"
WEB = RUNS/"ingredient_photo_portion_v1/external"
METHODS = ("median","near5","near9","log_ridge","ridge_and_neighbors")
NAMES = sorted(TARGETS.values())


def freeze():
    OUT.mkdir(exist_ok=False)
    paths = (Path(__file__), TRAIN/"train.json", TRAIN/"protocol.json", TOKENS/"features.json", TOKENS/"train_tokens.npy",
             ROOT/"foodcal/ingredient_photo_portion.py", ROOT/"foodcal/dino_patch_features.py", WEB/"queries.json")
    write_new(OUT/"protocol.json", {"scope":"Estimate a single explicitly identified ingredient in the 16 currently supported USDA forms from one ordinary RGB plate photo. The previous external Cafe2 web/model results and the individual FPB rice demonstration are already known; do not treat repeats as a new test. Exclude all non-Cafe1 data, public model outputs and prior model external errors from fitting and choosing. No changes to the product or selection because of these results.",
        "fit":"Use the same 1873 Cafe1 training photos and original four connected capture/near-duplicate folds. All eligible positive occurrences regardless of weight/rank. Fit a distinct method for each food using only fold-training photographs, with global training positive median as fallback for a wholly unseen name. Select one shared method by average of micro MAE and capture-session-equal MAE (arithmetic), then name-equal MAE, then lexical name. Predeclared variants: raw same-name mass median, median of nearest 5 and 9 different capture sessions, per-name regression in log(1+grams), arithmetic average of that regression and nearest-nine-session median. No constraint from true meal mass or co-ingredients. Frozen DINO, deterministic random projection and train-derived patch prototype only. Per-name log regression uses a fixed ridge penalty and downweights frequently sampled sessions.",
        "readout":"Report every training group-fold method and choice before external predictions. Compare the single training-selected method with the deployed model, Food-R1 and same-food median on the 49 overhead and 40 repeated-angle eligible historical queries. Report grams, same-source gram-induced kcal, and paired photo-block uncertainty. If a new disjoint eligible Cafe2 capture group can be found, predict it without viewing any gram/energy values, then report separately. No recommendation to replace the default from retrospective evaluation.",
        "methods":METHODS, "foods":NAMES, "hashes":{str(p.relative_to(ROOT)):digest(p) for p in paths}})


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def features(tokens):
    cls = unit(tokens[:,0].astype(np.float32))
    patches = tokens[:,1:].astype(np.float32).reshape(-1,8,8,384)
    quadrants = patches.reshape(-1,2,4,2,4,384).mean((2,4)).reshape(-1,4,384)
    signature = unit(np.concatenate((cls*2,unit(quadrants).reshape(len(cls),-1)),axis=1))
    projection = np.random.default_rng(20261126).normal(0,1,(384,32)).astype(np.float32)
    return signature, cls@projection, patches.reshape(-1,64,384)


def appearance(global_features, patches, direction):
    evidence = patches@direction
    q = np.quantile(evidence,[.1,.5,.9],axis=1).T
    return np.column_stack((global_features,q,evidence.max(1),evidence.mean(1),evidence.std(1)))


def estimate(train_arrays, y, groups, fit, test_arrays, requested):
    signatures, projected, patches = train_arrays
    external, external_projected, external_patches = test_arrays
    gram_values = np.where(y[fit]>0, y[fit], np.nan)
    typical = float(np.nanmedian(gram_values))
    outputs = {}
    for k,name in enumerate(NAMES):
        use = np.flatnonzero(requested[:,k])
        if not len(use):
            continue
        positive = fit[y[fit,k]>0]
        base = float(np.median(y[positive,k])) if len(positive) else typical
        candidates = {method:np.full(len(use),base) for method in METHODS}
        if len(positive) >= 2:
            actual = y[positive,k]
            ids,inv,counts = np.unique(groups[positive],return_inverse=True,return_counts=True)
            sim = external[use]@signatures[positive].T
            # Each capture session gets one reference mass even if photographed repeatedly.
            best_scores, best_grams = [], []
            for gi in range(len(ids)):
                block = np.flatnonzero(inv==gi)
                nearest = block[sim[:,block].argmax(1)]
                best_scores.append(sim[np.arange(len(use)),nearest])
                best_grams.append(actual[nearest])
            order = np.argsort(-np.array(best_scores).T,axis=1,kind="stable")
            nearest_grams = np.take_along_axis(np.array(best_grams).T,order,axis=1)
            for n in (5,9):
                candidates[f"near{n}"] = np.median(nearest_grams[:,:n],axis=1)
            other = fit[y[fit,k]==0]
            positive_mean = patches[positive].mean((0,1))
            background = patches[other[::max(1,len(other)//256)]].mean((0,1)) if len(other) else 0.
            direction = unit(positive_mean-background)
            a = appearance(projected[positive],patches[positive],direction)
            b = appearance(external_projected[use],external_patches[use],direction)
            weights = 1/np.sqrt(counts[inv])
            weights /= weights.sum()
            center = np.average(a,axis=0,weights=weights)
            scale = np.maximum(np.sqrt(np.average((a-center)**2,axis=0,weights=weights)),.001)
            a = np.clip((a-center)/scale,-5,5)
            b = np.clip((b-center)/scale,-5,5)
            z = np.log1p(actual)
            offset = np.average(z,weights=weights)
            cross = a.T*weights
            coefs = np.linalg.solve(cross@a+.25*np.eye(a.shape[1]),cross@(z-offset))
            candidates["log_ridge"] = np.expm1(np.clip(offset+b@coefs,np.log1p(.01),np.log1p(5000)))
            candidates["ridge_and_neighbors"] = (candidates["log_ridge"]+candidates["near9"])/2
        for i,j in enumerate(use):
            outputs[j,name] = {m:float(candidates[m][i]) for m in METHODS}
    return outputs


def setup():
    protocol=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in protocol["hashes"].items()):
        raise ValueError("Registered model, data or procedure changed")
    rows = read(TRAIN/"train.json")
    tokens = np.load(TOKENS/"train_tokens.npy",allow_pickle=False)
    y = np.asarray([[r["grams"].get(n,0.) for n in NAMES] for r in rows])
    return rows,features(tokens),y,np.array([r["group"] for r in rows])


def fit():
    rows,arrays,y,groups = setup()
    records = []
    for f,exclusions in enumerate(read(TRAIN/"protocol.json")["folds"]):
        held = np.array([i for i,r in enumerate(rows) if r["validation_group"] in exclusions])
        rest = np.setdiff1d(np.arange(len(rows)),held)
        if set(groups[held]) & set(groups[rest]):
            raise ValueError("A capture session straddles folds")
        results = estimate(arrays,y,groups,rest,tuple(v[held] for v in arrays),y[held]>0)
        for (j,name),pred in results.items():
            i=held[j]
            records.append({"photo":rows[i]["photo"],"group":rows[i]["group"],"fold":f,"name":name,
                            "grams":y[i,NAMES.index(name)],"predictions":pred})
        print("Fold",f,len(held),"photos",len(results),"portions",flush=True)
    write_new(OUT/"train_oof.json",records)
    scores = {}
    for m in METHODS:
        residual = np.array([abs(r["predictions"][m]-r["grams"]) for r in records])
        mean_by = lambda key: float(np.mean([residual[[r[key]==v for r in records]].mean() for v in sorted({r[key] for r in records})]))
        scores[m] = {"mae_g":float(residual.mean()),"session_mae_g":mean_by("group"),"name_mae_g":mean_by("name")}
        scores[m]["criterion"]=(scores[m]["mae_g"]+scores[m]["session_mae_g"])/2
    best=min(METHODS,key=lambda k:(scores[k]["criterion"],scores[k]["name_mae_g"],k))
    write_new(OUT/"selection.json",{"best":best,"scores":scores,"positive_train_portions":len(records),
              "train_oof_sha256":digest(OUT/"train_oof.json"),"protocol_sha256":digest(OUT/"protocol.json")})
    print("Training selection",best,flush=True)


def predict(manifest, tag):
    import torch
    from transformers import AutoModel
    from foodcal.dino_patch_features import encode_single_rgb_batch

    jobs = read(manifest)
    rows,arrays,y,groups = setup()
    selected=read(OUT/"selection.json")
    if digest(OUT/"train_oof.json")!=selected["train_oof_sha256"]:
        raise ValueError("Training selection changed")
    photos = {}
    for q in jobs:
        photos[q["image_sha256"]]=q["path"]
    torch.set_num_threads(2)
    encoder=AutoModel.from_pretrained(DINO,local_files_only=True).eval()
    tokens=[]
    with torch.inference_mode():
        for code,p in photos.items():
            if digest(ROOT/p)!=code: raise ValueError("Target photo changed")
            with Image.open(ROOT/p) as img:
                tokens.append(encode_single_rgb_batch([ImageOps.exif_transpose(img).convert("RGB")],encoder,"cpu")[0])
    lookup={s:i for i,s in enumerate(photos)}
    mask=np.zeros((len(photos),len(NAMES)),bool)
    for q in jobs:
        mask[lookup[q["image_sha256"]],NAMES.index(q["target_name"])]=True
    result=estimate(arrays,y,groups,np.arange(len(rows)),features(np.array(tokens)),mask) if len(tokens) else {}
    output=[{"query_id":q["query_id"],"sha256":q["image_sha256"],"target_name":q["target_name"],
             "grams":result[lookup[q["image_sha256"]],q["target_name"]][selected["best"]]} for q in jobs]
    path=OUT/(tag+".json")
    write_new(path,output)
    write_new(OUT/(tag+"_lock.json"),{"sha256":digest(path),"queries":digest(manifest),
              "selection":digest(OUT/"selection.json"),"n":len(output)})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","fit","predict"))
    parser.add_argument("--inputs",type=Path,default=WEB/"queries.json")
    parser.add_argument("--tag",choices=("retrospective","new_sessions"),default="retrospective")
    args=parser.parse_args()
    if args.phase=="freeze": freeze()
    elif args.phase=="fit": fit()
    else: predict(args.inputs,args.tag)
