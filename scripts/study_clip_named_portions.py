"""Train and freeze CPU estimates separately from scoring on each held scene and ingredient family."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.clip_named_mass import build_model, encode_names, neighbors_for, predict_batch, scene_signature
from prepare_clip_named_portions import INVALID_NAMES, OUT, RGB, TRAIN, digest, read, write

CURRENT=Path(__file__).resolve()


def checked_plan():
    plan=read(OUT/"protocol.json")
    for k,v in plan["input_hashes"].items():
        if digest(ROOT/k)!=v:
            raise ValueError("Frozen input changed: "+k)
    return plan


def checked_embeddings(names):
    path=OUT/"clip_text.npy"
    if not path.exists():
        content=encode_names(names)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.save(stream,content,allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
    receipt=OUT/"text.json"
    value={"names":names,"encoder_sha256":digest(ROOT/"foodcal/clip_named_mass.py"),
           "protocol_sha256":digest(OUT/"protocol.json"),"features_sha256":digest(path)}
    write(receipt,value)
    em=np.load(path,allow_pickle=False)
    if em.shape!=(len(names),768) or not np.allclose(np.linalg.norm(em,axis=1),1.,atol=1e-5):
        raise ValueError("Unexpected CLIP feature layout")
    return em


def fit(train,scenes,index,names,emb,allowed):
    observations=[(j,name,grams) for j,i in enumerate(index) for name,grams in train[i]["grams"].items() if name in allowed]
    seen={n for _,n,_ in observations}
    if not seen<=allowed or not observations:
        raise ValueError("Invalid fit inventory")
    return build_model(scenes[index],names,emb,observations,[train[i]["group"] for i in index],
                       [train[i]["photo"] for i in index]),len(observations)


def submit(model,scenes,names,emb,queries):
    refs={n:i for i,n in enumerate(names)}
    if not queries:
        return []
    args=[(r["scene_id"],refs[r["name"]]) for r in queries]
    values=predict_batch(model,scenes,names,emb,args)
    nearest={}
    for name in {q["name"] for q in queries}:
        ids,weights,similarities=neighbors_for(name,emb[refs[name]],model)
        nearest[name]=[{"name":str(model["names"][k]),"cosine":round(float(sim),6),"weight":round(float(w),6)}
                       for k,sim,w in zip(ids,similarities,weights,strict=True)]
    return [{**{k:v for k,v in q.items() if k!="scene_id"},"nearest":nearest[q["name"]],
             "predictions":{m:float(pred[j]) if np.isfinite(pred[j]) else None for m,pred in values.items()}}
            for j,q in enumerate(queries)]


def absent_name(photo,eligible,existing):
    candidates=sorted(set(eligible)-set(existing))
    return min(candidates,key=lambda n:sha256((photo+"|"+n).encode()).digest()) if candidates else None


def train_oof():
    spec=checked_plan()
    names=spec["vocabulary"]
    emb=checked_embeddings(names)
    train=read(TRAIN/"train.json")
    scenes=scene_signature(np.load(RGB/"train_tokens.npy",mmap_mode="r"))
    freeze={"protocol_sha256":digest(OUT/"protocol.json"),"text_sha256":digest(OUT/"clip_text.npy"),
            "algorithm_sha256":digest(ROOT/"foodcal/clip_named_mass.py"),"study_sha256":digest(CURRENT),
            "device":"cpu","selection":"Predesignated fixed blend; publish every arm even if worse."}
    write(OUT/"fit_lock.json",freeze)
    records={}
    for k,held_groups in enumerate(spec["photo_folds"]):
        training=np.array([i for i,r in enumerate(train) if r["validation_group"] not in held_groups])
        testing=np.array([i for i,r in enumerate(train) if r["validation_group"] in held_groups])
        for key in ("validation_group","group","image_sha256","photo"):
            assert {train[i][key] for i in training}.isdisjoint(train[i][key] for i in testing)
        for split in [-1,0,1,2,3]:
            tag=f"scene{k}_"+("ordinary" if split<0 else f"unseen{split}")
            path=OUT/(tag+".json")
            if not path.exists():
                target=set(names if split<0 else spec["name_folds"][split])
                allowed=set(names) if split<0 else set(names)-target
                model,n_fit=fit(train,scenes,training,names,emb,allowed)
                assert split<0 or set(model["names"]).isdisjoint(target)
                queries=[]
                for j,i in enumerate(testing):
                    row=train[i]
                    queries.extend({"photo":row["photo"],"scene_id":j,"name":name,"presence":"recorded"}
                                   for name in sorted(target.intersection(row["grams"])))
                    if split<0:
                        absent=absent_name(row["photo"],names,row["grams"])
                        if absent:
                            queries.append({"photo":row["photo"],"scene_id":j,"name":absent,"presence":"known_absent"})
                predicted=submit(model,scenes[testing],names,emb,queries)
                write(path,{"scene_fold":k,"name_fold":split,"n_fit_observations":n_fit,
                            "fitted_names":model["names"].tolist(),"n_fit_photos":len(training),
                            "n_held_photos":len(testing),"fit_lock":digest(OUT/"fit_lock.json"),"queries":predicted})
            records[tag]=digest(path)
            print("Finished",tag,flush=True)
    write(OUT/"oof_lock.json",{"folds_sha256":records,"fit_lock":digest(OUT/"fit_lock.json")})


def train_final():
    spec=checked_plan(); names=spec["vocabulary"]
    em=checked_embeddings(names)
    assert read(OUT/"oof_lock.json")["fit_lock"]==digest(OUT/"fit_lock.json")
    train=read(TRAIN/"train.json")
    scenes=scene_signature(np.load(RGB/"train_tokens.npy",mmap_mode="r"))
    model,n=fit(train,scenes,np.arange(len(train)),names,em,set(names))
    path=OUT/"model.npz"
    if not path.exists():
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream,**model)
        path.with_suffix(".tmp").replace(path)
    saved=dict(np.load(path,allow_pickle=False))
    for key in model:
        np.testing.assert_array_equal(saved[key],model[key])
    write(OUT/"model.json",{"model_sha256":digest(path),"protocol_sha256":digest(OUT/"protocol.json"),
                            "algorithm_sha256":digest(ROOT/"foodcal/clip_named_mass.py"),"observations":n,
                            "ingredient_names":len(names),"training_photos":len(train),
                            "method":"fixed_blend","oof_sha256":digest(OUT/"oof_lock.json")})
    query=read(TRAIN/"query.json")
    test=scene_signature(np.load(RGB/"query_tokens.npy",mmap_mode="r"))
    by_photo={r["photo"]:i for i,r in enumerate(query["photos"])}
    jobs=[{"query_id":r["query_id"],"photo":r["photo"],"scene_id":by_photo[r["photo"]],
           "name":r["target_name"].casefold()} for r in query["queries"]]
    responses=submit(saved,test,names,em,jobs)
    write(OUT/"historical_predictions.json",responses)
    write(OUT/"prediction_lock.json",{"model_sha256":digest(path),"oof_sha256":digest(OUT/"oof_lock.json"),
                                      "predictions_sha256":digest(OUT/"historical_predictions.json")})
    print("Locked historical estimates",len(jobs),"and full model",n,"training items",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("oof","final"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    (train_oof if args.phase=="oof" else train_final)()
