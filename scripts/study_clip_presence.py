"""Fit fixed CPU presence screens and lock scores for every candidate name before evaluating held labels."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.clip_named_mass import design, fit_pca, reduce, scene_signature
from prepare_clip_named_portions import OUT as MASS, RGB, TRAIN, digest, read, write
from prepare_clip_presence import METHODS, OUT, RETENTIONS


def make_examples(rows,indices,names,emb):
    """Return test/operator query populations without looking at grams."""
    name_index={name:i for i,name in enumerate(names)}
    sims=emb@emb.T
    positives=[]; hard=[]; random=[]
    for j,ix in enumerate(indices):
        r=rows[ix]
        present=sorted(name_index[n] for n in r["grams"] if n in name_index)
        if not present:
            continue
        absent=[i for i in range(len(names)) if i not in present]
        positives.extend((j,i,i) for i in present)
        if not absent:
            continue
        matrix=sims[np.ix_(present,absent)]
        a,b=linear_sum_assignment(matrix,maximize=True)
        hard.extend((j,absent[v],present[u]) for u,v in zip(a,b,strict=True))
        order=sorted(absent,key=lambda i:sha256((r["photo"]+"|"+names[i]).encode()).digest())
        random.extend((j,neg,pos) for pos,neg in zip(present,order))
    return positives,hard,random


def train_head(scenes,sessions,names,emb,rows,indices):
    positive,hard,random=make_examples(rows,indices,names,emb)
    pos={(j,i) for j,i,_ in positive}; neg={(j,i) for j,i,_ in hard+random}
    jobs=sorted(pos)+sorted(neg)
    target=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    scene_ids,ids=np.array(jobs).T
    counts=Counter((sessions[i],name,flag) for (i,name),flag in zip(jobs,target,strict=True))
    weight=np.array([1./counts[(sessions[i],n,flag)] for (i,n),flag in zip(jobs,target,strict=True)])
    for flag in (0,1):
        mask=target==flag
        weight[mask]*=.5/weight[mask].sum()
    info={}
    for key,data in (("text",emb),("scene",scenes)):
        info[key+"_center"],info[key+"_basis"],info[key+"_scale"]=fit_pca(data)
    x=design(reduce(emb,info,"text")[ids],reduce(scenes,info,"scene")[scene_ids]).astype(np.float64)
    center=np.average(x,axis=0,weights=weight)
    scale=np.sqrt(np.maximum(np.average((x-center)**2,axis=0,weights=weight),1e-7))
    x=np.clip((x-center)/scale,-5.,5.)
    x=np.column_stack([np.ones(len(x)),x])
    def loss(beta):
        z=x@beta
        value=np.sum(weight*(np.logaddexp(0.,z)-target*z))+.01*np.dot(beta[1:],beta[1:])
        grad=x.T@(weight*(expit(z)-target))
        grad[1:]+=.02*beta[1:]
        return value,grad
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-10})
    if not result.success:
        raise ValueError("Shared logistic fit failed: "+result.message)
    labels=np.zeros((len(scenes),len(names)),dtype=np.float32)
    labels[tuple(np.array(sorted(pos)).T)]=1
    return info|{"beta":result.x,"x_center":center,"x_scale":scale,"labels":labels,"scenes":scenes,"sessions":sessions,
                 "source_vocabulary":names,"text":emb,"train_observations":[len(pos),len(neg)]}


def score_grid(model,query_scenes,names,emb):
    ix={n:i for i,n in enumerate(model["source_vocabulary"])}
    relation=np.zeros((len(names),len(ix)),dtype=np.float32)
    similarity=emb@model["text"].T
    for i,n in enumerate(names):
        if n in ix:
            relation[i,ix[n]]=1.
        else:
            best=np.argsort(-similarity[i],kind="stable")[:4]
            w=np.exp((similarity[i,best]-similarity[i,best[0]])/.07)
            relation[i,best]=w/w.sum()
    scenes_by={}
    for i,g in enumerate(model["sessions"]):
        scenes_by.setdefault(g,[]).append(i)
    typical=np.stack([model["labels"][indices].mean(axis=0) for indices in scenes_by.values()]).mean(axis=0)
    prior=np.broadcast_to(typical@relation.T,(len(query_scenes),len(names))).copy()
    scene_sim=query_scenes@model["scenes"].T
    nearest=[]
    for indices in scenes_by.values():
        indices=np.asarray(indices)
        nearest.append(indices[np.argmax(scene_sim[:,indices],axis=1)])
    nearest=np.stack(nearest,axis=1)
    nearest_similarity=np.take_along_axis(scene_sim,nearest,axis=1)
    order=np.argsort(-nearest_similarity,axis=1,kind="stable")[:,:8]
    choice=np.take_along_axis(nearest,order,axis=1)
    top=np.take_along_axis(nearest_similarity,order,axis=1)
    scale=np.exp((top-top[:,:1])/.06); scale/=scale.sum(axis=1,keepdims=True)
    visual=((model["labels"][choice]*scale[:,:,None]).sum(axis=1))@relation.T
    qtext=reduce(emb,model,"text")
    qscene=reduce(query_scenes,model,"scene")
    logits=[]
    for i in range(0,len(qscene),24):
        block=qscene[i:i+24]
        raw=design(np.tile(qtext,(len(block),1)),np.repeat(block,len(names),axis=0))
        features=np.clip((raw-model["x_center"])/model["x_scale"],-5.,5.)
        logits.append(expit(model["beta"][0]+features@model["beta"][1:]).reshape(len(block),len(names)))
    return {"name_frequency":prior.astype(np.float32),"visual_neighbors":visual.astype(np.float32),
            "shared_logistic":np.concatenate(logits).astype(np.float32)}


def thresholds(grid,rows,ix,names):
    mask=np.array([[n in rows[i]["grams"] for n in names] for i in ix])
    assert mask.any()
    return {str(r):{m:float(np.quantile(grid[m][mask],1-r,method="lower")) for m in METHODS} for r in RETENTIONS}


def study():
    spec=read(OUT/"protocol.json")
    assert all(digest(ROOT/f)==v for f,v in spec["files_sha256"].items())
    blind=OUT/"blind_review"/"observations.json"
    write(OUT/"fit_lock.json",{"protocol":digest(OUT/"protocol.json"),"algorithm":digest(Path(__file__)),
        "additions":digest(OUT/"addition_pairs.json"),"blind_review_prior_to_scoring":digest(blind)})
    rows=read(TRAIN/"train.json"); all_names=spec["names"]
    emb=np.load(MASS/"clip_text.npy",allow_pickle=False)
    scenes=scene_signature(np.load(RGB/"train_tokens.npy",mmap_mode="r"))
    locks={}
    for k,outer in enumerate(spec["photo_folds"]):
        reserve=spec["photo_folds"][(k+1)%4]
        fit=np.array([i for i,r in enumerate(rows) if r["validation_group"] not in outer+reserve])
        cal=np.array([i for i,r in enumerate(rows) if r["validation_group"] in reserve])
        test=np.array([i for i,r in enumerate(rows) if r["validation_group"] in outer])
        assert len(set(fit)|set(test)|set(cal))==len(rows) and len(fit)+len(test)+len(cal)==len(rows)
        for j in [-1,0,1,2,3]:
            tag=f"scene{k}_"+("ordinary" if j<0 else f"unseen{j}")
            path=OUT/(tag+".npz"); notes=OUT/(tag+".json")
            if not notes.exists():
                test_names=all_names if j<0 else spec["name_folds"][j]
                cal_names=all_names if j<0 else spec["name_folds"][(j+1)%4]
                excluded=set() if j<0 else set(test_names+cal_names)
                seen_fit=set(n for i in fit for n in rows[i]["grams"] if n in all_names)
                allowed=[n for n in all_names if n not in excluded and n in seen_fit]
                ids=lambda ns:[all_names.index(n) for n in ns]
                model=train_head(scenes[fit],[rows[i]["group"] for i in fit],allowed,emb[ids(allowed)],rows,fit)
                calibration=score_grid(model,scenes[cal],cal_names,emb[ids(cal_names)])
                threshold=thresholds(calibration,rows,cal,cal_names)
                output=score_grid(model,scenes[test],test_names,emb[ids(test_names)])
                temp=path.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream,**output,**{"cal_"+m:v for m,v in calibration.items()},
                                        test=test,cal=cal,test_names=ids(test_names),cal_names=ids(cal_names))
                temp.replace(path)
                write(notes,{"folds":[k,j],"fit_photos":fit.tolist(),"fit_names":allowed,"n_positive_negative":model["train_observations"],
                             "thresholds":threshold,"matrix_sha256":digest(path),"fit_lock":digest(OUT/"fit_lock.json")})
            assert read(notes)["matrix_sha256"]==digest(path)
            locks[tag]=digest(notes)
            print("Locked",tag,flush=True)
    write(OUT/"predictions_lock.json",{"fold_hashes":locks,"fit_lock":digest(OUT/"fit_lock.json")})


if __name__=="__main__":
    study()
