"""Export the preselected sixteen-name Café1 estimator without serving training code or labels."""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from study_confirmed_ingredient_retrieval import NAMES, OUT, ROOT, appearance, digest, read, setup, unit, write_new

TARGET = ROOT / "models/ingredient-retrieval-portion/estimator.npz"
DEPLOY = ROOT / "runs/confirmed_ingredient_retrieval_deploy_v1"


def export(path):
    selection = read(OUT/"selection.json")
    if (selection["best"] != "ridge_and_neighbors" or
            digest(OUT/"protocol.json") != selection["protocol_sha256"] or
            digest(OUT/"train_oof.json") != selection["train_oof_sha256"]):
        raise ValueError("Training selection or its inputs changed")
    rows, (signatures, projected, patches), y, groups = setup()
    features = 38
    direction = np.zeros((len(NAMES),384),np.float32)
    centers = np.empty((len(NAMES),features),np.float64)
    scales = np.ones_like(centers)
    coefs = np.zeros_like(centers)
    offsets = np.zeros(len(NAMES),np.float64)
    typical = np.empty_like(offsets)
    generic = np.median(y[y>0])
    for k in range(len(NAMES)):
        positive = np.flatnonzero(y[:,k]>0)
        actual = y[positive,k]
        typical[k] = np.median(actual) if len(actual) else generic
        centers[k] = 0
        if len(positive) < 2:
            continue
        negative = np.flatnonzero(y[:,k]==0)
        bg = patches[negative[::max(1,len(negative)//256)]].mean((0,1)) if len(negative) else 0.
        direction[k] = unit(patches[positive].mean((0,1)) - bg)
        a = appearance(projected[positive],patches[positive],direction[k])
        _, inv, counts = np.unique(groups[positive],return_inverse=True,return_counts=True)
        w = 1/np.sqrt(counts[inv])
        w /= w.sum()
        centers[k] = np.average(a,axis=0,weights=w)
        scales[k] = np.maximum(np.sqrt(np.average((a-centers[k])**2,axis=0,weights=w)),.001)
        a = np.clip((a-centers[k])/scales[k],-5,5)
        target = np.log1p(actual)
        offsets[k] = np.average(target,weights=w)
        cross = a.T*w
        coefs[k] = np.linalg.solve(cross@a+.25*np.eye(a.shape[1]),cross@(target-offsets[k]))
    projection=np.random.default_rng(20261126).normal(0,1,(384,32)).astype(np.float32)
    present = np.flatnonzero(np.any(y>0,axis=1))
    _, group_codes = np.unique(groups,return_inverse=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as temp:
        temporary=Path(temp.name)
    try:
        np.savez_compressed(temporary,names=np.asarray(NAMES),signature=signatures[present],grams=y[present],
            group=group_codes[present],projection=projection,direction=direction,center=centers,scale=scales,
            offset=offsets,coef=coefs,prior=typical)
        if path.exists():
            if digest(path)!=digest(temporary):
                raise ValueError("Existing model differs; specify a new --output for this rebuild.")
        else:
            os.replace(temporary,path)
            path.chmod(0o644)
    finally:
        temporary.unlink(missing_ok=True)
    receipt={"model_sha256":digest(path),"selection_sha256":digest(OUT/"selection.json"),
             "protocol_sha256":digest(OUT/"protocol.json"),"export_sha256":digest(Path(__file__)),
             "training_photos":len(rows),"gallery_photos":len(present),"gallery_sessions":len(set(groups[present])),
             "positive_reference_rows":int((y>0).sum()),
             "positive_by_name":dict(zip(NAMES,(y>0).sum(0).astype(int).tolist(),strict=True)),
             "sessions_by_name":{n:len(set(groups[y[:,k]>0])) for k,n in enumerate(NAMES)},
             "format":"Explicit float/integer/string numpy arrays; np.load allow_pickle=False."}
    if path.resolve()==TARGET.resolve():
        DEPLOY.mkdir(exist_ok=True)
        lock=DEPLOY/"asset_lock.json"
        if lock.exists():
            if read(lock)!=receipt:
                raise ValueError("Export source or parameters differ from existing deployment receipt.")
        else:
            write_new(lock,receipt)
    print(receipt["model_sha256"],len(present),"gallery photos,",receipt["positive_reference_rows"],"portions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=TARGET)
    export(p.parse_args().output)
