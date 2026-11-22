"""Patient-disjoint Chinese meal and named-portion experiments; lock on development only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from extract_chinese_portion_features import OUTPUT
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import digest_file, write_json
from foodcal.menu_model import MenuModel

STUDY = OUTPUT/"menu"
ROLES = ("train","development","calibration","held_out")
ARMS = [(encoder, spatial) for encoder in ("dino","clip") for spatial in (False,True)]
TASKS = ("total","portion","presence")
EPOCHS = 60


def read(path):
    return json.loads(path.read_text())


def fixed(study):
    return {"version":1, "data_sha256":digest_file(DATASET/"photos.json"),"menu_sha256":digest_file(DATASET/"menu.json"),
            "feature_protocol_sha256":digest_file(OUTPUT/"feature_protocol.json"),
            "head_sha256":digest_file(Path(__file__).resolve().parents[1]/"foodcal/menu_model.py"),
            "partitions":"First 55 anonymous, hash-ordered source participants train, next 14 development, next 10 calibration, remaining 12 final. No model sees patient identifiers.",
            "dedup":"Drop conflicting byte-identical targets. Priority held_out, calibration, development, train; exclude cross-split source SHA or dHash distance <=5. Keep one byte-identical view per split.",
            "population":"Report all input photos, plate localization coverage, and MAE on the same accepted plates across arms. Portion is total measured grams of a human-specified dish on that plate; no true food boxes.",
            "models":ARMS,"epochs":EPOCHS,"seed":42,"width":96,"optimizer":"AdamW lr=.001 decay=.025 batch=48",
            "support":"Named portions require >=10 train photos and >=3 train participants. Restrict a second candidate set to dishes with >=8 development portions from >=2 participants and >=5% MAE gain against training dish median.",
            "selection":"Choose using development MAE (total and named separately), and greatest top-3 plate-name recall. Calibration used only for empirical absolute-error quantiles.",
            "gates":{"total":"At least 5% MAE gain over best of training median, deployed Nutrition5k and public EfficientNet; also better patient-balanced MAE on development and held-out.",
                     "portion":"At least 5% paired MAE gain over measured dish median, also better patient-balanced MAE on development and held-out; evaluate both all supported and development-selected dishes.",
                     "presence":"Top-3 recall gain >=5pp over both training frequency and frozen Chinese-CLIP zero-shot on development and held-out. Suggestions require user selection."}}


def role(subject):
    n=int(subject[1:])
    return "train" if n<55 else "development" if n<69 else "calibration" if n<79 else "held_out"


def require_plan(study):
    plan=read(study/"protocol.json")
    if json.dumps(plan,sort_keys=True)!=json.dumps(fixed(study),sort_keys=True):
        raise ValueError("Study protocol or inputs changed")


def split(study, freeze_available=False):
    require_plan(study)
    rows=read(DATASET/"photos.json")
    if freeze_available:
        from fetch_dfood_portion_images import RAW
        missing = sorted(row["id"] for row in rows if not (RAW/"photos"/(row["id"]+".png")).is_file())
        unavailable = set(missing)
        rows = [row for row in rows if row["id"] not in unavailable]
        if any(not (OUTPUT/"features"/(r["id"]+".npz")).is_file() or
               not (OUTPUT/"depth/features"/(r["id"]+".npy")).is_file() for r in rows):
            raise ValueError("Verified source photos still await RGB or depth extraction")
        write_json(study/"source_availability.json",
                   {"source_sha256":digest_file(DATASET/"photos.json"), "available":len(rows),
                    "unavailable_photo_ids":missing, "role_counts":Counter(role(row["patient_group"]) for row in rows),
                    "reason":"Frozen before fitting. Only absent source files excluded after repeated HTTP failures. Keep the original participant split; no replacement images."})
    seen, conflicting, photos={},set(),{}
    for row in rows:
        path=OUTPUT/"features"/(row["id"]+".npz")
        with np.load(path) as data:
            sha=str(data["source_sha"])
            fingerprint=int(str(data["dhash"]),16)
        label=json.dumps(row["portions"],sort_keys=True)
        if sha in seen and seen[sha]!=label:
            conflicting.add(sha)
        seen[sha]=label
        photos[row["id"]]=(sha,fingerprint)
    splits={key:[] for key in ROLES}
    earlier,used,excluded=[],set(),Counter()
    for key in reversed(ROLES):
        fingerprints=[]
        for row in rows:
            if role(row["patient_group"])!=key:
                continue
            sha,h=photos[row["id"]]
            if sha in conflicting or sha in used or any((h^other).bit_count()<=5 for other in earlier):
                excluded[key]+=1
                continue
            splits[key].append(row["id"])
            used.add(sha)
            fingerprints.append(h)
        earlier.extend(fingerprints)
    write_json(study/"splits.json",splits)
    write_json(study/"split_audit.json",{"excluded":excluded,"photos":{k:len(v) for k,v in splits.items()},
                                         "participants":{k:sorted({r["patient_group"] for r in rows if r["id"] in set(v)}) for k,v in splits.items()}})


def load_split(study,key,encoder):
    menu=read(DATASET/"menu.json")
    codes=[r["id"] for r in menu]
    lookup={r["id"]:r for r in read(DATASET/"photos.json")}
    ids=read(study/"splits.json")[key]
    rows,features,baselines=[],[],[]
    for identifier in ids:
        with np.load(OUTPUT/"features"/(identifier+".npz")) as rec:
            if not rec["plate"].size:
                continue
            features.append(rec[encoder].astype(np.float32))
            baselines.append([float(rec["deployed_total"]),float(rec["public_total"])])
        rows.append(lookup[identifier])
    grams=np.zeros((len(rows),len(codes)),np.float32)
    for i,row in enumerate(rows):
        for item in row["portions"]:
            grams[i,codes.index(item["food_id"])]=item["grams"]
    return {"x":torch.from_numpy(np.stack(features)), "y":torch.from_numpy(grams),
            "total":np.array([r["grams"] for r in rows]),"patient":np.array([r["patient_group"] for r in rows]),
            "baseline":np.array(baselines),"id":[r["id"] for r in rows],"all_photos":len(ids),"codes":codes}


def group_mae(errors,groups):
    return float(np.mean([errors[groups==g].mean() for g in np.unique(groups)]))


def error_stats(actual,pred,groups):
    errors=np.abs(pred-actual)
    if not len(errors):
        return None
    return {"n":len(errors),"patients":len(set(groups)),"mae":float(errors.mean()),"patient_mae":group_mae(errors,groups),
            "median_ae":float(np.median(errors)),"p90_ae":float(np.quantile(errors,.9)),
            "bias":float(np.mean(pred-actual))}


def name_scores(y,scores):
    best=np.argsort(-scores,axis=1,kind="stable")[:,:3]
    hits=np.take_along_axis(y>0,best,axis=1).sum(axis=1)
    return {"hits":int(hits.sum()),"targets":int((y>0).sum()),"recall3":float(hits.sum()/(y>0).sum()),
            "precision3":float(hits.sum()/best.size),"top1_present":float(np.take_along_axis(y>0,best[:,:1],axis=1).mean())}


def summarize(data,out,stats,eligible=None):
    y=data["y"].numpy()
    eligible=np.array(stats["supported"] if eligible is None else eligible,bool)
    i,j=np.where((y>0)&eligible[None,:])
    total,pred,logits=out
    priors=np.array(stats["medians"])
    return {"photos":data["all_photos"],"located":len(y),"measured_portions":int((y>0).sum()),
            "total":error_stats(data["total"],total,data["patient"]),
            "portion":error_stats(y[i,j],pred[i,j],data["patient"][i]),
            "median_portion":error_stats(y[i,j],priors[j],data["patient"][i]),
            "presence":name_scores(y,logits),
            "frequency_presence":name_scores(y,np.broadcast_to(stats["frequency"],y.shape)),
            "total_baselines":{k:error_stats(data["total"],v,data["patient"]) for k,v in
                               (("median",stats["total_median"]),("deployed",data["baseline"][:,0]),("public",data["baseline"][:,1]))}}


def fit_stats(data):
    y=data["y"].numpy()
    med,ok,ref=[],[],[]
    for j in range(y.shape[1]):
        mask=y[:,j]>0
        values=y[mask,j]
        n=int(mask.sum())
        patients=len(set(data["patient"][mask]))
        med.append(float(np.median(values)) if n else float(np.median(y[y>0])))
        ok.append(n>=10 and patients>=3)
        ref.append({"n":n,"patients":patients,"q10_q90":np.quantile(values,[.1,.9]).tolist() if n else None})
    return {"medians":med,"supported":ok,"reference":ref,"codes":data["codes"],
            "frequency":(y>0).mean(axis=0).tolist(),"total_median":float(np.median(data["total"]))}


def model_for(encoder,spatial,stats):
    return MenuModel(384 if encoder=="dino" else 512,stats["medians"],stats["total_median"],spatial=spatial)


def predict(model,data):
    model.eval()
    with torch.inference_mode():
        batches=[model(x) for x in data["x"].split(128)]
    return [torch.cat(vals).numpy() for vals in zip(*batches,strict=True)]


def fit(study):
    require_plan(study)
    best={key:float("inf") for key in TASKS}
    choices={}
    history=[]
    for encoder in ("dino","clip"):
        train=load_split(study,"train",encoder)
        dev=load_split(study,"development",encoder)
        stats=fit_stats(train)
        y=train["y"]
        supported=torch.tensor(stats["supported"])
        imbalance=((len(y)-torch.count_nonzero(y,dim=0))/(torch.count_nonzero(y,dim=0)+1)).sqrt().clamp(1,12)
        for spatial in (False,True):
            torch.manual_seed(42)
            model=model_for(encoder,spatial,stats)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.025)
            for epoch in range(EPOCHS):
                model.train()
                for ids in torch.randperm(len(y)).split(48):
                    target=y[ids]
                    mask=(target>0)&supported
                    total,grams,names=model(train["x"][ids])
                    mass_loss=F.smooth_l1_loss(grams[mask]/50,target[mask]/50,beta=.1) if mask.any() else grams.sum()*0
                    total_loss=F.smooth_l1_loss(total/150,target.sum(dim=1)/150,beta=.1)
                    name_loss=F.binary_cross_entropy_with_logits(names,(target>0).float(),pos_weight=imbalance)
                    loss=mass_loss+total_loss+.4*name_loss
                    optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                    optimizer.step()
                report=summarize(dev,predict(model,dev),stats)
                scores={"total":report["total"]["mae"],"portion":report["portion"]["mae"],"presence":-report["presence"]["recall3"]}
                history.append({"encoder":encoder,"spatial":spatial,"epoch":epoch+1,**scores})
                for key,score in scores.items():
                    if score<best[key]:
                        best[key]=score
                        checkpoint={"state":model.state_dict(),"encoder":encoder,"spatial":spatial,"epoch":epoch+1,
                                    "stats":stats,"task":key,"development":report}
                        torch.save(checkpoint,study/(key+".pt"))
                        choices[key]={"encoder":encoder,"spatial":spatial,"epoch":epoch+1,"score":score}
            print(encoder,spatial,choices,flush=True)
    write_json(study/"fit_history.json",history)
    write_json(study/"selected.json",{k:{**v,"sha256":digest_file(study/(k+".pt"))} for k,v in choices.items()})


def chosen(study,task):
    path=study/(task+".pt")
    if digest_file(path)!=read(study/"selected.json")[task]["sha256"]:
        raise ValueError("Selected checkpoint changed")
    ck=torch.load(path,weights_only=True,map_location="cpu")
    model=model_for(ck["encoder"],ck["spatial"],ck["stats"])
    model.load_state_dict(ck["state"])
    return ck,model.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","split","fit"))
    parser.add_argument("--freeze-available", action="store_true", help="Freeze only downloaded source photos before fitting")
    args=parser.parse_args()
    if args.freeze_available and args.stage != "split":
        parser.error("--freeze-available applies to the split stage")
    torch.set_num_threads(5)
    if args.stage=="plan":
        STUDY.mkdir()
        write_json(STUDY/"protocol.json",fixed(STUDY))
    elif args.stage=="split":
        if (STUDY/"splits.json").exists():
            parser.error("Splits already frozen")
        split(STUDY, args.freeze_available)
    else:
        if (STUDY/"selected.json").exists():
            parser.error("Weights already selected")
        fit(STUDY)


if __name__=="__main__":
    main()
