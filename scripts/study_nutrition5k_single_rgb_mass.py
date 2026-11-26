"""Repeat the frozen eight-arm Nutrition5k study using corrected per-image features."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from rebuild_nutrition5k_single_rgb_features import OUT, ROOT, SRC, digest, read, stamp, write_new
from study_named_rgb_mass import learned, priors
from study_nutrition5k_named_mass_share import CHECKS, PortionModel, kernel_predictions, rankings, train_net, typical

SOURCE = Path(__file__).resolve()
DEVICE = "mps"


def load_inputs(use_query=False):
    protocol = read(OUT / "protocol.json")
    assert all(digest(ROOT / p)==h for p,h in protocol["source_sha256"].items())
    feature = read(OUT / "features.json")
    assert digest(OUT / "train_tokens.npy") == feature["verified"]["train"]["features_sha256"]
    train = read(SRC / "train.json")
    names = sorted({name for r in train for name in r["grams"]})
    ids = {name:i for i,name in enumerate(names)}
    photos = list(train)
    tokens = np.load(OUT / "train_tokens.npy",allow_pickle=False)
    if use_query:
        assert digest(OUT / "query_tokens.npy") == feature["verified"]["query"]["features_sha256"]
        query = read(SRC / "query.json")
        photos += query["photos"]
        tokens = np.concatenate([tokens,np.load(OUT / "query_tokens.npy",allow_pickle=False)])
    grams = np.zeros((len(photos),len(names)),dtype=np.float32)
    for i,r in enumerate(train):
        for name, mass in r["grams"].items():
            grams[i,ids[name]] = mass
    return train, names, ids, photos, tokens.astype(np.float32), grams, np.array([r["group"] for r in photos])


def fit_pool(tokens, grams, rows, train, held, ids):
    prior = priors(grams,train)
    values,_ = learned(tokens,grams,rows,train,held,prior,False,ids,DEVICE)
    return values["pool_24"], prior


def choose(records):
    stats = {}
    for method in records[0]["values"]:
        per_rank = {}
        for rank in (0,1,2,3):
            by = defaultdict(list)
            for r in records:
                if rank in (0,r["rank"]):
                    by[r["group"]].append(abs(r["grams"]-r["values"][method]))
            per_rank[str(rank)] = {"session_mae":float(np.mean([np.mean(e) for e in by.values()])),
                                   "mae":float(np.mean([a for e in by.values() for a in e]))}
        stats[method] = {"rank":per_rank,"criterion":.5*(per_rank["0"]["session_mae"]+per_rank["1"]["session_mae"])}
    best = min(stats,key=lambda m:(stats[m]["criterion"],stats[m]["rank"]["0"]["mae"],m))
    return best, stats


def select():
    train, names, ids, _, tokens, grams, groups = load_inputs()
    hold = OUT / "fit_protocol.json"
    recipe = {"study_sha256":digest(SOURCE),"features_sha256":digest(OUT/"features.json"),
              "frozen_protocol_sha256":digest(OUT/"protocol.json"),"device":DEVICE}
    if not hold.exists():
        write_new(hold,recipe)
    assert read(hold)==recipe
    files = []
    for k,val in enumerate(read(SRC / "protocol.json")["folds"]):
        path = OUT / f"fold_{k}.json"
        files.append(path)
        if path.exists():
            continue
        fit = np.array([i for i,r in enumerate(train) if r["validation_group"] not in val])
        check = np.array([i for i,r in enumerate(train) if r["validation_group"] in val])
        assert set(groups[fit]).isdisjoint(groups[check])
        base, frac = typical(grams[fit],groups[fit])
        methods = {"top3_name_only":np.tile(base,(len(check),1))}
        methods.update(kernel_predictions(tokens[:,0],grams,fit,check,groups,base))
        for shares in (False,True):
            fitted, guides = train_net(tokens,grams,train,fit,check,groups,base,frac,shares,names,DEVICE,CHECKS)
            methods.update(fitted)
        methods["pool_24"], _ = fit_pool(tokens,grams,train,fit,check,ids)
        lookup = {idx:j for j,idx in enumerate(check)}
        rows = []
        for i,name,rank in rankings(train,check):
            rows.append({"idx":i,"name":name,"rank":rank,"group":groups[i],"grams":train[i]["grams"][name],
                         "values":{m:float(v[lookup[i],ids[name]]) for m,v in methods.items()}})
        write_new(path,{"records":rows,"fit_n":len(fit),"held_n":len(check),"training_increment_pairs":guides,
                        "fit_sessions":sorted(set(groups[fit])),"held_sessions":sorted(set(groups[check]))})
        print("Training-only fold",k,"completed",len(rows),"designated names", flush=True)
    best,stats = choose([r for file in files for r in read(file)["records"]])
    write_new(OUT/"selection.json",{"time_utc":stamp(),"best":best,"training_oof":stats,
                                     "fold_sha256":[digest(p) for p in files],"fit_protocol_sha256":digest(hold)})
    print("Selected",best,"from corrected training groups",flush=True)


def predict():
    select_record = read(OUT/"selection.json")
    assert select_record["fit_protocol_sha256"]==digest(OUT/"fit_protocol.json")
    assert read(OUT/"fit_protocol.json")["study_sha256"]==digest(SOURCE)
    chosen = select_record["best"]
    train, names, ids, photos, tokens, grams, groups = load_inputs(use_query=True)
    n = len(train)
    fit, held = np.arange(n),np.arange(n,len(photos))
    assert set(groups[fit]).isdisjoint(groups[held])
    base,frac = typical(grams[fit],groups[fit])
    pool, medians = fit_pool(tokens,grams,train,fit,held,ids)
    if chosen.startswith(("direct_","share_")):
        snapshots = []
        def capture(module, args, result):
            if isinstance(module,PortionModel) and not module.training and not snapshots:
                snapshots.append(module)
        with torch.nn.modules.module.register_module_forward_hook(capture):
            fitted, guides = train_net(tokens,grams,train,fit,held,groups,base,frac,chosen.startswith("share_"),
                                      names,DEVICE,(int(chosen.split("_")[1]),))
        values = fitted[chosen]
        model, = snapshots
        file = OUT / "head.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(file))
        write_new(OUT/"model.json",{"method":chosen,"head_sha256":digest(file),"features_sha256":digest(OUT/"features.json"),
                  "use_total":model.use_total,"total_anchor_g":model.total_anchor,"names":names,"training_photos":n,
                  "training_sessions":len(set(groups[fit])),"training_increment_pairs":guides,
                  "selection_sha256":digest(OUT/"selection.json")})
    elif chosen=="pool_24":
        values=pool
    elif chosen=="top3_name_only":
        values=np.tile(base,(len(held),1))
    else:
        values=kernel_predictions(tokens[:,0],grams,fit,held,groups,base)[chosen]
    query = read(SRC/"query.json")
    positions = {r["photo"]:i for i,r in enumerate(query["photos"])}
    jobs = []
    for r in query["queries"]:
        j = positions[r["photo"]]
        name = r["target_name"].casefold()
        k = ids[name]
        jobs.append({"query_id":r["query_id"],"photo":r["photo"],"name":name,"group":groups[n+j],
                     "candidate":float(values[j,k]),"pool_24":float(pool[j,k]),"name_median":float(medians[k]),
                     "weighted_name_prior":float(base[k])})
    write_new(OUT/"predictions.json",jobs)
    write_new(OUT/"prediction_lock.json",{"time_utc":stamp(),"model":chosen,"predictions_sha256":digest(OUT/"predictions.json"),
              "selection_sha256":digest(OUT/"selection.json"),"features_sha256":digest(OUT/"features.json"),
              "study_uses_test_answers":False})
    print("Locked",len(jobs),"historical queries, corrected single RGB",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("select","predict"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.phase=="select":
        select()
    else:
        predict()
