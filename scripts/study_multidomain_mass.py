"""Select a cross-camera regression recipe before inspecting final weighed groups."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.linalg import cho_factor, cho_solve
import torch

from foodcal.menu_model import MenuModel
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_multidomain_mass import OUT, check_protocol, feature_path, read
from train_chinese_portion_menu import error_stats


DOMAINS = ("dfood", "fpb", "n5k")
POOLS = {"dfood_only": ("dfood",), "fpb_only": ("fpb",), "n5k_only": ("n5k",),
         "dfood_fpb": ("dfood","fpb"), "dfood_n5k": ("dfood","n5k"), "fpb_n5k": ("fpb","n5k"),
         "all": DOMAINS}
KERNELS = {"clip2":("clip",2), "clip6":("clip",6), "dual2":("dual",2), "dual6":("dual",6)}
REGULARIZATION = (.025,.1,.4,1.6)
CALIBRATION_LEVEL = .8
METRICS = ("mae","patient_mae")
CONFIG = ROOT/"models/chinese-plate/config.json"
PLATE = CONFIG.with_name("total.safetensors")


def protocol():
    return {
        "manifest":digest_file(OUT/"source_protocol.json"),
        "implementation":digest_file(Path(__file__)),
        "reference_assets":{str(p.relative_to(ROOT)):digest_file(p) for p in
                            (CONFIG,PLATE,ROOT/"foodcal/menu_model.py",ROOT/"foodcal/mass.py")},
        "pools":{k:list(v) for k,v in POOLS.items()},
        "kernels":{k:list(v) for k,v in KERNELS.items()},
        "regularization":list(REGULARIZATION),
        "targets":["direct_sqrt","residual_sqrt"],
        "training":"Weighted kernel ridge in sqrt-gram coordinates. Equal total weight per source domain and per physical group within each source. Direct model includes a training-weighted mean intercept. Residual model uses the existing frozen DFood-TJ release as an offset, with no constant correction for unfamiliar photos. No final meal type labels, physical image scale, source-domain identity, or measured weight are used at prediction time.",
        "comparisons":"Evaluate source-only, pairwise-training and all-source controls using the same selected recipe and training procedure. Compare to the frozen DFood-only cropped estimate and deployed Nutrition5k full-frame estimate on the same located images. Also report latter on all rows for reference.",
        "selection":"From the development role only and only on the all-source pool, first prefer recipes meeting the development error gate, then minimize the average per-source ratio of group-weighted MAE to the better existing same-frame baseline. Freeze selected features, target type, and regularization before opening calibration and held-out scores. Never use a held-out role for selection.",
        "error_gate":"In DFood-TJ, both MAE and mean group MAE must be at most 105% of the released DFood-TJ plate model. In both FPB and Nutrition5k they must be at most 90% of the corresponding best prior same-frame method for each metric. Gate must hold in development and held-out.",
        "range_gate":"In each calibration source, use equal-weight physical groups for the 80th conditional absolute-error quantile scaled by square root of predicted grams. The largest source quantile becomes one fixed radius parameter for every photo. Require >=70% conditional held-out coverage in all three sources. These are empirical ranges for this studied data, not calibrated confidence for arbitrary unseen cameras.",
        "scope":"Total weighed food in the photographed single-plate scope. For FPB, use sum of all measured boxes in the photograph, so missed neighboring food can worsen the score. Unlocated photos receive no candidate result. No reference to actual per-food weights at prediction time.",
    }


def current_protocol():
    expected=protocol()
    path=OUT/"model_protocol.json"
    if path.exists() and read(path) != expected:
        raise ValueError("Mass regression protocol changed after freezing")
    if not path.exists():
        write_json(path,expected)
    return expected


def prior_head():
    config=read(CONFIG)
    entry=config["heads"]["total"]
    if entry["encoder"] != "clip" or config["corrections"] or digest_file(PLATE) != entry["sha256"]:
        raise ValueError("Published plate model has changed")
    weights=load_file(str(PLATE))
    model=MenuModel(512,weights["dish_medians"],float(weights["total_median"]),spatial=entry["spatial"])
    model.load_state_dict(weights,strict=True)
    return model.eval()


def normalize(array):
    return array / np.maximum(np.linalg.norm(array,axis=1,keepdims=True),1e-8)


def representations(dino, clip):
    dino_avg = dino[:,1:].mean(axis=1)
    clip_avg = clip[:,1:].mean(axis=1)
    dual = np.concatenate([normalize(x) for x in (clip[:,0],clip_avg,dino[:,0],dino_avg)],axis=1) * .5
    return {"clip":normalize(clip[:,0]),"dual":dual}


def read_role(source, role):
    selected=[r for r in source if r["role"] == role]
    features,rgb,old=[],{},[]
    clips,dinos=[],[]
    seen=set()
    for row in selected:
        path=feature_path(row)
        with np.load(path,allow_pickle=False) as item:
            if str(item["source_sha"]) != row["sha256"]:
                raise ValueError("Photo and encoded features do not match")
            baseline=float(item["deployed_total"])
            if not np.isfinite(baseline) or baseline <= 0:
                raise ValueError("Invalid whole-frame reference estimate")
            rgb[row["key"]]=baseline
            if not item["plate"].size:
                continue
            if row["key"] in seen or item["plate"].shape!=(4,):
                raise ValueError("Unexpected plate geometry or duplicate photo")
            seen.add(row["key"])
            clip,dino=item["clip"].astype(np.float32),item["dino"].astype(np.float32)
            if clip.shape!=(17,512) or dino.shape!=(17,384) or not np.isfinite(clip).all() or not np.isfinite(dino).all():
                raise ValueError("Encoder features do not match protocol")
            clips.append(clip)
            dinos.append(dino)
            features.append(row)
            old.append(baseline)
    clip,dino=(np.stack(x) for x in (clips,dinos))
    head=prior_head()
    with torch.inference_mode():
        prior=np.concatenate([head(tensor)[0].numpy() for tensor in torch.from_numpy(clip).split(128)])
    domains=np.asarray([r["domain"] for r in features])
    counts=dict(Counter(r["domain"] for r in selected))
    located=dict(Counter(domains))
    if any(located.get(domain,0) < 25 for domain in DOMAINS):
        raise ValueError(f"Too few localized images for {role}: {located}")
    return {"rows":features, "all_rows":selected,"x":representations(dino,clip),"domain":domains,
            "group":np.asarray([r["group"] for r in features]),"grams":np.asarray([r["grams"] for r in features]),
            "prior":prior,"whole":np.asarray(old),"whole_by_key":rgb,"counts":counts,"located":located}


def weights(data, indexes):
    domains=data["domain"][indexes]
    groups=data["group"][indexes]
    w=np.empty(len(groups),np.float64)
    for domain in np.unique(domains):
        mask=domains==domain
        _, inverse, counts=np.unique(groups[mask],return_inverse=True,return_counts=True)
        w[mask]=1/(len(counts)*counts[inverse])
    return w/w.mean()


def feature_kernel(left,right,power):
    dot=np.clip(left @ right.T,-1.,1.)
    return np.power((1+dot)*.5,power).astype(np.float64)


def fit(train,indexes,kernel,reg):
    system=kernel.copy()
    w=weights(train,indexes)
    system.flat[::len(indexes)+1]+=reg/w
    factor=cho_factor(system,lower=True,overwrite_a=True,check_finite=False)
    y=np.sqrt(train["grams"][indexes])
    direct_offset=float(np.average(y,weights=w))
    rhs=np.column_stack([y-direct_offset,y-np.sqrt(train["prior"][indexes])])
    return cho_solve(factor,rhs,check_finite=False),direct_offset


def project(alpha,offset,projection,prior):
    corrected=projection @ alpha + np.column_stack([np.full(len(prior),offset),np.sqrt(prior)])
    return np.clip(corrected, np.sqrt(1.), np.sqrt(5000.))**2


def summarize(data,predicted):
    return {domain:error_stats(data["grams"][mask],predicted[mask],data["group"][mask])
            for domain in DOMAINS if (mask:=data["domain"]==domain).any()}


def baselines(data):
    sets = {"released_dfood_ellipse":summarize(data,data["prior"]),
            "deployed_whole_paired":summarize(data,data["whole"])}
    whole=[]
    for domain in DOMAINS:
        rows=[r for r in data["all_rows"] if r["domain"]==domain]
        whole.append(error_stats(np.asarray([r["grams"] for r in rows]),
                                 np.asarray([data["whole_by_key"][r["key"]] for r in rows]),
                                 np.asarray([r["group"] for r in rows])))
    return {**sets,"deployed_whole_all":dict(zip(DOMAINS,whole,strict=True))}


def benchmarks(reference,domain,metric):
    plate=reference["released_dfood_ellipse"][domain][metric]
    if domain == "dfood":
        return plate
    return min(plate,reference["deployed_whole_paired"][domain][metric])


def gate(metrics,reference):
    return all(metrics[domain][metric] <= (1.05 if domain == "dfood" else .90)*benchmarks(reference,domain,metric)
               for domain,metric in product(DOMAINS,METRICS))


def save_npz(path, **arrays):
    temporary=path.with_suffix(".partial.npz")
    np.savez(temporary,**arrays)
    temporary.replace(path)


def develop(source):
    if (OUT/"selection.json").exists():
        raise FileExistsError("Selection has already been frozen")
    current_protocol()
    train,data=(read_role(source,role) for role in ("train","development"))
    ref=baselines(data)
    epochs=[]
    indexes=np.arange(len(train["rows"]))
    best_key=None
    for kernel, (feature, power) in KERNELS.items():
        basis=train["x"][feature]
        system=feature_kernel(basis,basis,power)
        projection=feature_kernel(data["x"][feature],basis,power)
        selection_rank=None
        for reg in REGULARIZATION:
            alpha,offset=fit(train,indexes,system,reg)
            pred=project(alpha,offset,projection,data["prior"])
            for j,target in enumerate(("direct_sqrt","residual_sqrt")):
                metrics=summarize(data,pred[:,j])
                meets_gate=gate(metrics,ref)
                ratio=float(np.mean([metrics[d]["patient_mae"]/benchmarks(ref,d,"patient_mae") for d in DOMAINS]))
                result={"kernel":kernel,"regularization":reg,"target":target,"metrics":metrics,
                        "gate":meets_gate,"equal_domain_ratio":ratio}
                epochs.append(result)
                rank=(not meets_gate,ratio)
                if best_key is None or rank < best_key:
                    best_key=rank
                    selected=result
                    save_npz(OUT/"all.npz",basis=basis,alpha=alpha[:,j],offset=offset,
                             ids=np.asarray([row["key"] for row in train["rows"]]))
                if selection_rank is None or rank < selection_rank:
                    selection_rank=rank
        print(kernel,"best score",selection_rank,flush=True)
    feature,power=KERNELS[selected["kernel"]]
    arm_metrics={}; j=int(selected["target"]=="residual_sqrt")
    for arm,domains in POOLS.items():
        indexes=np.flatnonzero(np.isin(train["domain"],domains))
        basis=train["x"][feature][indexes]
        if arm != "all":
            system=feature_kernel(basis,basis,power)
            alpha,offset=fit(train,indexes,system,selected["regularization"])
            save_npz(OUT/(arm+".npz"),basis=basis,alpha=alpha[:,j],offset=offset,
                     ids=np.asarray([train["rows"][i]["key"] for i in indexes]))
        pred=predict(data,selected,arm)
        arm_metrics[arm]={"fit_images":len(indexes),"fit_groups":len(np.unique(train["group"][indexes])),
                          "scores":summarize(data,pred)}
    for domain,metric in product(DOMAINS,METRICS):
        reported=arm_metrics["all"]["scores"][domain][metric]
        if abs(reported-selected["metrics"][domain][metric]) > 1e-5:
            raise ValueError("Exported candidate doesn't reproduce its development score")
    write_json(OUT/"development_metrics.json",{"comparisons":arm_metrics,"baselines":ref,"sweep":epochs,
                                                "all_photos":data["counts"],"located_photos":data["located"]})
    write_json(OUT/"selection.json",{"recipe":selected,"protocol":digest_file(OUT/"model_protocol.json"),
                                     "models":{arm:digest_file(OUT/(arm+".npz")) for arm in POOLS},
                                     "development":digest_file(OUT/"development_metrics.json")})
    print("FROZEN",selected,flush=True)


def selected_model():
    current_protocol()
    selection=read(OUT/"selection.json")
    if selection["protocol"]!=digest_file(OUT/"model_protocol.json") or selection["development"]!=digest_file(OUT/"development_metrics.json"):
        raise ValueError("Selected recipe or development metrics changed")
    if any(digest_file(OUT/(name+".npz")) != h for name,h in selection["models"].items()):
        raise ValueError("Frozen study model changed")
    return selection["recipe"]


def predict(data,selected,arm):
    feature,power=KERNELS[selected["kernel"]]
    with np.load(OUT/(arm+".npz"),allow_pickle=False) as model:
        offset=np.sqrt(data["prior"]) if selected["target"]=="residual_sqrt" else float(model["offset"])
        corrected=feature_kernel(data["x"][feature],model["basis"],power) @ model["alpha"] + offset
    return np.clip(corrected,np.sqrt(1.),np.sqrt(5000.))**2


def group_quantile(values,groups,quantile):
    _, inv, counts=np.unique(groups,return_inverse=True,return_counts=True)
    order=np.argsort(values,kind="stable")
    w=np.cumsum(1/(counts[inv[order]]*len(counts)))
    return float(values[order][np.searchsorted(w,quantile)])


def calibrate(source):
    recipe=selected_model()
    data=read_role(source,"calibration")
    pred=predict(data,recipe,"all")
    score=np.abs(pred-data["grams"])/np.sqrt(pred)
    radii={}
    for domain in DOMAINS:
        mask=data["domain"]==domain
        radii[domain]=group_quantile(score[mask],data["group"][mask],CALIBRATION_LEVEL)
    write_json(OUT/"calibration.json",{"selection":digest_file(OUT/"selection.json"),"radii":radii,"radius":max(radii.values()),
                                       "scored":data["located"],"coverage_target":CALIBRATION_LEVEL})
    print("CALIBRATED",radii,flush=True)


def test(source):
    recipe=selected_model()
    calibration=read(OUT/"calibration.json")
    if calibration["selection"]!=digest_file(OUT/"selection.json"):
        raise ValueError("Calibration was not built for the frozen recipe")
    if (OUT/"held_out_metrics.json").exists():
        raise FileExistsError("Held-out study results already recorded")
    data=read_role(source,"held_out")
    ref=baselines(data)
    all_predictions={name:predict(data,recipe,name) for name in POOLS}
    model={arm:summarize(data,estimate) for arm,estimate in all_predictions.items()}
    half=calibration["radius"]*np.sqrt(all_predictions["all"])
    half_old=read(CONFIG)["total_radius"]
    band={}
    err=np.abs(all_predictions["all"]-data["grams"])
    err_base=np.abs(data["prior"]-data["grams"])
    for domain in DOMAINS:
        mask=data["domain"]==domain
        band[domain]={"coverage":float(np.mean(err[mask] <= half[mask])),
                      "median_halfwidth":float(np.median(half[mask])),
                      "published_coverage":float(np.mean(err_base[mask] <= half_old))}
    passes=gate(model["all"],ref)
    decision={"development_error_gate":recipe["gate"],"held_out_error_gate":passes,
              "held_out_range_gate":all(r["coverage"]>=.7 for r in band.values())}
    decision["qualifies"]=all(decision.values())
    rows=[{"key":r["key"],"domain":r["domain"],"group":r["group"],"sha256":r["sha256"],"weighed":r["grams"],
           "whole":float(data["whole"][i]),"prior":float(data["prior"][i]),
           "models":{arm:float(vals[i]) for arm,vals in all_predictions.items()},
           "range":[max(0.,float(all_predictions["all"][i]-half[i])),float(all_predictions["all"][i]+half[i])]}
          for i,r in enumerate(data["rows"])]
    metrics={"all_photos":data["counts"],"located_photos":data["located"],"baselines":ref,"arms":model,"ranges":band,
             "decision":decision,"selection":digest_file(OUT/"selection.json"),"calibration":digest_file(OUT/"calibration.json")}
    write_json(OUT/"held_out_predictions.json",rows)
    write_json(OUT/"held_out_metrics.json",metrics)
    print("HELD OUT",model["all"],band,decision,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","develop","calibrate","test"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage=="freeze":
        current_protocol()
    else:
        {"develop":develop,"calibrate":calibrate,"test":test}[args.stage](check_protocol())
