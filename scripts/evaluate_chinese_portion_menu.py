"""Lock development-selected dishes, calibrate empirical errors, and report a separate final cohort."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizerFast, ChineseCLIPModel

from train_chinese_portion_menu import STUDY, TASKS, chosen, load_split, name_scores, predict, read, require_plan, summarize
from prepare_chinese_portions import DATASET, ROOT
from prepare_dishseg_pilot import digest_file, write_json


def freeze_text(study):
    directory=ROOT/"models/chinese-clip-vit-base-patch16"
    menu=read(DATASET/"menu.json")
    tokenizer=BertTokenizerFast(vocab_file=str(directory/"vocab.txt"))
    model=ChineseCLIPModel.from_pretrained(directory,local_files_only=True).eval()
    prompts=["一盘中餐，菜品是"+r["name"]+"。" for r in menu]
    inputs=tokenizer(prompts,return_tensors="pt",padding=True)
    with torch.inference_mode():
        # Mirrors upstream Chinese-CLIP forward: project CLS, not the optional BERT pooler.
        feats=model.text_projection(model.text_model(**inputs).last_hidden_state[:,0])
        feats=torch.nn.functional.normalize(feats,dim=1)
        reference=model(**{k:v[:1] for k,v in inputs.items()},pixel_values=torch.zeros(1,3,224,224)).text_embeds
        torch.testing.assert_close(feats[:1],reference,atol=1e-5,rtol=1e-4)
    np.save(study/"text.npy",feats.numpy())


def outputs(study,key):
    data_cache={}
    selected={}
    for index,task in enumerate(TASKS):
        ck,model=chosen(study,task)
        if ck["encoder"] not in data_cache:
            data_cache[ck["encoder"]]=load_split(study,key,ck["encoder"])
        data=data_cache[ck["encoder"]]
        selected[task]=predict(model,data)[index]
    if "clip" not in data_cache:
        data_cache["clip"]=load_split(study,key,"clip")
    for other in data_cache.values():
        if other["id"]!=data["id"]:
            raise ValueError("Image encoders returned different photo sets")
    image=data_cache["clip"]["x"][:,0].numpy()
    zero=(image/np.linalg.norm(image,axis=1,keepdims=True)) @ np.load(study/"text.npy").T
    return data, [selected[k] for k in TASKS],ck["stats"],zero


def subset(data,grams,stats):
    y=data["y"].numpy()
    chosen=[]
    for j,ok in enumerate(stats["supported"]):
        keep=y[:,j]>0
        gt=y[keep,j]
        chosen.append(bool(ok and len(gt)>=8 and len(set(data["patient"][keep]))>=2
                    and np.abs(gt-grams[keep,j]).mean()<.95*np.abs(gt-stats["medians"][j]).mean()))
    return chosen


def delta_ci(actual,new,old,patients):
    """Photo/portion-weighted MAE reduction, resampling whole participants."""
    if len(actual)==0:
        return None
    delta=np.abs(old-actual)-np.abs(new-actual)
    names=np.unique(patients)
    pairs=np.array([[delta[patients==g].sum(),(patients==g).sum()] for g in names])
    draws=np.random.default_rng(42).integers(len(names),size=(2000,len(names)))
    sums=pairs[draws].sum(axis=1)
    return {"gain_g":float(delta.mean()),"patient_bootstrap_95":np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist()}


def q80(errors):
    return float(np.quantile(errors,.80,method="higher"))


def gates(report):
    def better(a,b):
        return bool(a and b and a["mae"]<=.95*b["mae"] and a["patient_mae"]<b["patient_mae"])
    return {"total":all(better(report["total"],b) for b in report["total_baselines"].values()),
            "all_portions":better(report["portion"],report["median_portion"]),
            "selected_portions":better(report["selected_portions"]["portion"],report["selected_portions"]["median_portion"]),
            "presence":report["presence"]["recall3"]>=max(report["frequency_presence"]["recall3"],report["zero_shot"]["recall3"])+.05}


def report(study,key,data,out,stats,zero,chosen_dishes,calibration=None):
    summary=summarize(data,out,stats)
    y=data["y"].numpy()
    portion=summarize(data,out,stats,chosen_dishes)
    summary["selected_portions"]={k:portion[k] for k in ("portion","median_portion")}
    summary["zero_shot"]=name_scores(y,zero)
    summary["gates"]=gates(summary)
    summary["total_delta_vs_deployed"]=delta_ci(data["total"],out[0],data["baseline"][:,0],data["patient"])
    by_dish=[]
    for keyset,mask in (("all_supported",stats["supported"]),("selected",chosen_dishes)):
        i,j=np.where((y>0)&np.asarray(mask))
        summary["delta_"+keyset]=delta_ci(y[i,j],out[1][i,j],np.array(stats["medians"])[j],data["patient"][i])
        if calibration and len(i):
            radii = np.asarray(calibration["portion_radius"])[j]
            summary["band_"+keyset] = {"n": len(i), "coverage": float(np.mean(np.abs(y[i,j]-out[1][i,j]) <= radii))}
    # Preserve all three rankings so accuracy can be checked directly against the source manifest.
    scores = (out[2], np.broadcast_to(stats["frequency"], y.shape), zero)
    rankings = [np.argsort(-s, axis=1, kind="stable")[:, :3] for s in scores]
    with (study/f"{key}_names.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["photo", "predicted", "frequency", "zero_shot"])
        for row, identifier in enumerate(data["id"]):
            writer.writerow([identifier, *[" ".join(str(data["codes"][j]) for j in ranks[row]) for ranks in rankings]])
    if calibration:
        error=np.abs(data["total"]-out[0])
        summary["empirical_total_band"]={"radius":calibration["total_radius"],"coverage":float(np.mean(error<=calibration["total_radius"]))}
    with (study/f"{key}_predictions.csv").open("x",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["photo","anonymous_group","food_id","actual_grams","estimated_grams","training_dish_median","supported","dev_selected",
                         "dish_error_radius","actual_total","estimated_total","existing_total","online_model_total"])
        for i,j in zip(*np.where(y>0),strict=True):
            radius=calibration["portion_radius"][j] if calibration else ""
            writer.writerow([data["id"][i],data["patient"][i],data["codes"][j],float(y[i,j]),float(out[1][i,j]),
                        stats["medians"][j],stats["supported"][j],chosen_dishes[j],radius,data["total"][i],
                        float(out[0][i]),*data["baseline"][i].tolist()])
    for j,code in enumerate(data["codes"]):
        mask=y[:,j]>0
        errors=np.abs(y[mask,j]-out[1][mask,j])
        if len(errors):
            by_dish.append({"id":code,"portions":len(errors),"participants":len(set(data["patient"][mask])),
                "mae":float(errors.mean()),"median_baseline_mae":float(np.abs(y[mask,j]-stats["medians"][j]).mean()),
                "calibrated_coverage":float((errors<=calibration["portion_radius"][j]).mean()) if calibration else None})
    summary["by_dish"]=by_dish
    write_json(study/f"{key}_metrics.json",summary)
    return summary


def calibrate(study):
    freeze_text(study)
    data,out,stats,zero=outputs(study,"development")
    selected=subset(data,out[1],stats)
    dev=report(study,"development",data,out,stats,zero,selected)
    cal,out,_,_=outputs(study,"calibration")
    y=cal["y"].numpy()
    base=(y>0)&np.array(stats["supported"])
    fallback=q80(np.abs(out[1][base]-y[base]))
    radii=[]
    calibration_sources = []
    for j in range(y.shape[1]):
        valid=y[:,j]>0
        groups = len(set(cal["patient"][valid]))
        use_dish = valid.sum() >= 20 and groups >= 3
        radii.append(q80(np.abs(out[1][valid,j]-y[valid,j])) if use_dish else fallback)
        calibration_sources.append({"scope": "dish" if use_dish else "pooled", "n": int(valid.sum()), "groups": groups})
    record={"selected_dishes":selected,"development_gates":dev["gates"],
            "total_radius":q80(np.abs(out[0]-cal["total"])),"portion_radius":radii,"pooled_dish_radius":fallback,
            "calibration_photos":len(y),"calibration_patients":len(set(cal["patient"])), "portion_radius_sources":calibration_sources,
            "selected_sha256":digest_file(study/"selected.json"),"split_sha256":digest_file(study/"splits.json"),
            "text_sha256":digest_file(study/"text.npy"),"evaluation_sha256":digest_file(Path(__file__))}
    write_json(study/"locked.json",record)


def evaluate(study):
    lock=read(study/"locked.json")
    for k,f in (("selected_sha256","selected.json"),("split_sha256","splits.json"),("text_sha256","text.npy")):
        if digest_file(study/f)!=lock[k]:
            raise ValueError("Frozen study assets changed")
    if digest_file(Path(__file__))!=lock["evaluation_sha256"]:
        raise ValueError("Locked scoring implementation changed")
    data,out,stats,zero=outputs(study,"held_out")
    results=report(study,"held_out",data,out,stats,zero,lock["selected_dishes"],lock)
    print(json.dumps({k:v for k,v in results.items() if k!="by_dish"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate"))
    args=parser.parse_args()
    require_plan(STUDY)
    torch.set_num_threads(5)
    target="locked.json" if args.stage=="calibrate" else "held_out_metrics.json"
    if (STUDY/target).exists():
        parser.error("This result already exists")
    (calibrate if args.stage=="calibrate" else evaluate)(STUDY)
