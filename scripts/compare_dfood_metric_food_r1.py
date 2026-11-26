"""Pair the frozen learned-distance DFood model with official Food-R1 on every named development query."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from prepare_named_rgb_mass import CURRENT_OUT, MENU, QUERY, ROOT, digest, read, write_new
from study_dfood_metric_portions import BASE, OUTPUT, make_pairs, prepare, views

OFFICIAL = ROOT / "runs/food_r1_official_mlx_bf16_v1"


def predict(directory, model):
    state = read(model/"selection.json")
    protocol = read(QUERY/"protocol.json")["outputs_sha256"]
    release = read(OFFICIAL/"independent_score.json")
    encoded = CURRENT_OUT/"dfood"
    if (digest(model/"projection.npy") != state["projection_sha256"] or
            digest(QUERY/"dfood_inputs.json") != protocol["dfood_inputs.json"] or
            digest(OFFICIAL/"predictions.jsonl") != release["prediction_sha256"] or
            digest(OFFICIAL/"protocol.json") != release["official_protocol_sha256"]):
        raise ValueError("Frozen portion weights, handles or official results changed")
    directory.mkdir(parents=True,exist_ok=False)
    write_new(directory/"protocol.json", {
        "objective":"Compare the already selected distance to unmodified Food-R1 and nine-person retrieval for all 50 "
            "original named DFood development targets. No parameter changes, selection, or exclusions. "
            "This is a retrospective, known-name comparison on 12 distinct people from the reused development role. "
            "Both models receive the same frozen plate-cropped source PNG and name; DINO additionally suppresses possible blue LCD pixels.",
        "projection_sha256":state["projection_sha256"],"chosen":state["chosen"],"public_model":read(OFFICIAL/"protocol.json")["model"],
        "public_revision":read(OFFICIAL/"protocol.json")["revision"],"official_predictions_sha256":release["prediction_sha256"],
        "target_inputs_sha256":protocol["dfood_inputs.json"], "script_sha256":digest(Path(__file__))})
    train,dev,codes,grams,features,_ = prepare()
    names = {r["name"]:r["id"] for r in read(MENU)}
    jobs = read(QUERY/"dfood_inputs.json")
    cached = read(encoded/"feature_receipt.json")["sha256"]
    positions = {r["photo"]:i+len(train) for i,r in enumerate(dev)}
    old = {r["query_id"]:r for r in read(encoded/"fitting/predictions.json")}
    seen = set()
    targets = []
    for row in jobs:
        photo = row["photo"]
        idx = positions[photo]
        if row["group"] != dev[idx-len(train)]["group"] or digest(ROOT/row["path"]) != row["image_sha256"]:
            raise ValueError("RGB or participant identity changed")
        if photo not in seen:
            path = encoded/"tokens"/f"{photo}.npz"
            if digest(path) != cached[photo]:
                raise ValueError("Query image features changed")
            with np.load(path,allow_pickle=False) as data:
                vec = data["tokens"][0].astype(np.float32)
            if not np.array_equal(vec, features[idx]):
                raise ValueError("Known-name and mixed-menu input descriptors disagree")
            seen.add(photo)
        targets.append((idx,codes.index(names[row["target_name"]])))
    if len(targets) != 50 or len(seen) != 12 or len(set(r["group"] for r in jobs)) != 12:
        raise ValueError("Known-name comparison population changed")
    pairs, base = make_pairs(features,grams,train+dev,np.arange(len(train)),targets)
    params = torch.from_numpy(np.load(model/"projection.npy",allow_pickle=False))
    est = views(params,features,pairs,state["chosen"].split("_")[1])
    rows = []
    for k,row in enumerate(jobs):
        if base[k] != old[row["query_id"]]["values"]["nearest_9"]:
            raise ValueError("Previously verified same-crop nine-person model did not replicate")
        rows.append({k:row[k] for k in ("query_id","photo","group","target_name","image_sha256")} |
                    {BASE:float(base[k]),"learned_kernel":float(est[k])})
    write_new(directory/"predictions.json",rows)
    write_new(directory/"prediction_lock.json",{"predictions_sha256":digest(directory/"predictions.json"),
                                                 "protocol_sha256":digest(directory/"protocol.json")})


def score(directory):
    spec = read(directory/"protocol.json")
    lock = read(directory/"prediction_lock.json")
    answers = QUERY/"dfood_answers.json"
    if (digest(directory/"predictions.json") != lock["predictions_sha256"] or
            digest(directory/"protocol.json") != lock["protocol_sha256"] or
            digest(answers) != read(QUERY/"protocol.json")["outputs_sha256"][answers.name] or
            digest(OFFICIAL/"predictions.jsonl") != spec["official_predictions_sha256"]):
        raise ValueError("Answers or predictions changed")
    true = read(answers)
    outputs = [json.loads(line) for line in (OFFICIAL/"predictions.jsonl").read_text().splitlines()]
    official = {r["query_id"]:r["grams"] for r in outputs if r["role"] == "dfood"}
    rows = read(directory/"predictions.json")
    if len(rows) != len(official) or true.keys() != official.keys() or {r["query_id"] for r in rows} != true.keys():
        raise ValueError("Public and local query population differs")
    for r in rows:
        r["actual_g"] = true[r["query_id"]]["grams"]
        r["food_r1"] = official[r["query_id"]]
    methods = (BASE,"food_r1","learned_kernel")
    values = np.array([[abs(r[m]-r["actual_g"]) for m in methods] for r in rows])
    people = sorted(set(r["group"] for r in rows))
    sums = np.stack([np.sum(values[[r["group"] == person for r in rows]],axis=0) for person in people])
    counts = Counter(r["group"] for r in rows)
    rng = np.random.default_rng(20261126)
    sampled = rng.integers(0,len(people),size=(4000,len(people)))
    boot = sums[sampled].sum(1) / np.array([counts[p] for p in people])[sampled].sum(1)[:,None]
    stats = {"portions":len(rows), "people":len(people),"target_mae_g":dict(zip(methods,values.mean(0).tolist(),strict=True)),
             "learned_minus_food_r1_paired_95_g":np.quantile(boot[:,2]-boot[:,1],[.025,.975]).tolist(),
             "learned_minus_nine_paired_95_g":np.quantile(boot[:,2]-boot[:,0],[.025,.975]).tolist(),
             "answers_sha256":digest(answers)}
    write_new(directory/"scored.json",rows)
    write_new(directory/"metrics.json",stats)
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("predict","score"))
    cli.add_argument("--model",type=Path,default=OUTPUT)
    cli.add_argument("--output",type=Path,default=OUTPUT/"known_food_r1")
    args = cli.parse_args()
    if args.step == "predict":
        predict(args.output,args.model)
    else:
        score(args.output)
