"""Check the released DPF RGB model on its native test set and weighed food crops."""
import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image
import torch

from evaluate_dpf_food_mass import BASE, ROOT, SOURCE, build_predictor, digest, read, statistics


def native():
    manifests = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
    forecasts = ROOT / "runs/food_mass_v1/evaluation/predictions.csv"
    fixed = set((SOURCE/"data/splits/depth_test_ids.txt").read_text().split())
    training = set((SOURCE/"data/splits/depth_train_ids.txt").read_text().split())
    with forecasts.open() as stream:
        previous = {r["dish_id"]: r for r in csv.DictReader(stream) if r["split"]=="test"}
    rows = []
    with manifests.open() as stream:
        for r in csv.DictReader(stream):
            if r["split"] != "test":
                continue
            pred = previous[r["dish_id"]]
            assert r["official_split"] == "test" and r["sha256"] == pred["image_sha256"]
            assert float(r["total_mass_grams"]) == float(pred["measured_grams"])
            rows.append({"id":r["dish_id"],"path":r["image_path"],"sha256":r["sha256"],
                         "group":r["group_id"],"actual":float(r["total_mass_grams"]),"existing":float(pred["predicted_grams"])})
    assert not fixed & training and fixed == {r["id"] for r in rows}
    return rows


def crops():
    manifests = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
    forecasts = ROOT / "runs/overlap_context_mass_v3/validation_predictions.csv"
    with forecasts.open() as stream:
        previous = {r["instance_id"]:r for r in csv.DictReader(stream)}
    rows = []
    for s in manifests.read_text().splitlines():
        r = json.loads(s)
        if r["split"] != "val":
            continue
        pred = previous[r["instance_id"]]
        assert r["measured_grams"] == float(pred["measured_grams"]) and r["source_class"] == pred["true_class"]
        rows.append({"id":r["instance_id"],"path":r["image_path"],"sha256":r["image_sha256"],"group":r["physical_group_id"],
                     "source_class":r["source_class"],"stratum":pred["stratum"],"bbox":r["bbox"],
                     "actual":r["measured_grams"],"existing":float(pred["confirmed_v2_visual"]),
                     "oracle_class_median":float(pred["confirmed_class_median"])})
    if len(rows)!=380 or {r["id"] for r in rows}!=set(previous):
        raise ValueError("Incomplete FPB validation set")
    return rows


def run(study, device):
    rows = native() if study=="native" else crops()
    out = BASE/("dpf_"+study)
    plan = {"study":study,"rev":"05850dd44c18c12e2af4bfd7ff17e570164ea098","model":"Food2K DPF IP released by T0MYYY",
            "input":"Unmodified plate photo on the complete frozen official Nutrition5k depth test split." if study=="native" else
            "FPB validation set, known food bounding boxes. Crop tightly from the original using floor/ceil, then apply DPF unchanged with predicted depth. No category input, plate context, area allocation or gram adjustment. Report overlap strata. Only proceed to held-out FPB frames if the frozen model beats both the existing box model and confirmed-class median on validation MAE, overall and on intersecting boxes.",
            "device":device,"rows":rows}
    out.mkdir(parents=True,exist_ok=True)
    path = out/"protocol.json"
    if path.exists() and read(path)!=plan:
        raise ValueError("Frozen partition or weights changed")
    path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
    predictor, nkeys = build_predictor(device)
    journal = out/"predictions.jsonl"
    done = [json.loads(s) for s in journal.read_text().splitlines()] if journal.is_file() else []
    if len(done)>len(rows) or any(any(row[k]!=v for k,v in item.items()) for row,item in zip(done,rows)):
        raise ValueError("Mismatched journal")
    verified=set()
    with journal.open("a") as stream, torch.inference_mode():
        for index,item in enumerate(rows[len(done):],len(done)+1):
            path=ROOT/item["path"]
            if path not in verified:
                assert digest(path)==item["sha256"]
                verified.add(path)
            with Image.open(path) as source:
                image=source.convert("RGB")
            if "bbox" in item:
                x1,y1,x2,y2=item["bbox"]
                image=image.crop((math.floor(x1*image.width),math.floor(y1*image.height),
                                  math.ceil(x2*image.width),math.ceil(y2*image.height)))
            guess=predictor(image)
            if not math.isfinite(guess):raise ValueError("Invalid model output")
            row={**item,"dpf":guess}
            stream.write(json.dumps(row)+"\n");stream.flush();done.append(row)
            if index%50==0:print(index,len(rows),flush=True)
    keys=("dpf","existing") if study=="native" else ("dpf","existing","oracle_class_median")
    groups={"overall":done}
    if study=="crops":
        for k in sorted({r["stratum"] for r in done}):
            groups[k]=[r for r in done if r["stratum"]==k]
    metrics={group:{k:statistics(values,k) for k in keys} for group,values in groups.items()}
    result={"metrics":metrics,"strict_state_dict_keys":nkeys,"n_photos":len({r["path"] for r in rows}),
            "nonpositive_outputs":sum(r["dpf"]<=0 for r in done),"forecast_digest":digest(journal)}
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("native","crops"))
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.study,args.device)
