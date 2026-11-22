"""Check the frozen DFood-TJ release on a different weighed collection and camera."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from foodcal.chinese_plate import ChinesePlateEstimator
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_chinese_portions import ROOT
from prepare_dishseg_pilot import digest_file, write_json
from train_chinese_portion_menu import STUDY, error_stats, read

SOURCE = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
OUT = STUDY.parent / "fpb_transfer"


def weighed_photos(split):
    groups = defaultdict(list)
    for line in SOURCE.read_text().splitlines():
        item = json.loads(line)
        if item["split"] == split:
            groups[item["image_source"]].append(item)
    photos, identical = [], {}
    for _, items in sorted(groups.items()):
        row = items[0]
        key = row["image_sha256"]
        image, label = ROOT / row["image_path"], ROOT / row["label_path"]
        if digest_file(image) != key or digest_file(label) != row["label_sha256"]:
            raise ValueError("Changed weighed source")
        lines = [s.split() for s in label.read_text().splitlines() if s.strip()]
        if len(lines) != len(items) or any(len(line) != 6 for line in lines):
            raise ValueError("Incomplete measured meal")
        for item in items:
            line = lines[item["object_index"]]
            if (int(line[0]) != item["source_class_id"] or Decimal(line[5]) != Decimal(item["measured_grams_decimal"])
                    or item["physical_group_id"] != row["physical_group_id"]):
                raise ValueError("Incorrect source instance")
        signature = (row["physical_group_id"], sorted((int(s[0]),Decimal(s[5])) for s in lines))
        pixels = row["pixel_sha256"]
        if pixels in identical:
            if identical[pixels] != signature:
                raise ValueError("Conflicting weights for identical food pixels")
            continue
        identical[pixels] = signature
        photos.append({"photo":row["image_path"], "sha256":key, "group":row["physical_group_id"],
                       "total":float(sum(Decimal(line[5]) for line in lines)),
                       "rice":sum(r["measured_grams"] for r in items if r["source_class"]=="rice"),
                       "instances":len(lines)})
    return photos,len(groups)-len(photos)


def plan():
    photos,duplicates = weighed_photos("val")
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "protocol.json", {"source_sha256":digest_file(SOURCE),"photos":photos,"duplicate_views_removed":duplicates,
               "study":"External, all project FPB validation images drawn from official train. DFood-TJ model has never trained on FPB. The target is the sum of all weighed food instances, with rice assessed only for exact source rice. FPB neither tunes nor selects the DFood-TJ release.",
               "metrics":"Coverage, per-image and collection-group-balanced MAE, and actual transport of DFood-TJ empirical intervals. Compare existing Nutrition5k on the same photos; report its full-population error too."})
    print(len(photos), "photos", len({r["group"] for r in photos}), "collection groups")


def describe(rows, actual, predicted):
    valid = [r for r in rows if r.get(predicted) is not None]
    if not valid:
        return None
    return error_stats(np.array([r[actual] for r in valid]),np.array([r[predicted] for r in valid]),np.array([r["group"] for r in valid]))


def evaluate():
    plan_record = read(OUT/"protocol.json")
    if digest_file(SOURCE) != plan_record["source_sha256"]:
        raise ValueError("Weighed validation source changed")
    plate = ChinesePlateEstimator(device="mps")
    if not plate.info()["ready"]:
        raise ValueError("Export a validated DFood-TJ plate model first")
    model, _ = load_mass_checkpoint(ROOT/"models/food_mass/best.pt","mps")
    model.eval()
    old_transform = mass_transform()
    source_hashes = set()
    for path in (STUDY.parent/"features").glob("*.npz"):
        with np.load(path) as rec:
            source_hashes.add(str(rec["source_sha"]))
    rows = []
    with torch.inference_mode():
        for source in plan_record["photos"]:
            image = ROOT / source["photo"]
            if digest_file(image) != source["sha256"] or source["sha256"] in source_hashes:
                raise ValueError("Source photo changed or overlaps DFood-TJ source")
            with Image.open(image) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            result = plate.predict(rgb)
            total = result["total"]
            rice = result["portions"].get("dfood_000") if source["rice"] > 0 else None
            rows.append({**source, "located":result["located"],"new":total["grams"] if total else None,
                         "old":float(model(old_transform(rgb).unsqueeze(0).to("mps")).item()),
                         "new_rice":rice["grams"] if rice else None,
                         "in_band":total["range"][0]<=source["total"]<=total["range"][1] if total else None})
    located = [r for r in rows if r["located"]]
    known = [r["in_band"] for r in located if r["in_band"] is not None]
    metrics = {"photos":len(rows), "located":len(located), "groups":len({r["group"] for r in rows}),
               "new_total":describe(located,"total","new"), "old_total_paired":describe(located,"total","old"),
               "old_total_all":describe(rows,"total","old"), "new_named_rice":describe(located,"rice","new_rice"),
               "rice_photos":sum(r["rice"]>0 for r in rows),"empirical_total_band_coverage":float(np.mean(known)) if known else None}
    write_json(OUT/"result.json",{"protocol_sha256":digest_file(OUT/"protocol.json"),
               "model_sha256":digest_file(plate.directory/"config.json"), "metrics":metrics, "rows":rows})
    print(json.dumps(metrics))


def export():
    result=read(OUT/"result.json")
    reference=read(OUT/"protocol.json")
    directory=ROOT/"models/chinese-plate"
    if (result["protocol_sha256"]!=digest_file(OUT/"protocol.json") or
            result["model_sha256"]!=digest_file(directory/"config.json") or
            reference["source_sha256"]!=digest_file(SOURCE)):
        raise ValueError("External audit does not match the current model and measured photos")
    source,_=weighed_photos("val")
    if source!=reference["photos"] or any(any(r[k]!=v for k,v in original.items())
            for original,r in zip(source,result["rows"],strict=True)):
        raise ValueError("External audit source and totals disagree")
    radius=read(directory/"config.json")["total_radius"]
    rows=[r for r in result["rows"] if r["new"] is not None]
    errors=[abs(r["new"]-r["total"]) for r in rows]
    coverage=float(np.mean([r["in_band"] for r in rows]))
    if (any(not r["located"] or abs(e-radius)>.11 and r["in_band"]!=(e<radius)
            for e,r in zip(errors,rows,strict=True))
            or not np.isclose(np.mean(errors),result["metrics"]["new_total"]["mae"])
            or not np.isclose(coverage,result["metrics"]["empirical_total_band_coverage"])):
        raise ValueError("External photo predictions do not reproduce the published metrics")
    summary={"config_sha256":result["model_sha256"],"audit_sha256":digest_file(OUT/"result.json"),
             "photos":len(source),"located":len(rows),"mae":float(np.mean(errors)),"band_coverage":coverage,
             "source":"https://huggingface.co/datasets/issai/Food_Portion_Benchmark"}
    supplement_directory = ROOT/"runs/chinese_portion_study_v2/foodmass_three_domain"
    manifest = supplement_directory/"external_manifest.json"
    plate = supplement_directory/"baselines/plate.json"
    if manifest.is_file() and plate.is_file():
        out=read(plate)
        original=read(manifest)["photos"]
        predicted=out["predictions"]
        if (out["protocol"]["plate_config"]!=result["model_sha256"] or
                out["protocol"]["source"]!=digest_file(manifest) or
                set(predicted)!={r["photo"] for r in original}):
            raise ValueError("Official FPB sample does not match the current release")
        valid=[r for r in original if predicted[r["photo"]] is not None]
        if not valid:
            raise ValueError("No official FPB photo has an estimated weight")
        summary["official_fpb_sample"] = {
            "photos":len(original),"located":len(valid),
            "mae":float(np.mean([abs(r["actual"]-predicted[r["photo"]]) for r in valid])),
            "median_actual":float(np.median([r["actual"] for r in original])),
            "sha256":digest_file(plate),
        }
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile("w",encoding="utf-8",dir=directory,delete=False) as file:
        json.dump(summary,file,indent=2,allow_nan=False)
        file.write("\n")
    Path(file.name).replace(directory/"external_validation.json")
    print(json.dumps(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","evaluate","export"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    {"plan":plan,"evaluate":evaluate,"export":export}[args.stage]()
