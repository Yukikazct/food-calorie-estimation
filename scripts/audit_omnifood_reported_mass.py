"""Audit OmniFood8K source dependence and compare fixed models with its published weight field."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
from zlib import crc32

import numpy as np
from PIL import Image
import torch
from transformers import ChineseCLIPModel, Dinov2Model

from foodcal.chinese_portions import PlateLocator, encoder_tokens, plate_box, plate_image
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_chinese_portions import excel_rows
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json
from prepare_multidomain_mass import BASELINE, CLIP, DINO, LOCATOR, OUT, check_protocol, read, rgb_and_hash
from prepare_omnifood_source_audit import RAW, RUN, directory, extract
from study_multidomain_mass import predict, prior_head, representations, selected_model
from train_chinese_portion_menu import error_stats


DEST=OUT/"omnifood_weight_field"
SOURCE=RUN/"sources.json"
PHOTOS=RAW/"camera0_research_v1"
INGREDIENTS=("G","M","S","Y","AE","AK","AQ","AW")
WEIGHTS=("H","N","T","Z","AF","AL","AR","AX")
SEED="omnifood-author-test-weight-v1:"
ROUNDING=Decimal("0.001")


def signature(entries):
    return sorted((key,str(q.normalize())) for key,q in entries)


def splits():
    result={}
    for role in ("train","test"):
        rows={}
        for line in (RAW/f"{role}_new333.txt").read_text().splitlines():
            cols=line.split()
            if len(cols)!=6 or int(cols[0]) in rows:
                raise ValueError("Invalid published split ID/target list")
            number=int(cols[0])
            rows[number]=tuple(map(Decimal,cols[1:]))
        result[role]=rows
    if set(result["train"]) & set(result["test"]) or tuple(map(len,result.values()))!=(5668,2368):
        raise ValueError("Published split counts or unique IDs changed")
    return result


def protocol():
    return {"receipts_sha256":digest_file(SOURCE),"source_download_code":digest_file(Path(__file__).with_name("prepare_omnifood_source_audit.py")),
            "implementation_sha256":digest_file(Path(__file__)),"selected_model":digest_file(OUT/"selection.json"),
            "calibration":digest_file(OUT/"calibration.json"),"camera":"camera_0.jpg only; same fixed view index for every selected scene",
            "selection":"Official test only, one row per sorted reference dish set, no exact matching class-and-weight tuple in official train. "
             "Require split label == workbook Total Weight, all component IDs named, all component weights present, and component sum within 0.001 g. "
             "Select up to 6 scenes from each nonempty component-count x reported-weight stratum (<=150, <=300, >300), ranked by fixed SHA256 seed. "
             "No model predictions or download availability before selection. Never replace missing scenes.",
            "scope":"Estimates compared only with the published weight field for mixed-dish scenes. Primary-source paper explicitly documents weighing raw "
             "ingredients and capturing the cooked food from six viewpoints. It does not independently confirm direct cooked-plate weighing for these rows. "
             "This check does not train, calibrate or select any model, and it is not a release comparison. "
             "The matching prior single-plate model may locate one dish on a mixed-dish frame and therefore cannot be interpreted as a whole-scene scale measurement.",
            "statistics":"Descriptive only; reference-dish co-occurrence can link many scenes even after exact or near-duplicate exclusion. "
             "No intervals assuming capture-group independence. Compute MAE of fixed pooled candidate, prior DFood head and Nutrition5k whole-frame estimator "
             "on the same automatically located images and last estimator on all usable images. No official OmniFood8K model in this comparison.",
            "seed":SEED}


def archive_audit(index, roles):
    groups=defaultdict(list)
    for name,entry in index.items():
        match=re.fullmatch(r"0-OminiFood8k/8036/(\d+)/camera_[0-5]\.jpg",name)
        if match:
            groups[int(match[1])].append(entry)
    scene_ids=set(roles["train"])|set(roles["test"])
    seen=defaultdict(set)
    for role,ids in roles.items():
        for number in ids:
            if len(groups[number])!=6:
                raise ValueError("An official scene lacks its six distinct capture files")
            for entry in groups[number]:
                seen[(entry.CRC,entry.file_size)].add(role)
    return {"archive_scene_count":len(groups),"author_split_scene_count":len(scene_ids),
            "archive_ids_excluded_by_author":sorted(set(groups)-scene_ids),
            "paired_crc32_size_cross_split_matches":sum(len(r)>1 for r in seen.values())}


def recipe_components(rows, known):
    parent={key:key for key in known}
    def head(key):
        while parent[key]!=key:
            key=parent[key]
        return key
    for row in rows:
        codes=[k for k,_ in row["components"] if k in parent]
        if codes:
            link=head(codes[0])
            for key in codes[1:]:
                parent[head(key)]=link
    counts=Counter(head(code) for code in known)
    return sorted(counts.values(),reverse=True)


def freeze():
    selected_model()
    DEST.mkdir(exist_ok=True)
    if (DEST/"protocol.json").exists():
        raise FileExistsError("This published-field comparison is already frozen")
    for receipt in read(SOURCE)["files"]:
        if digest_file(ROOT/receipt["path"])!=receipt["sha256"]:
            raise ValueError("Source metadata receipt differs")
    _, index, _ = directory()
    roles=splits()
    register=archive_audit(index,roles)
    workbook=(RAW/"8k-result.xlsx").read_bytes()
    examples=list(excel_rows(workbook,sheet=1))
    references=list(excel_rows(workbook,sheet=2))
    if examples[0].get("B")!="Total Weight" or references[0].get("E")!="Total Weight":
        raise ValueError("Published weight fields changed")
    source={int(r["A"]):r for r in examples[1:] if r.get("A","").isdigit()}
    names={r["B"]:r["C"] for r in references[1:]}
    base={int(r["A"]):r for r in references[1:] if r.get("A","").isdigit()}
    if len(base)!=141 or not set(base)<=set(roles["train"]):
        raise ValueError("Source recipe partition differs")
    for number,row in base.items():
        if Decimal(row["E"])!=Decimal(source[number]["B"]):
            raise ValueError("Named recipe's tabs disagree in total weight")
    prepared={}
    for role,masses in roles.items():
        records=[]
        for number,target in masses.items():
            row=source[number]
            grams=Decimal(row["B"])
            if abs(target[0]-grams)>ROUNDING:
                raise ValueError("Split target disagrees with workbook")
            if number in base:
                continue
            components=[(row[label],Decimal(row[mass]) if mass in row else None)
                        for label,mass in zip(INGREDIENTS,WEIGHTS,strict=True) if label in row]
            complete=all(g is not None for _,g in components)
            coherent=complete and abs(sum(g for _,g in components)-grams)<=ROUNDING
            records.append({"id":number,"role":role,"actual":float(grams),"components":components,
                            "known":all(key in names for key,_ in components),"complete":complete,"coherent":coherent})
        prepared[role]=records
    counts={role:dict(Counter(len(r["components"]) for r in rows)) for role,rows in prepared.items()}
    refs={role:{key for r in rows for key,_ in r["components"]} for role,rows in prepared.items()}
    signatures={role:{tuple(signature(row["components"])) for row in rows if row["complete"]}
                for role,rows in prepared.items()}
    ref_graph=recipe_components(prepared["train"]+prepared["test"],refs["train"]|refs["test"])
    audit={**register,"named_base_recipes":{"train":len(base),"test":0},"nonbase_scene_counts_by_component_count":counts,
           "test_reference_ids":len(refs["test"]),"test_reference_ids_seen_in_train":len(refs["test"]&refs["train"]),
           "all_reference_component_graph_group_sizes":ref_graph,
           "exact_dish_and_mass_signatures_shared":len(signatures["train"] & signatures["test"]),
           "test_rows_with_partial_component_weights":sum(not r["complete"] for r in prepared["test"]),
           "test_rows_where_weight_sum_disagrees":sum(not r["coherent"] for r in prepared["test"]),
           "base_weight_less_than_listed_ingredient_sum":sum(Decimal(source[i]["B"])<sum(Decimal(source[i][w]) for w in WEIGHTS if w in source[i]) for i in base),
           "unknown_test_reference_ids":sorted(refs["test"]-set(names))}
    stratified=defaultdict(list)
    exclude=Counter()
    for r in prepared["test"]:
        if not r["known"] or not r["coherent"]:
            exclude["unresolved_or_inconsistent_components"]+=1
        elif tuple(signature(r["components"])) in signatures["train"]:
            exclude["matching_train_signature"]+=1
        else:
            kg=r["actual"]
            band=0 if kg<=150 else 1 if kg<=300 else 2
            stratified[len(r["components"]),band].append(r)
    sample=[]
    used=set()
    for (num,band),rows in sorted(stratified.items()):
        chosen=0
        for r in sorted(rows,key=lambda row:sha256((SEED+str(row["id"])).encode()).hexdigest()):
            codes=tuple(sorted(key for key,_ in r["components"]))
            if codes in used:
                continue
            used.add(codes)
            view=f"0-OminiFood8k/8036/{r['id']}/camera_0.jpg"
            sample.append({"id":r["id"],"key":str(r["id"]),"actual":r["actual"],"num_components":num,
                           "weight_stratum":band,"member":view,"components":signature(r["components"]),
                           "archive_member_bytes":index[view].file_size,"archive_crc32":index[view].CRC})
            chosen+=1
            if chosen==6:
                break
    for record in sample:
        if record["id"] not in roles["test"]:
            raise ValueError("A development item entered this readout")
    write_json(DEST/"source_audit.json",audit)
    write_json(DEST/"selection.json",sample)
    write_json(DEST/"protocol.json",{**protocol(),"audit_sha256":digest_file(DEST/"source_audit.json"),
               "selection_sha256":digest_file(DEST/"selection.json"),"excluded_before_sampling":dict(exclude)})
    print("FROZEN",len(sample),"Official mixed-dish scenes.",audit,flush=True)


def verify_protocol():
    locked=read(DEST/"protocol.json")
    if (any(locked[k]!=v for k,v in protocol().items())
            or digest_file(DEST/"selection.json")!=locked["selection_sha256"]
            or digest_file(DEST/"source_audit.json")!=locked["audit_sha256"]):
        raise ValueError("The fixed published weight cohort changed")


def get_images():
    verify_protocol()
    PHOTOS.mkdir(exist_ok=True)
    data,index,end=directory()
    def download(row):
        where=PHOTOS/(str(row["id"])+".jpg")
        try:
            if not where.is_file():
                extract(row["member"],where,data,index,end)
            raw=where.read_bytes()
            if len(raw)!=row["archive_member_bytes"] or crc32(raw)!=row["archive_crc32"]:
                raise ValueError("Archive member CRC differs")
            with Image.open(where) as jpg:
                jpg.verify()
            return {**row,"path":str(where.relative_to(ROOT)),"sha256":sha256(raw).hexdigest()}
        except (OSError,RuntimeError) as exc:
            return {**row,"unavailable":type(exc).__name__}
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(download,read(DEST/"selection.json")))
    write_json(DEST/"available.json",records)
    print("AVAILABLE",sum("path" in r for r in records),"/",len(records),flush=True)


def eligible_images():
    source=check_protocol()
    exact={r["sha256"] for r in source}
    fingerprints=np.asarray([difference_hash(rgb_and_hash(r)) for r in source],dtype=np.uint64)
    usable,excluded=[],[]
    for row in read(DEST/"available.json"):
        if "path" not in row:
            continue
        image=rgb_and_hash(row)
        key=np.uint64(difference_hash(image))
        if row["sha256"] in exact or np.any(np.bitwise_count(fingerprints^key)<=5):
            excluded.append(row["id"])
            continue
        exact.add(row["sha256"])
        fingerprints=np.append(fingerprints,key)
        usable.append(row)
    return usable,excluded


def evaluate(device):
    verify_protocol()
    recipe=selected_model()
    if (DEST/"result.json").exists():
        raise FileExistsError("This comparison was already evaluated")
    rows,overlap=eligible_images()
    detector=PlateLocator(model_dir=LOCATOR,device=device)
    visual={"clip":ChineseCLIPModel.from_pretrained(CLIP,local_files_only=True).eval().to(device),
            "dino":Dinov2Model.from_pretrained(DINO,local_files_only=True).eval().to(device)}
    whole,_=load_mass_checkpoint(BASELINE,device=device)
    head=prior_head()
    transform=mass_transform()
    bins=defaultdict(list)
    matched=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            images=[rgb_and_hash(r) for r in batch]
            estimates=whole(torch.stack([transform(img) for img in images]).to(device)).cpu().tolist()
            crops=[]
            for r,image,mass in zip(batch,images,estimates,strict=True):
                r["whole"]=float(mass)
                box=plate_box(image,detector)
                r["located"]=box is not None
                if r["located"]:
                    matched.append(r)
                    crops.append(plate_image(image,box))
            if crops:
                for name,mdl in visual.items():
                    bins[name].append(encoder_tokens(mdl,crops,name).cpu().half().float().numpy())
        if matched:
            embs={name:np.concatenate(arrays) for name,arrays in bins.items()}
            prior=head(torch.from_numpy(embs["clip"]))[0].numpy()
            candidate=predict({"x":representations(embs["dino"],embs["clip"]),"prior":prior},recipe,"all")
        else:
            prior=candidate=np.array([])
    radius=read(OUT/"calibration.json")["radius"]
    for row,M,N in zip(matched,prior,candidate,strict=True):
        row["prior"]=float(M)
        row["candidate"]=float(N)
        row["inside_existing_range"]=bool(abs(row["actual"]-N)<=radius*np.sqrt(N))
    def metrics(data,name):
        scored=error_stats(np.array([r["actual"] for r in data]),np.array([r[name] for r in data]),
                           np.array([r["id"] for r in data]))
        return {k:v for k,v in scored.items() if k not in {"patients","patient_mae"}} if scored else None
    availability=len(read(DEST/"available.json"))
    results={"selected":availability,"available":len(rows)+len(overlap),"usable_after_overlap":len(rows),
             "location_count":len(matched),"overlap_ids":overlap,
             "whole_all":metrics(rows,"whole"),"whole_paired":metrics(matched,"whole"),
             "old_crop_paired":metrics(matched,"prior"),"new_crop_paired":metrics(matched,"candidate"),
             "pooled_frozen_range_hits":sum(r["inside_existing_range"] for r in matched),
             "records":rows,"protocol_sha256":digest_file(DEST/"protocol.json")}
    write_json(DEST/"result.json",results)
    print("LOCATED",len(matched),"/",len(rows),"PUBLISHED-FIELD DESCRIPTIVE MAE",
          {k:results[k]["mae"] if results[k] else None for k in ("whole_all","whole_paired","old_crop_paired","new_crop_paired")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","download","evaluate"))
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage=="evaluate":
        evaluate(args.device)
    else:
        {"freeze":freeze,"download":get_images}[args.stage]()
