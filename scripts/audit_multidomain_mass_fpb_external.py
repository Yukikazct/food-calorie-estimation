"""Compare frozen plate weights on the official FPB validation photos selected for the public benchmark."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from transformers import ChineseCLIPModel, Dinov2Model

from foodcal.chinese_portions import PlateLocator, encoder_tokens, plate_box, plate_image
from foodcal.mass import load_mass_checkpoint, mass_transform
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json
from prepare_fpb_instance_mass import source_group
from prepare_fpb_public_readout import OUT as PUBLIC, git, tree
from prepare_multidomain_mass import BASELINE, CLIP, DINO, FPB_SOURCE, LOCATOR, OUT, check_protocol, read, rgb_and_hash
from study_multidomain_mass import predict, prior_head, representations, selected_model
from train_chinese_portion_menu import error_stats


DEST=OUT/"fpb_official_external"
MANIFEST=PUBLIC/"external_manifest.json"
ROLE_SELECTION=PUBLIC/"external_selection.json"


def measurement_vector(pairs):
    return tuple(sorted((int(label),Decimal(grams)) for label,grams in pairs))


def center_fingerprint(image):
    width,height=image.size
    box=(round(width*.2),round(height*.2),round(width*.8),round(height*.8))
    return difference_hash(image.crop(box))


def photo_key(image):
    width,height=image.size
    return sha256(f"{width}x{height}:".encode()+image.tobytes()).hexdigest()


def local_fpb():
    import json
    from PIL import Image
    by_path=defaultdict(list)
    with FPB_SOURCE.open() as f:
        for line in f:
            row=json.loads(line)
            by_path[row["image_path"]].append(row)
    study_source={r["path"]:r for r in check_protocol() if r["domain"]=="fpb"}
    lookup={"group":defaultdict(set),"vector":defaultdict(set),"sha256":defaultdict(set),"pixels":defaultdict(set)}
    thumbs=[]
    used=set()
    with np.load(OUT/"all.npz",allow_pickle=False) as file:
        fit_ids=set(file["ids"].tolist())
    for path,items in by_path.items():
        first=items[0]
        row=study_source.get(path)
        if row and row["key"] in fit_ids:
            if row["role"]!="train":
                raise ValueError("The candidate uses an incorrect FPB training partition")
            used.add(row["key"])
        status="fitted" if row and row["key"] in used else ("prior_"+row["role"] if row else "local_source")
        vector=measurement_vector((record["source_class_id"],record["measured_grams_decimal"]) for record in items)
        for name,key in (("vector",vector),("group",first["coarse_group"]),("sha256",first["image_sha256"]),
                         ("pixels",first["pixel_sha256"])):
            lookup[name][key].add(status)
        if digest_file(ROOT/path)!=first["image_sha256"]:
            raise ValueError("Local FPB collection source changed")
        with Image.open(ROOT/path) as raw:
            rgb=raw.convert("RGB")
        if photo_key(rgb)!=first["pixel_sha256"]:
            raise ValueError("Local FPB RGB digest differs")
        thumbs.append((difference_hash(rgb),center_fingerprint(rgb),status))
    if used!={k for k in fit_ids if k.startswith("fpb_")}:
        raise ValueError("An FPB basis example lacks provenance")
    return lookup,thumbs,len(used),len(by_path)


def protocol():
    return {
        "source_manifest":digest_file(MANIFEST),"source_selection":digest_file(ROLE_SELECTION),
        "local_fpb_records":digest_file(FPB_SOURCE),"selected_model":digest_file(OUT/"selection.json"),
        "calibration":digest_file(OUT/"calibration.json"),"implementation":digest_file(Path(__file__)),
        "scope":"The other benchmark's official FPB validation sample. Compare one frozen pooled model, the prior DFood cropped model, and the original Nutrition5k whole-frame model on identical located images. The whole-frame model is also scored on all retained photographs. This is an additional readout with no release decision or refitting.",
        "overlap":"Check full frozen local FPB source records, including examples dropped earlier. Exclude on exact bytes, decoded RGB bytes, normalized dish/size or exact sorted class-and-grams vectors. Also exclude when both original grayscale dHash and centered 60%-wide and -high crop dHash differ by <=5. Report source roles for overlaps including whether they were used to fit the candidate.",
        "target":"Measured mass sum of all original annotated boxes in an image. Use the current automatic plate locator and ellipse preprocessing. No size metadata, true boxes, source class names, or weight labels as inputs."
    }


def freeze():
    selected_model()
    DEST.mkdir(exist_ok=True)
    if (DEST/"protocol.json").exists():
        raise FileExistsError("This comparison is already frozen")
    author=read(MANIFEST)
    selection={r["photo"]:r for r in read(ROLE_SELECTION)["photos"]}
    if author["selection_sha256"]!=digest_file(ROLE_SELECTION):
        raise ValueError("The public external cohort and its frozen selection disagree")
    local,thumbs,fitted,local_count=local_fpb()
    indexes=tree()
    kept,dropped=[],[]
    for row in author["photos"]:
        source=selection[row["photo"]]
        if any(row[k]!=v for k,v in source.items()) or row["group"]!=source_group(row["photo"]):
            raise ValueError("A verified external photo no longer matches its group")
        image=rgb_and_hash(row)
        if row["object"]["lfs_sha256"]!=row["sha256"]:
            raise ValueError("The external image bytes differ from its pinned source object")
        relative="labels/"+Path(row["label_path"]).name
        official=git("cat-file","blob",indexes[relative])
        if sha256(official).hexdigest()!=row["label_sha256"]:
            raise ValueError("Original measured FPB label changed")
        cols=[line.split() for line in official.decode("utf-8").splitlines() if line.strip()]
        weights=measurement_vector((cls,grams) for cls,_,_,_,_,grams in cols)
        if weights!=measurement_vector(s.split(":") for s in row["signature"].split(";")) or float(sum(g for _,g in weights))!=row["actual"]:
            raise ValueError("FPB measurement signature or total differs")
        overlap={}
        for name,k in (("group",row["group"]),("vector",weights),("sha256",row["sha256"]),("pixels",photo_key(image))):
            if k in local[name]:
                overlap[name]=sorted(local[name][k])
        whole,center=difference_hash(image),center_fingerprint(image)
        near={status for a,b,status in thumbs if (a^whole).bit_count()<=5 and (b^center).bit_count()<=5}
        if near:
            overlap["near_duplicate"]=sorted(near)
        if overlap:
            dropped.append({"photo":row["photo"],"group":row["group"],"overlap":overlap})
        else:
            kept.append({**row,"key":row["photo"]})
    write_json(DEST/"photos.json",kept)
    write_json(DEST/"exclusions.json",dropped)
    write_json(DEST/"protocol.json",{**protocol(),"local_fpb_fitted":fitted,"local_fpb_photos":local_count,
            "received":len(author["photos"]),"kept":len(kept),"kept_groups":len({r["group"] for r in kept}),
            "photos_sha256":digest_file(DEST/"photos.json"),"exclusions_sha256":digest_file(DEST/"exclusions.json")})
    print("FROZEN",len(kept),"of",len(author["photos"]),"photos",Counter(k for row in dropped for k in row["overlap"]),flush=True)


def evaluate(device):
    recipe=selected_model()
    evidence=read(DEST/"protocol.json")
    if any(evidence[k]!=v for k,v in protocol().items()) or digest_file(DEST/"photos.json")!=evidence["photos_sha256"]:
        raise ValueError("The official validation comparison changed")
    if (DEST/"result.json").exists():
        raise FileExistsError("This comparison was already evaluated")
    rows=read(DEST/"photos.json")
    detector=PlateLocator(model_dir=LOCATOR,device=device)
    encoders={"clip":ChineseCLIPModel.from_pretrained(CLIP,local_files_only=True).eval().to(device),
              "dino":Dinov2Model.from_pretrained(DINO,local_files_only=True).eval().to(device)}
    original,_=load_mass_checkpoint(BASELINE,device=device)
    existing_plate=prior_head()
    transform=mass_transform()
    features=defaultdict(list)
    located=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            images=[rgb_and_hash(r) for r in batch]
            whole=original(torch.stack([transform(img) for img in images]).to(device)).cpu().tolist()
            crops=[]
            for row,image,mass in zip(batch,images,whole,strict=True):
                row["whole"]=mass
                box=plate_box(image,detector)
                row["located"]=box is not None
                if row["located"]:
                    located.append(row)
                    crops.append(plate_image(image,box))
            if crops:
                for name,model in encoders.items():
                    features[name].append(encoder_tokens(model,crops,name).cpu().half().float().numpy())
        arrays={name:np.concatenate(values) for name,values in features.items()}
        prior=np.concatenate([existing_plate(x)[0].numpy() for x in torch.from_numpy(arrays["clip"]).split(128)])
    inputs={"x":representations(arrays["dino"],arrays["clip"]),"prior":prior}
    candidate=predict(inputs,recipe,"all")
    radius=read(OUT/"calibration.json")["radius"]
    y=np.array([r["actual"] for r in located])
    groups=np.array([r["group"] for r in located])
    covered=np.abs(candidate-y)<=radius*np.sqrt(candidate)
    methods={"candidate_paired":candidate,"prior_paired":prior,"whole_paired":np.array([r["whole"] for r in located])}
    metrics={name:error_stats(y,mass,groups) for name,mass in methods.items()}
    metrics["whole_all"]=error_stats(np.array([r["actual"] for r in rows]),np.array([r["whole"] for r in rows]),
                                     np.array([r["group"] for r in rows]))
    slim=[{"photo":r["photo"],"group":r["group"],"sha256":r["sha256"],"actual":r["actual"],
           "whole":float(r["whole"]),"located":r["located"]} for r in rows]
    matched={r["photo"]:i for i,r in enumerate(located)}
    for row in slim:
        if row["located"]:
            j=matched[row["photo"]]
            row.update({"candidate":float(candidate[j]),"prior":float(prior[j]),"covered":bool(covered[j])})
    write_json(DEST/"result.json",{"n":len(rows),"located":len(located),"groups":len({r["group"] for r in rows}),
                                   "coverage":float(covered.mean()),"metrics":metrics,"rows":slim,
                                   "protocol":digest_file(DEST/"protocol.json")})
    print("LOCATED",len(located),"/",len(rows),"MAE",{k:round(v["mae"],3) for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","evaluate"))
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage=="freeze":
        freeze()
    else:
        evaluate(args.device)
