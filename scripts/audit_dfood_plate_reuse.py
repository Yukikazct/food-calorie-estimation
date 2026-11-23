"""Audit all allocated meal pairs and visual neighbours for repeated food portions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from audit_dfood_rice_visual_duplicates import candidates
from fetch_dfood_portion_images import RAW, ROOT, save
from prepare_dfood_weighed_masks import CLEAN, digest, read
from study_weighed_meal_allocation import meal_rows


OUT = ROOT / "runs/dfood_plate_fragment_audit_v1"
FEATURES = ROOT / "runs/chinese_portion_study_v1/features"


def save_json(path, value):
    save(path, (json.dumps(value, indent=2) + "\n").encode())


def rgb_and_mask(photo):
    source = RAW / "photos" / (photo+".png")
    with np.load(FEATURES / (photo+".npz")) as old:
        box = old["plate"]
        image_sha = str(old["source_sha"])
    if digest(source.read_bytes()) != image_sha:
        raise ValueError("Photo digest differs from cached dishware locator")
    if len(box) != 4:
        return None
    with Image.open(source) as img:
        original = ImageOps.exif_transpose(img).convert("RGB")
    l,t,r,b = box * np.array([original.width, original.height, original.width, original.height])
    crop = original.crop((int(np.floor(l)), int(np.floor(t)), int(np.ceil(r)), int(np.ceil(b))))
    crop.thumbnail((480,480), Image.Resampling.LANCZOS)
    rgb = np.array(crop)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height,width = gray.shape
    yy,xx = np.ogrid[:height,:width]
    ellipse = ((xx-(width-1)/2)/(.455*width))**2 + ((yy-(height-1)/2)/(.455*height))**2 <= 1
    # Retain chromatic or textured interior. This excludes the scale, rim and plain dishware.
    f = gray.astype("float32")
    avg = cv2.blur(f,(13,13))
    variance = np.maximum(0, cv2.blur(f*f,(13,13)) - avg*avg)
    food = ellipse & ((hsv[:,:,1] >= 36) | (variance > 105))
    return rgb, gray, food


def cached(photo):
    path = OUT / "features" / (photo+".npz")
    if not path.exists():
        cropped = rgb_and_mask(photo)
        if cropped is None:
            return None
        rgb, gray, food = cropped
        neutral = np.where(food, gray, 128).astype(np.uint8)
        inside = cv2.distanceTransform(np.pad(food.astype("uint8"),1),cv2.DIST_L2,5)[1:-1,1:-1]
        sift = cv2.SIFT_create(nfeatures=510,contrastThreshold=.025)
        points,d = sift.detectAndCompute(neutral, (inside>=3).astype("uint8"))
        keep = [i for i,p in enumerate(points) if inside[round(p.pt[1]),round(p.pt[0])] >= max(3.,1.15*p.size)]
        xy = np.array([points[i].pt for i in keep],dtype="float32").reshape(-1,2)
        descriptor = d[keep].astype("uint8") if keep else np.empty((0,128),dtype=np.uint8)
        np.savez(path, xy=xy, descriptor=descriptor, gray=gray, area=int(food.sum()))
    return path


def global_neighbors(names, k=36):
    result=set()
    for encoder in ("dino", "clip"):
        vectors,valid=[],[]
        for name in names:
            file = FEATURES / (name+".npz")
            if not file.exists():
                continue
            with np.load(file) as payload:
                if len(payload["plate"]) != 4 or encoder not in payload:
                    continue
                tokens=payload[encoder].astype("float32")
            # Include a secondary pooled patch view; two independent encoders nominate peers.
            scores=[tokens[0], tokens[1:].mean(axis=0)]
            vectors.append(np.concatenate([s/max(np.linalg.norm(s),1.e-12) for s in scores]))
            valid.append(name)
        arr=np.stack(vectors)
        for first in range(0,len(valid),128):
            sims=arr[first:first+128] @ arr.T
            ranks=np.argpartition(-sims,k+1,axis=1)[:,:k+1]
            for i, row in enumerate(ranks):
                a=valid[first+i]
                for j in row:
                    b=valid[j]
                    if a!=b:result.add(tuple(sorted((a,b))))
    return result


def preparation():
    selected = {r["id"]:role for role in ("train","development","calibration","held_out") for r in meal_rows(role)[0]}
    names = sorted(r["id"] for r in read(CLEAN))
    valid, uncovered = [], []
    for photo in names:
        if (RAW/"photos"/(photo+".png")).exists() and (FEATURES/(photo+".npz")).exists() and cached(photo):
            valid.append(photo)
        else:
            uncovered.append(photo)
    if set(selected)-set(valid):
        raise ValueError("Allocated image lacks plate or verified source")
    full_pairs = sorted(global_neighbors(valid))
    allocated = sorted(combinations(sorted(selected),2))
    rice=ROOT/"runs/dfood_weighed_masks_v1"
    rice_ids={r["id"]:r["nutr"] for line in (rice/"frozen/accepted.jsonl").read_text().splitlines() if (r:=json.loads(line))}
    rice_pairs={tuple(sorted((rice_ids[a],rice_ids[b]))) for a,b in read(rice/"visual_identity/visually_reviewed_pairs.json")["reused_food_fragment"]}
    global_pairs = sorted((set(full_pairs) | rice_pairs)-set(allocated))
    save_json(OUT/"source.json", {
        "whole_corpus":len(names),"valid":valid,"missing":uncovered,"allocated":selected,
        "planned_global_pairs":len(global_pairs), "planned_exhaustive_allocation_pairs":len(allocated),
        "preverified_fragment_pairs":sorted(rice_pairs),
        "source_photos_sha256":digest(CLEAN.read_bytes()), "script_sha256":digest(Path(__file__).read_bytes()),
        "policy":"All pairs of 814 originally selected representative mixed meals. Also top 36 whole-plate DINO/CLIP neighbours per valid photo, over all source photos; add previously confirmed source-fragment pairs. Features limited to interior dishware and chromatic or textured regions. No dish weights or predictions used. Unavailable photographs are never promoted into modeling cohorts.",
    })
    for tag,pairs in (("allocated", allocated),("global",global_pairs)):
        save(OUT/(tag+"_pairs.tsv"),"".join(a+"\t"+b+"\n" for a,b in pairs).encode())
    print(len(valid),"locatable photos,",len(allocated),"allocated and",len(global_pairs),"additional global pairs",flush=True)


@lru_cache(maxsize=60)
def grayscale(name):
    with np.load(OUT/"features"/(name+".npz")) as f:
        return f["gray"]


def refit_quality(hit):
    transform = hit.pop("_mapping")
    dst_points = hit.pop("_dest_points")
    a,b = (grayscale(k) for k in hit["ids"])
    warped = cv2.warpPerspective(a, transform, (b.shape[1],b.shape[0]),flags=cv2.INTER_LINEAR)
    sample = sorted(set(map(tuple,np.rint(dst_points).astype(int))))
    correlations=[]
    for x,y in sample:
        if 7<=x<b.shape[1]-7 and 7<=y<b.shape[0]-7:
            cur=warped[y-7:y+8,x-7:x+8].astype("float32").ravel()
            ref=b[y-7:y+8,x-7:x+8].astype("float32").ravel()
            cur-=cur.mean(); ref-=ref.mean()
            denominator=np.linalg.norm(cur)*np.linalg.norm(ref)
            if denominator>0:
                correlations.append(float(cur@ref/denominator))
    hit["median_patch_correlation"] = round(float(np.median(correlations)),4) if correlations else 0.
    hit["patches_above_0.65"] = sum(v>=.65 for v in correlations)
    del hit["instance_pair_support"]
    return hit


def scan(stage, workers):
    pairs=[tuple(line.split("\t")) for line in (OUT/(stage+"_pairs.tsv")).read_text().splitlines()]
    names=sorted({k for pair in pairs for k in pair})
    features={}
    for k in names:
        with np.load(OUT/"features"/(k+".npz")) as f:
            xy=f["xy"]
            features[k]=(xy, f["descriptor"].astype("float32"), np.ones(len(xy),np.int32),int(f["area"]))
    def process(pair):
        hit=candidates(pair,features,with_geometry=True)
        return refit_quality(hit) if hit is not None else None
    found=0
    target=OUT/(stage+"_hits.jsonl")
    # Block-level receipts allow interrupted scans to resume without rescoring completed pairs.
    parts=OUT/(stage+"_parts")
    parts.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(pairs),3000):
            part=parts/(str(start)+".jsonl")
            if not part.exists():
                rows=[r for r in pool.map(process,pairs[start:start+3000]) if r is not None]
                save(part,"".join(json.dumps(r)+"\n" for r in rows).encode())
            found+=len(part.read_bytes().splitlines())
            if start%30000==0: print(start,"/",len(pairs),"hits",found,flush=True)
    save(target,b"".join((parts/(str(i)+".jsonl")).read_bytes() for i in range(0,len(pairs),3000)))
    print("completed",stage,len(pairs),"candidate hits",found,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","allocated","global"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    (OUT/"features").mkdir(exist_ok=True)
    preparation() if args.stage=="prepare" else scan(args.stage,args.workers)
