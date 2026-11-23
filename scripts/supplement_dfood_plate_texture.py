"""Check higher-resolution food texture with a second, less restrictive foreground mask."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json

import cv2
import numpy as np
from PIL import Image, ImageOps

from audit_dfood_plate_reuse import FEATURES, OUT, RAW, digest, read, save, save_json
from audit_dfood_rice_visual_duplicates import candidates


DEST = OUT/"higher_resolution"


def extract(name):
    target=DEST/"features"/(name+".npz")
    if target.exists():
        return
    source=RAW/"photos"/(name+".png")
    with np.load(FEATURES/(name+".npz")) as payload:
        box=payload["plate"]
        if digest(source.read_bytes())!=str(payload["source_sha"]):
            raise ValueError("Changed source image")
    if len(box)!=4:
        raise ValueError("A locatable source lost its plate")
    with Image.open(source) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB")
    l,t,r,b=box*[rgb.width,rgb.height,rgb.width,rgb.height]
    rgb=rgb.crop((int(np.floor(l)),int(np.floor(t)),int(np.ceil(r)),int(np.ceil(b))))
    rgb.thumbnail((700,700),Image.Resampling.LANCZOS)
    img=np.asarray(rgb)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    yy,xx=np.ogrid[:h,:w]
    ellipse=((xx-(w-1)/2)/(.455*w))**2+((yy-(h-1)/2)/(.455*h))**2<=1
    internal=cv2.distanceTransform(np.pad(ellipse.astype("uint8"),1),cv2.DIST_L2,5)[1:-1,1:-1]
    masked=np.where(ellipse,gray,128).astype("uint8")
    sift=cv2.SIFT_create(nfeatures=850,contrastThreshold=.018)
    kp,d=sift.detectAndCompute(masked,(internal>=6).astype("uint8"))
    core=[i for i,p in enumerate(kp) if internal[round(p.pt[1]),round(p.pt[0])]>=max(6.,1.4*p.size)]
    xy=np.array([kp[i].pt for i in core],dtype="float32").reshape(-1,2)
    desc=d[core].astype("uint8") if core else np.empty((0,128),np.uint8)
    np.savez(target,xy=xy,descriptor=desc,area=int(ellipse.sum()),gray=gray)


@lru_cache(maxsize=55)
def gray(name):
    with np.load(DEST/"features"/(name+".npz")) as f:
        return f["gray"]


def photometric(hit):
    a,b=(gray(name) for name in hit["ids"])
    H=hit.pop("_mapping")
    points=hit.pop("_dest_points")
    warped=cv2.warpPerspective(a,H,(b.shape[1],b.shape[0]))
    corr=[]
    for x,y in set(map(tuple,np.rint(points).astype(int))):
        if not (8<=x<b.shape[1]-8 and 8<=y<b.shape[0]-8):
            continue
        a1=warped[y-7:y+8,x-7:x+8].astype("float32").ravel()
        b1=b[y-7:y+8,x-7:x+8].astype("float32").ravel()
        a1-=a1.mean();b1-=b1.mean()
        d=np.linalg.norm(a1)*np.linalg.norm(b1)
        if d: corr.append(float(a1@b1/d))
    hit["median_patch_correlation"]=round(float(np.median(corr)),4) if corr else 0.
    hit["patches_above_0.65"]=sum(c>=.65 for c in corr)
    hit.pop("instance_pair_support")
    return hit


def run(stage,workers):
    source=read(OUT/"source.json")
    DEST.mkdir(exist_ok=True)
    (DEST/"features").mkdir(exist_ok=True)
    plan={
        "data_selection":"Before inspecting updated model scores, add a 700px dishware-interior SIFT audit to all released-model representatives and both global nearest-neighbour lists. All threshold-qualified links become quarantines, never a food identity claim. Existing 480px complete all-pairs and human decisions stay intact.",
        "measurement":"SIFT on the whole inset plate interior instead of color/variance-gated pixels. Symmetric ratio .77; 3px RANSAC, >=6 distinct spatial positions, hull >=0.0075 of ROI. Count only if median aligned patch correlation >=.60 and >=5 patches independently >=.65. No menu, source weight or model output used.",
        "stages":["global","allocated"],"source_index_sha256":digest((OUT/"source.json").read_bytes()),
        "original_protocol_sha256":digest((OUT/"protocol.json").read_bytes()),
    }
    plan_path=DEST/"protocol.json"
    if not plan_path.exists(): save_json(plan_path,plan)
    if read(plan_path)!=plan:raise ValueError("Supplementary protocol changed")
    if stage=="prepare":
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(extract,source["valid"]): pass
        return
    pairs=[tuple(line.split("\t")) for line in (OUT/(stage+"_pairs.tsv")).read_text().splitlines()]
    already=set()
    for name in ("global","allocated"):
        for line in (OUT/(name+"_hits.jsonl")).read_text().splitlines():
            r=json.loads(line)
            if r["median_patch_correlation"]>=.60 and r["patches_above_0.65"]>=5:
                already.add(tuple(r["ids"]))
    # Positive challenge links are rescored to measure additional detector coverage.
    controls=set(map(tuple,source["preverified_fragment_pairs"]))
    pairs=[pair for pair in pairs if pair in controls or pair not in already]
    parts=DEST/(stage+"_parts");parts.mkdir(exist_ok=True)
    names={k for pair in pairs for k in pair}
    feats={}
    for n in names:
        with np.load(DEST/"features"/(n+".npz")) as f:
            xy=f["xy"]
            feats[n]=(xy,f["descriptor"].astype("float32"),np.ones(len(xy),np.int32),int(f["area"]))
    def match(pair):
        hit=candidates(pair,feats,with_geometry=True)
        return photometric(hit) if hit else None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(pairs),2000):
            path=parts/(str(start)+".jsonl")
            if not path.exists():
                rows=[r for r in pool.map(match,pairs[start:start+2000]) if r is not None]
                save(path,"".join(json.dumps(r)+"\n" for r in rows).encode())
            if start%20000==0: print(stage,start,"/",len(pairs),flush=True)
    out=b"".join((parts/(str(i)+".jsonl")).read_bytes() for i in range(0,len(pairs),2000))
    save(DEST/(stage+"_hits.jsonl"),out)
    save_json(DEST/(stage+"_coverage.json"),{"pairs_checked":len(pairs),"hit_file_sha256":digest(out)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","allocated","global"))
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    cv2.setNumThreads(1)
    run(args.stage,args.workers)
