"""Verify tentative matches using only aligned patches inside food regions on both images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json

import cv2
import numpy as np

from audit_dfood_plate_reuse import OUT, digest, read, save, save_json
from audit_dfood_rice_visual_duplicates import candidates

DEST=OUT/"foreground_only"


def plan():
    DEST.mkdir(exist_ok=True)
    spec={
        "reason":"Random inspection of provisional global links revealed metal-scale texture and scale screens inside some single-food dishware proposals. Those candidate relations alone cannot establish a shared food. Correct the acceptance stage before fitting the corrected model or inspecting any corrected scores.",
        "inputs":"Use all candidate homographies from the completed 480px all-pairs and 700px supplementary scans, including initial candidates below photometric thresholds. On both images require official source food masks when available, otherwise only conservative warm/green interior texture within the dishware interior. Single-food models are never used as allocation training records.",
        "food_link":"Inverse-warp distinct destination inlier positions onto the source. Require both centers and at least 75% of their 11x11 comparison pixels to lie in each image's separately generated food-interior mask. Ignore every other pixel, including scale, rim and digits. Require at least 5 spatially distinct eligible food positions with food-only patch correlation >=.65, median correlation of eligible food patches >=.75, and hull covering >=0.3% of the food mask on each side. Count 8+ sites with median >=.8 separately; other accepted candidates are conservative exclusions. Dark or achromatic foods may be missed where no source mask exists.",
        "manual":"All original 136 direct model-representative candidates were viewed by a reviewer looking at actual food patterns; 109 confirmed food correspondences, 26 plausible and quarantined, one distinct rejected. Keep previous explicit true rice-mask matches. All other direct or indirect edges require the foreground-only rematch above. Same food type, same plate or same scale alone is insufficient.",
        "roles":"Same priority, connected components, pre-frozen model recipe and thresholds as initial overlap protocol. No weight label or predicted error participates. Retain the broader scale-sensitive component audit as an over-conservative exclusion sensitivity only.",
        "initial_protocol_sha256":digest((OUT/"protocol.json").read_bytes()),
    }
    path=DEST/"protocol.json"
    if path.exists() and read(path)!=spec:raise ValueError("Foreground-only rules changed")
    save_json(path,spec)


@lru_cache(maxsize=110)
def scene(name,px):
    base=OUT/"features" if px==480 else OUT/"higher_resolution/features"
    with np.load(base/(name+".npz")) as f:
        xy=f["xy"]; gray=f["gray"]
        geom=(xy,f["descriptor"].astype("float32"),np.ones(len(xy),np.int32),int(f["area"]))
    with np.load(DEST/"food_masks"/(name+".npz")) as f:
        mask=f["m"+str(px)].astype(bool)
    if mask.shape!=gray.shape:
        raise ValueError("Foreground mask is not aligned with the scored crop")
    return geom,gray,mask


def rematch(pair,px):
    a,b=pair
    d1,im1,food1=scene(a,px)
    d2,im2,food2=scene(b,px)
    if not food1.any() or not food2.any():return None
    hit=candidates(pair,{a:d1,b:d2},with_geometry=True)
    if not hit:return None
    h=hit["_mapping"];points=hit["_dest_points"]
    try:
        inverse=np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return None
    src=cv2.perspectiveTransform(points.reshape(-1,1,2),inverse).reshape(-1,2)
    # A source patch is projected into destination coordinates. Only jointly valid
    # FOOD pixels enter any intensity or area comparison.
    projected=cv2.warpPerspective(im1,h,(im2.shape[1],im2.shape[0]))
    projected_food=cv2.warpPerspective(food1.astype("uint8"),h,(im2.shape[1],im2.shape[0]),flags=cv2.INTER_NEAREST)
    seen=set();s_points=[];d_points=[];scores=[]
    for (xs,ys),(xd,yd) in zip(src,points,strict=True):
        if not np.isfinite((xs,ys,xd,yd)).all():continue
        x,y=int(round(float(xd))),int(round(float(yd)))
        sx,sy=int(round(float(xs))),int(round(float(ys)))
        if not (5<=x<im2.shape[1]-5 and 5<=y<im2.shape[0]-5 and 0<=sx<food1.shape[1] and 0<=sy<food1.shape[0]):
            continue
        if not food1[sy,sx] or not food2[y,x]:continue
        key=(round(sx/3),round(sy/3),round(x/3),round(y/3))
        if key in seen:continue
        seen.add(key)
        patch=np.s_[y-5:y+6,x-5:x+6]
        valid=food2[patch] & projected_food[patch].astype(bool)
        if valid.sum()<91:continue
        ref=im2[patch][valid].astype("float32");got=projected[patch][valid].astype("float32")
        ref-=ref.mean();got-=got.mean()
        denom=np.linalg.norm(got)*np.linalg.norm(ref)
        if denom<=0:continue
        correlation=float(ref@got/denom)
        scores.append(correlation)
        if correlation>=.65:
            s_points.append((xs,ys));d_points.append((xd,yd))
    def independent(points):
        return len({(round(float(x)/3),round(float(y)/3)) for x,y in points})
    distinct=min(independent(s_points),independent(d_points))
    if distinct<5 or np.median(scores)<.75:return None
    def extent(points,area):
        return cv2.contourArea(cv2.convexHull(np.array(points,np.float32)))/area
    hull=min(extent(s_points,int(food1.sum())),extent(d_points,int(food2.sum())))
    if hull<.003:return None
    return {"ids":list(pair),"resolution":px,"eligible_patches":len(scores),"distinct_food_matches":distinct,
            "median_food_correlation":round(float(np.median(scores)),4),"min_food_hull":round(hull,5),
            "strong":bool(distinct>=8 and np.median(scores)>=.80)}


def run(px,workers):
    base=OUT if px==480 else OUT/"higher_resolution"
    stages=("allocated","global","remainder") if px==480 else ("allocated","global")
    paths=[base/(stage+"_hits.jsonl") for stage in stages]
    pairs=sorted({tuple(json.loads(line)["ids"]) for f in paths for line in f.read_text().splitlines()})
    parts=DEST/(str(px)+"_parts");parts.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(pairs),600):
            part=parts/(str(start)+".jsonl")
            if not part.exists():
                kept=[row for row in pool.map(lambda pair:rematch(pair,px),pairs[start:start+600]) if row is not None]
                save(part,"".join(json.dumps(r)+"\n" for r in kept).encode())
            if start%6000==0: print(px,start,"/",len(pairs),flush=True)
    data=b"".join((parts/(str(i)+".jsonl")).read_bytes() for i in range(0,len(pairs),600))
    save(DEST/(str(px)+"_food_hits.jsonl"),data)
    save_json(DEST/(str(px)+"_coverage.json"),{
        "input_pairs":len(pairs),"retained":len(data.splitlines()),"matched_file_sha256":digest(data),
        "input_hit_file_sha256":{p.name:digest(p.read_bytes()) for p in paths},
        "food_mask_protocol_sha256":digest((DEST/"protocol.json").read_bytes()),
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","480","700"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args();cv2.setNumThreads(1)
    plan()
    if args.stage!="plan":run(int(args.stage),args.workers)
