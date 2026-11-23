"""Screen frozen RGB-D train/validation pairs for local food-surface reuse without mass labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from prepare_nutrition5k_mass import ROOT, write_json


BASE = ROOT / "runs/nutrition5k_rgbd_v1"
OUTPUT = BASE / "visual_identity"
METHOD = ("All cross-split pairs of the frozen cohort. Inset camera viewing region and warm/green color mask, plus "
          "an auxiliary mask for pale or dark textured areas with valid measured height. Subtract the pixelwise median "
          "fixed apparatus in both masks. SIFT descriptors must have their support inside each mask. Symmetric 0.83 "
          "two-nearest ratio, partial-affine RANSAC at 3 px. Report geometrically concordant spatial positions and "
          "aligned patch correlations. Also retrieve nearest semantic peers for every validation image using local "
          "pretrained DINOv2-small on the masked food crop. No food mass, predictions or model-selection metrics read.")


def readonly_rows():
    keys = ("dish_id", "split", "group_id", "rgb_path", "depth_path", "rgb_sha256")
    parsed = json.loads((BASE/"cohort.json").read_text())["rows"]
    return {r["dish_id"]: {k:r[k] for k in keys} for r in parsed}


def masks(rgb, raw, background, shield):
    height, width = raw.shape
    y, x = np.ogrid[:height,:width]
    roi = ((x-.58*width)/(.355*width))**2 + ((y-.5*height)/(.435*height))**2 <= 1
    if shield:
        # Camera rail occupies the thin vertical wooden strip around the upper/lower plate edges.
        # The wider first pass, including food that happened to overlap these margins, is kept separately.
        roi &= (y >= .16*height) & (y <= .79*height) & (x >= .275*width) & (x <= .89*width)
        rail = (x >= .41*width) & (x <= .73*width) & ((y < .23*height) | (y > .735*height))
        roi &= ~rail
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    h,s,v = cv2.split(hsv)
    r,g,b = [a.astype("int16") for a in cv2.split(rgb)]
    changed = abs(rgb.astype("int16")-background.astype("int16")).max(axis=2) >= 12
    chosen = roi & changed & (h < 95) & (s >= 43) & (v >= 27) & (r * 100 >= b * 96)
    # Filling very small internal color holes leaves descriptor support on the food.
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    strict = cv2.morphologyEx(chosen.astype("uint8"),cv2.MORPH_CLOSE,close)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype("float32")
    avg = cv2.blur(gray,(11,11))
    textured = cv2.blur(gray*gray,(11,11))-avg*avg > 64
    extended = roi & changed & textured & (raw >= 1600) & (raw <= 3560)
    broad = cv2.morphologyEx((chosen|extended).astype("uint8"),cv2.MORPH_CLOSE,close)
    return strict, broad


def describe(rgb, mask):
    inside = cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,5)[1:-1,1:-1]
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    neutral = np.where(mask,gray,128).astype("uint8")
    sift = cv2.SIFT_create(nfeatures=850,contrastThreshold=.018)
    points, descriptors = sift.detectAndCompute(neutral,(inside >= 3).astype("uint8"))
    keep = [i for i,k in enumerate(points) if inside[round(k.pt[1]),round(k.pt[0])] >= max(3,1.25*k.size)]
    xy = np.array([points[i].pt for i in keep],dtype="float32").reshape(-1,2)
    ds = descriptors[keep] if keep else np.empty((0,128),dtype="float32")
    return (xy,ds,gray,mask)


def consensus(pair, data):
    left,right = pair
    p,a,ga,ma = data[left]
    q,b,gb,mb = data[right]
    if min(len(p),len(q))<3:
        return None
    matcher=cv2.BFMatcher(cv2.NORM_L2SQR)
    forward = {(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(a,b,k=2) if m.distance < .83**2*n.distance}
    if len(forward) < 3:
        return None
    backward = {(m.trainIdx,m.queryIdx) for m,n in matcher.knnMatch(b,a,k=2) if m.distance < .83**2*n.distance}
    pairs = sorted(forward & backward)
    if len(pairs) < 3:
        return None
    ia,ib = np.array(pairs).T
    source, target = p[ia], q[ib]
    mat, good = cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
        ransacReprojThreshold=3.,maxIters=1000,confidence=.995,refineIters=10)
    if mat is None or not .55 < np.hypot(*mat[0,:2]) < 1.8:
        return None
    source,target = source[good.ravel().astype(bool)],target[good.ravel().astype(bool)]
    distinct = min(len(np.unique(np.rint(t/3).astype(int),axis=0)) for t in (source,target))
    if distinct < 3:
        return None
    aligned = cv2.warpAffine(ga,mat,(gb.shape[1],gb.shape[0]))
    aligned_mask = cv2.warpAffine(ma,mat,(gb.shape[1],gb.shape[0]),flags=cv2.INTER_NEAREST)
    correlations=[]
    for x,y in np.unique(np.rint(target).astype(int),axis=0):
        if not (7 <= y < gb.shape[0]-7 and 7 <= x < gb.shape[1]-7):
            continue
        window = np.s_[y-7:y+8,x-7:x+8]
        common = (aligned_mask[window] & mb[window]) != 0
        if common.sum()<100:
            continue
        u,v = aligned[window][common].astype("float32"),gb[window][common].astype("float32")
        u-=u.mean();v-=v.mean()
        denom=float(np.linalg.norm(u)*np.linalg.norm(v))
        if denom: correlations.append(float(u@v/denom))
    return {"ids":[left,right],"distinct":distinct,"matched":len(pairs),"good_patches":sum(x>=.65 for x in correlations),
            "median_corr":round(float(np.median(correlations)),3) if correlations else None,
            "coords":[[[round(float(v),1) for v in a],[round(float(v),1) for v in b]]
                      for a,b in zip(source,target)]}


def cutout(rgb, mask):
    src = Image.fromarray(np.where(mask[:,:,None],rgb,182).astype("uint8"))
    bbox = Image.fromarray(mask).getbbox()
    return src.crop(bbox) if bbox else src


def embeddings(crops):
    import torch
    from transformers import Dinov2Model
    from foodcal.chinese_portions import encoder_tokens, DINO_SHA
    model_directory = ROOT/"models/dinov2-small"
    if sha256((model_directory/"model.safetensors").read_bytes()).hexdigest() != DINO_SHA:
        raise ValueError("DINO source changed")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Dinov2Model.from_pretrained(model_directory,local_files_only=True).eval().to(device)
    names = sorted(crops)
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(names),8):
            images=[]
            for key in names[i:i+8]:
                tile=crops[key].copy()
                tile.thumbnail((224,224),Image.Resampling.LANCZOS)
                square = Image.new("RGB",(224,224),(182,182,182))
                square.paste(tile,((224-tile.width)//2,(224-tile.height)//2))
                images.append(square)
            token=encoder_tokens(model,images,"dino")[:,0].cpu().numpy()
            vectors.extend(token/np.maximum(1.e-12,np.linalg.norm(token,axis=1,keepdims=True)))
    return dict(zip(names,vectors))


def make_sheets(rows, pairs, rgbs, crops, destination):
    page_size = 6
    for start in range(0,len(pairs),page_size):
        page=Image.new("RGB",(860,((min(page_size,len(pairs)-start)+1)//2)*205),"white")
        draw=ImageDraw.Draw(page)
        for j,hit in enumerate(pairs[start:start+page_size]):
            x=(j%2)*430; y=(j//2)*205
            for off,k in enumerate(hit["ids"]):
                tile=crops[k].copy();tile.thumbnail((205,145),Image.Resampling.LANCZOS)
                lx=x+off*213
                page.paste(tile,(lx+(205-tile.width)//2,y+22))
                draw.text((lx+1,y+169),k,fill="black")
                if hit.get("geometry"):
                    draw.text((lx+1,y+184),rows[k]["split"],fill="black")
            draw.text((x+4,y+3),f'{start+j+1}. {hit["tag"]}',fill="black")
        page.save(destination/f"review_{1+start//page_size:02d}.jpg",quality=93)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--shield-apparatus", action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(1);cv2.setRNGSeed(20261123)
    destination = OUTPUT/"apparatus_shielded" if args.shield_apparatus else OUTPUT
    destination.mkdir(parents=True,exist_ok=True)
    rows=readonly_rows()
    rgbs={}
    for name,row in rows.items():
        with Image.open(ROOT/row["rgb_path"]) as im: rgbs[name]=np.asarray(im.convert("RGB"))
    background = np.median(np.stack(list(rgbs.values())),axis=0).astype("uint8")
    channels=({"name":"color", "features":{}},{"name":"color_or_depth_texture", "features":{}})
    crops,coverage={},{}
    for name,row in rows.items():
        with Image.open(ROOT/row["depth_path"]) as im: raw=np.asarray(im)
        strict,broad=masks(rgbs[name],raw,background,args.shield_apparatus)
        for c,mask in zip(channels,(strict,broad)):
            c["features"][name]=describe(rgbs[name],mask)
        crops[name]=cutout(rgbs[name],broad)
        coverage[name]={"color_px":int(strict.sum()),"extended_px":int(broad.sum()),
            "color_descriptors":len(channels[0]["features"][name][0]),"expanded_descriptors":len(channels[1]["features"][name][0])}
    train=[k for k,v in rows.items() if v["split"]=="train"]
    val=[k for k,v in rows.items() if v["split"]=="val"]
    pairs=list(product(sorted(train),sorted(val)))
    hits={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for ch in channels:
            result=[z for z in pool.map(lambda pair:consensus(pair,ch["features"]),pairs) if z]
            result.sort(key=lambda z:(-z["good_patches"],-z["distinct"],-(z["median_corr"] or 0)))
            hits[ch["name"]]=result
    write_json(destination/"geometry.json",hits)
    print("Geometry screened",len(pairs),{c:len(v) for c,v in hits.items()},flush=True)
    vec=embeddings(crops)
    scores={tuple(p):float(vec[p[0]]@vec[p[1]]) for p in pairs}
    reviewed={}
    for ch, results in hits.items():
        for item in (results if args.shield_apparatus else (results[:12] + [z for z in results[12:] if z["distinct"]>=5])):
            pair=tuple(item["ids"])
            reviewed.setdefault(pair,{"ids":pair,"geometry":[]})
            reviewed[pair]["geometry"].append({"channel":ch, **{k:v for k,v in item.items() if k not in ("ids","coords")}})
    for key in sorted(val):
        near=max((p for p in pairs if p[1]==key),key=scores.get)
        reviewed.setdefault(near,{"ids":near,"geometry":[]})["nearest_for_val"]=True
    for pair in sorted(scores,key=scores.get,reverse=True)[:12]:
        reviewed.setdefault(pair,{"ids":pair,"geometry":[]})["top_dino"]=True
    cases=list(reviewed.values())
    for row in cases:
        row["masked_dino_cosine"]=round(scores[tuple(row["ids"])],4)
        row["tag"]=("geometry " if row["geometry"] else "")+("nearest " if row.get("nearest_for_val") else "")+f'{row["masked_dino_cosine"]:.3f}'
    make_sheets(rows,cases,rgbs,crops,destination)
    write_json(destination/"screen.json",{"method":METHOD,"apparatus_shielded":args.shield_apparatus,"cohort_sha256":sha256((BASE/"cohort.json").read_bytes()).hexdigest(),
        "train":len(train),"validation":len(val),"cross_split_pairs":len(pairs),"geometry_candidates":{k:len(v) for k,v in hits.items()},
        "keypoint_coverage":coverage,"review_cases":cases})
    print("Unique cases ready for visual review:",len(cases),flush=True)


if __name__=="__main__":
    main()
