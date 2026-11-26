"""Replay original, pixel-identical EXIF PNG, and phone-size JPEG through both actual portion APIs."""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean, median
from urllib.request import urlopen, Request

from PIL import Image, ImageOps

from prepare_clip_named_portions import ROOT, digest, read, write

OUT = ROOT/"runs/ingredient_photo_portion_v1/phone_encoding"
SOURCE = ROOT/"runs/ingredient_photo_portion_v1/external"
ARMS = {"first":"/api/ingredient-photo-portion","retrieval":"/api/ingredient-retrieval-portion"}
VARIANTS = ("original","exif6_png","jpeg512")


def freeze():
    OUT.mkdir(exist_ok=True)
    rows = [{k:r[k] for k in ("query_id","photo","view","path","image_sha256","class_name","target_name")}
            for r in read(SOURCE/"queries.json")]
    assert len(rows)==89 and len({r["image_sha256"] for r in rows})==41
    assert Counter(r["view"] for r in rows)=={"overhead":49,"camera_a":40}
    write(OUT/"inputs.json",rows)
    path = OUT/"protocol.json"
    write(path,{"created_utc":read(path)["created_utc"] if path.exists() else datetime.now(timezone.utc).isoformat(),
        "scope":"All 89 previously fixed known-ingredient queries on 41 photographs, no substitutions. Only original IDs and known names are available during the three variant replays; no gram labels or original predictions used for selection or tuning.",
        "transforms":"Original photo bytes. EXIF PNG: decode and orient original RGB, rotate stored pixels 90 degrees counterclockwise, set EXIF Orientation 6, lossless PNG. Decode/reorient resulting bytes to require identical RGB bytes and width/height. Phone JPEG: same oriented RGB, maintain aspect ratio with Pillow LANCZOS thumbnail to longest edge at most 512, never upscale, JPEG quality 85, standard 4:2:0, orientation metadata removed.",
        "calls":"Each of the three passes processes every photograph for both actual /api/ingredient-photo-portion and /api/ingredient-retrieval-portion endpoints and all originally requested approved classes. Pass order ensures different photo between a source and the rotated version, avoiding immediate photo-cache reuse. Preserve complete confirmed-required response per request; report missing results.",
        "scoring":"Check absolute equality at raw float precision; report per-query original and transformed grams, absolute median/max differences by view, source dimensions and JPEG dimensions. Supplemental MAE uses frozen corresponding weights only after output lock. Original, oriented and JPEG images are paired repeated inputs, never new samples.",
        "files":{str(p.relative_to(ROOT)):digest(p) for p in (SOURCE/"queries.json",OUT/"inputs.json",
            ROOT/"models/ingredient-photo-portion/head.pt",ROOT/"models/ingredient-retrieval-portion/estimator.npz",
            ROOT/"foodcal/ingredient_photo_portion.py",ROOT/"foodcal/ingredient_retrieval_portion.py",Path(__file__))}})
    print("Frozen",digest(path),flush=True)


def transform(data,variant):
    with Image.open(io.BytesIO(data)) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB")
    original_size=rgb.size
    color_hash=sha256(rgb.tobytes()).hexdigest()
    stream=io.BytesIO()
    if variant=="exif6_png":
        exif=Image.Exif()
        exif[274]=6
        rgb.transpose(Image.Transpose.ROTATE_90).save(stream,"PNG",exif=exif)
        data=stream.getvalue()
    elif variant=="jpeg512":
        rgb.thumbnail((512,512),Image.Resampling.LANCZOS)
        rgb.save(stream,"JPEG",quality=85,subsampling=2)
        data=stream.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        encoded_size=im.size
        orientation=im.getexif().get(274,1)
        restored=ImageOps.exif_transpose(im).convert("RGB")
        restored_sha=sha256(restored.tobytes()).hexdigest()
        size=restored.size
    if variant=="exif6_png":
        assert orientation==6 and encoded_size==original_size[::-1] and size==original_size and restored_sha==color_hash
    if variant=="jpeg512":
        assert orientation==1 and max(size)==min(max(original_size),512)
    return data,{"original_size":original_size,"stored_size":encoded_size,"display_size":size,"orientation":orientation,
                 "source_rgb_sha256":color_hash,"display_rgb_sha256":restored_sha,"submitted_sha256":sha256(data).hexdigest(),"nbytes":len(data)}


def run(url):
    spec=read(OUT/"protocol.json")
    assert all(digest(ROOT/f)==v for f,v in spec["files"].items())
    rows=read(OUT/"inputs.json")
    groups=defaultdict(list)
    for q in rows: groups[q["image_sha256"]].append(q)
    with urlopen(url+"/api/info",timeout=15) as r: info=json.load(r)
    assert info["ingredient_photo_portion"]["ready"] and info["ingredient_retrieval_portion"]["ready"]
    path=OUT/"http.jsonl"
    previous=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    planned=[(v,q["query_id"],arm) for v in VARIANTS for part in groups.values() for q in part for arm in ARMS]
    assert [(r["variant"],r["query_id"],r["arm"]) for r in previous]==planned[:len(previous)]
    index=0
    with path.open("a") as log:
        for variant in VARIANTS:
            for image_hash,part in groups.items():
                if index+len(part)*len(ARMS)<=len(previous):
                    index+=len(part)*len(ARMS); continue
                raw=(ROOT/part[0]["path"]).read_bytes()
                assert sha256(raw).hexdigest()==image_hash
                data,shape=transform(raw,variant)
                encoded=base64.b64encode(data).decode("ascii")
                for q in part:
                    body=json.dumps({"image":encoded,"class_name":q["class_name"]}).encode()
                    for arm,endpoint in ARMS.items():
                        index+=1
                        if index<=len(previous):continue
                        event={"variant":variant,"arm":arm,"query_id":q["query_id"],"view":q["view"],"image_sha256":image_hash,**shape}
                        req=Request(url+endpoint,body,headers={"Content-Type":"application/json","X-Food-Token":info["token"]})
                        try:
                            with urlopen(req,timeout=90) as reply:
                                out=json.load(reply); event["status"]=reply.status
                            assert out["class_name"]==q["class_name"] and out["target_name"]==q["target_name"] and out["confirmation_required"] is True
                            event["response"]=out
                        except OSError as error:
                            event["error"]=str(error)
                        log.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+"\n")
                        log.flush()
            print(variant,index,flush=True)
    write(OUT/"http_lock.json",{"rows":index,"http":digest(path),"protocol":digest(OUT/"protocol.json")})


def score():
    lock=read(OUT/"http_lock.json")
    assert lock["http"]==digest(OUT/"http.jsonl") and lock["protocol"]==digest(OUT/"protocol.json")
    events=[json.loads(line) for line in (OUT/"http.jsonl").read_text().splitlines()]
    assert len(events)==lock["rows"]==534
    by_id={(r["query_id"],r["arm"],r["variant"]):r for r in events}
    targets={(r["view"],r["photo"],r["name"]):r["truth_g"] for r in read(SOURCE/"scored.json")}
    detail=[]
    for q in read(OUT/"inputs.json"):
        for arm in ARMS:
            versions={v:by_id[q["query_id"],arm,v] for v in VARIANTS}
            grams={v:r.get("response",{}).get("estimated_g") for v,r in versions.items()}
            detail.append({k:q[k] for k in ("query_id","photo","image_sha256","target_name","view")}|
                          {"arm":arm,"grams":grams,"source_size":versions["original"]["display_size"],"jpeg_size":versions["jpeg512"]["display_size"],
                           "truth_g":targets[q["view"],q["photo"],q["target_name"]]})
    def stats(part):
        ids={r["image_sha256"] for r in part}
        valid=[r for r in part if all(x is not None for x in r["grams"].values())]
        if not valid: return {"queries":len(part),"valid":0,"photos":len(ids)}
        diffs=[abs(r["grams"]["jpeg512"]-r["grams"]["original"]) for r in valid]
        i=max(range(len(diffs)),key=diffs.__getitem__)
        return {"queries":len(part),"valid":len(valid),"photos":len(ids),
                "identical_exif_raw_n":sum(r["grams"]["original"]==r["grams"]["exif6_png"] for r in valid),
                "jpeg_absolute_drift_median_g":median(diffs),"jpeg_absolute_drift_max_g":diffs[i],
                "max_query_id":valid[i]["query_id"],"max_target":valid[i]["target_name"],
                "source_mae_g":mean(abs(r["grams"]["original"]-r["truth_g"]) for r in valid),
                "jpeg_mae_g":mean(abs(r["grams"]["jpeg512"]-r["truth_g"]) for r in valid)}
    by_arm={}
    for arm in ARMS:
        arm_rows=[r for r in detail if r["arm"]==arm]
        grouped=defaultdict(list)
        for r in arm_rows:
            w,h=r["source_size"]; x,y=r["jpeg_size"]
            grouped[f'{r["view"]} {w}x{h} to {x}x{y}'].append(r)
        by_arm[arm]={"all":stats(arm_rows),"views":{v:stats([r for r in arm_rows if r["view"]==v]) for v in ("overhead","camera_a")},
                     "source_and_jpeg_dimensions":{k:stats(v) for k,v in grouped.items()}}
    write(OUT/"paired.json",detail)
    write(OUT/"results.json",{"arms":by_arm,"http_errors":sum("response" not in r for r in events),"raw_journal":lock["http"],
                             "reference_table_after_lock":digest(SOURCE/"scored.json")})
    print(by_arm)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("phase",choices=("freeze","run","score"))
    p.add_argument("--url",default="http://127.0.0.1:8803")
    a=p.parse_args()
    if a.phase=="freeze":freeze()
    elif a.phase=="run":run(a.url.rstrip("/"))
    else:score()
