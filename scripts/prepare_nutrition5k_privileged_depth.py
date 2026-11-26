"""Build coarse paired height targets exclusively for already admitted Cafe1 training RGBs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_named_rgb_mass import ROOT, digest, read, write_new
from prepare_nutrition5k_mass import download_object, verify_object
from prepare_nutrition5k_rgbd import INVENTORY, DEPTH, TRAIN_IDS

TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k/train.json"
OUT = ROOT / "runs/nutrition5k_privileged_depth_v1"
INITIAL_PLAN_SHA = "7fc8b008a5770f90607688f86c3f7dc34b9ffc7abeeec8a4b440f33fab7a3538"
INITIAL_SCRIPT_SHA = "eb8f4e8d50fff1bfb9827cd8420d442646ce2d2736cac6203f54b4925c022c16"
EXECUTED_V2_SHA = "dc47b3ab22e57f539a5748776b518a0dd993e71bd7878836b5cf44806539d4a6"


def freeze_inventory(train):
    objects = {tuple(r["name"].split("/")[-2:]):r for r in read(INVENTORY)["objects"]}
    allowed = set(TRAIN_IDS.read_text().split())
    initial_jobs = [(r, objects[r["photo"],"depth_raw.png"]) for r in train
                    if r["photo"] in allowed and (r["photo"],"depth_raw.png") in objects]
    jobs = [(row, obj) for row, obj in initial_jobs if int(obj["size"]) > 0]
    OUT.mkdir(exist_ok=True)
    plan = {"purpose":"Training-only camera depth as auxiliary supervision for an ordinary single-RGB named portion estimator. Do not download any validation/test/other cafeteria depth.",
            "measure":"Raw PNG units 0.1mm. Target normalized 8x8 grid of coarse apparent heights relative to the original fixed .359 m plane, not a measured food volume. Limit samples to 0.12–0.40m and a central ellipse; use only cells with enough valid depth.",
            "empty_source_objects":[r["photo"] for r in train if (r["photo"],"depth_raw.png") in objects
                                    and int(objects[r["photo"],"depth_raw.png"]["size"]) == 0],
            "supersedes":INITIAL_PLAN_SHA,
            "objects":[dict(photo=r["photo"],image_sha256=r["image_sha256"],depth=obj) for r,obj in jobs],
            "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (TRAIN,INVENTORY,TRAIN_IDS,Path(__file__))}}
    # The training protocol references the first (unfiltered) inventory. On a clean
    # checkout reconstruct its exact historical metadata without fetching its empty PNG.
    initial_path = OUT/"depth_protocol.json"
    script_key = str(Path(__file__).resolve().relative_to(ROOT))
    if not initial_path.exists():
        initial = {k:plan[k] for k in ("purpose","measure")}
        initial["objects"] = [dict(photo=r["photo"], image_sha256=r["image_sha256"], depth=obj)
                              for r,obj in initial_jobs]
        initial["source_sha256"] = {**plan["source_sha256"], script_key:INITIAL_SCRIPT_SHA}
        write_new(initial_path, initial)
    if digest(initial_path) != INITIAL_PLAN_SHA:
        raise ValueError("Unexpected original depth inventory")
    active = OUT/"depth_protocol_v2.json"
    if active.exists():
        stored = read(active)
        frozen_script = stored["source_sha256"].get(script_key)
        if frozen_script == EXECUTED_V2_SHA:
            if digest(OUT/"executed_v2_prepare.py") != EXECUTED_V2_SHA:
                raise ValueError("Missing the executed v2 source snapshot")
            plan["source_sha256"][script_key] = frozen_script
        if stored != plan:
            raise ValueError("Changed depth preparation")
    else:
        write_new(active, plan)
    return jobs


def prepare():
    train = read(TRAIN)
    jobs = freeze_inventory(train)
    if (OUT/"depth_receipt.json").exists():
        receipt = read(OUT/"depth_receipt.json")
        if (receipt["protocol"] != digest(OUT/"depth_protocol_v2.json")
                or receipt["targets"] != digest(OUT/"height_targets.npz")):
            raise ValueError("Existing depth targets do not match their receipt")
        print("Verified paired training depth", receipt["paired_frames"], "/", len(train))
        return
    lookup = {r["photo"]:i for i,r in enumerate(train)}
    height = np.zeros((len(train),64), np.float32)
    valid = np.zeros(height.shape, bool)
    receipts = []
    print("Training depth inventory",len(jobs),"/",len(train),flush=True)
    def fetch(job):
        row,obj = job
        path = download_object(obj,DEPTH)
        photo = ROOT/row["path"]
        if not verify_object(path,obj) or digest(photo) != row["image_sha256"]:
            raise ValueError("Invalid paired RGB/depth bytes")
        with Image.open(path) as depth, Image.open(photo) as rgb:
            if depth.size != rgb.size or depth.mode != "I;16" or depth.format != "PNG":
                raise ValueError("Raw depth and RGB grid differ")
            raw = np.asarray(depth).astype(np.float32)
        h,w = raw.shape
        yy,xx = np.ogrid[:h,:w]
        center = ((xx-(w-1)/2)/(.47*w))**2+((yy-(h-1)/2)/(.47*h))**2 <= 1
        ok = (raw >= 1200) & (raw <= 4000) & center
        # Letterbox and pool numerator/denominator separately to avoid treating missing depth as zero height.
        factor = 224/max(w,h)
        size = max(1,round(w*factor)),max(1,round(h*factor))
        def grid(im):
            box = Image.new("F",(224,224))
            box.paste(Image.fromarray(im.astype(np.float32)).resize(size,Image.Resampling.BOX),((224-size[0])//2,(224-size[1])//2))
            return np.asarray(box).reshape(8,28,8,28).mean(axis=(1,3)).ravel()
        coverage = grid(ok)
        heights = grid(np.clip((3590.-raw)/100.,0,12.)*ok)/np.maximum(.001,coverage)
        return lookup[row["photo"]], heights, coverage >= .40, {"photo":row["photo"],"sha256":digest(path),"valid_fraction":float(ok.mean())}
    with ThreadPoolExecutor(max_workers=8) as workers:
        for n,(i,values,available,receipt) in enumerate(workers.map(fetch,jobs),1):
            height[i],valid[i] = values,available
            receipts.append(receipt)
            if n % 100 == 0:
                print(n,"paired training PNGs",flush=True)
    path = OUT/"height_targets.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,height_cm=height,valid=valid)
    write_new(OUT/"depth_receipt.json", {"protocol":digest(OUT/"depth_protocol_v2.json"), "targets":digest(path),
              "paired_frames":len(jobs), "frames_with_valid_patches":int(valid.any(1).sum()),
              "valid_cells":int(valid.sum()), "rows":receipts})


if __name__ == "__main__":
    prepare()
