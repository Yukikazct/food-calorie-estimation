"""Prove cross-archive identity by bytes, then prepare blinded rice-mask review images."""
import argparse
from functools import lru_cache
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import threading
import zlib
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from audit_dfood_tj_seg import ARCHIVE_BYTES, inventory
from fetch_dfood_portion_images import RAW as NUTR, ROOT, source_directory, save
from probe_dfood_tj_seg_ranges import CachedRanges, TAIL_BYTES, URL

RAW = NUTR.parent / "seg_range_probe_v1"
VERIFIED = NUTR.parent / "seg_nutr_match_v1"
OUT = ROOT / "runs/dfood_weighed_masks_v1"
CLEAN = ROOT / "data/processed/chinese_portions_v2/photos.json"
SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
MEALS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
TAIL_SHA = "f282b9555fe78d5ffcab0508d4189b9105ecbe3c5e1c6d127a3bff7e36f86bb0"
HTTP = threading.local()


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return sha256(data).hexdigest()


def stable(key):
    return digest(("dfood-mask-join-v1/" + key).encode())


def setup():
    tail = (RAW / "tail.bin").read_bytes()
    if digest(tail) != TAIL_SHA:
        raise ValueError("Seg central directory changed")
    with ZipFile(CachedRanges({ARCHIVE_BYTES - TAIL_BYTES: tail})) as arc:
        images, masks = inventory(arc)
        members = sorted(arc.infolist(), key=lambda x: x.header_offset)
        stops = {item.filename:nxt.header_offset for item,nxt in zip(members,members[1:])}
    _, nm, _ = source_directory()
    nutr = defaultdict(list)
    seg = defaultdict(list)
    for z in nm:
        if z.filename.startswith("DFoodTJ-F-Nutr/img/") and z.filename.endswith(".png"):
            nutr[z.CRC,z.file_size].append(Path(z.filename).stem)
    for key,z in images.items():
        seg[z.CRC,z.file_size].append(key)
    pairs = []
    for sig in sorted(nutr.keys() & seg.keys()):
        if len(nutr[sig]) == len(seg[sig]) == 1:
            name, key = nutr[sig][0], seg[sig][0]
            pairs.append({"seg":key, "nutr":name, "zip_crc32":sig[0], "size":sig[1]})
    return pairs, images, masks, stops


def choose(pairs, images, masks):
    rows = {r["id"]:r for r in read(CLEAN)}
    roles = {k:r for r,ids in read(SPLITS).items() for k in ids}
    meals = read(MEALS)
    buckets = defaultdict(list)
    for row in pairs:
        n, s = row["nutr"],row["seg"]
        if n not in rows or n not in roles or not meals[n]:
            continue
        foods = [p["food_id"] for p in rows[n]["portions"]]
        target = [c for c in foods if c in (0,15)]
        if len(target) > 1:
            continue
        control = not target
        if control and int(stable(meals[n])[:4], 16) % 3:
            continue
        cached = all((RAW / f"entry_{member.header_offset}.bin").is_file() for member in (images[s],masks[s]))
        candidate = {**row,"meal":meals[n],"role":roles[n],"group":rows[n]["patient_group"],
                     "target":target[0] if target else None,"source_dishes":len(foods),"previous_sample":cached,
                     "blind_id":"P" + stable("blind/" + s)[:6].upper()}
        buckets[meals[n]].append(candidate)
    return [min(choices, key=lambda x:(x["target"] is None,not x["previous_sample"],stable(x["seg"])))
            for _, choices in sorted(buckets.items())]


def extract(entry, block):
    if len(block)<30 or block[:4] != b"PK\x03\x04":
        raise ValueError("Bad ZIP member")
    fn, extra = struct.unpack_from("<HH",block,26)
    if block[30:30+fn].decode() != entry.filename:
        raise ValueError("ZIP member name differs from central directory")
    start = 30 + fn + extra
    raw = block[start:start+entry.compress_size]
    data = zlib.decompress(raw,-15) if entry.compress_type == 8 else raw
    if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise ValueError("ZIP member CRC mismatch")
    return data


@lru_cache(maxsize=1)
def cached_sections():
    parts = [(int(p.stem.split("_")[1]),p.stat().st_size,p) for p in RAW.glob("entry_*.bin")]
    parts.append((ARCHIVE_BYTES-TAIL_BYTES,TAIL_BYTES,RAW/"tail.bin"))
    return sorted(parts)


def cached_block(start, stop):
    for offset, length, path in cached_sections():
        if offset > start:
            break
        if stop <= offset + length:
            with path.open("rb") as f:
                f.seek(start-offset)
                return f.read(stop-start)
    return None


def load_member(z, stops, fetch):
    cache = RAW / f"entry_{z.header_offset}.bin"
    section = VERIFIED / ("seg-" + str(z.header_offset) + ".png")
    if section.is_file():
        data = section.read_bytes()
    elif cache.is_file():
        data = extract(z,cache.read_bytes())
        save(section, data)
    elif (block := cached_block(z.header_offset,stops.get(z.filename,z.header_offset+z.compress_size+100))) is not None:
        data = extract(z,block)
        save(section,data)
    elif fetch:
        start = z.header_offset
        stop = stops.get(z.filename,start + z.compress_size + 100)
        if not hasattr(HTTP, "session"):
            HTTP.session = requests.Session()
        with HTTP.session.get(URL, headers={"Range":f"bytes={start}-{stop-1}","Accept-Encoding":"identity"},
                              timeout=(8,75), stream=True) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{ARCHIVE_BYTES}":
                raise ValueError("Unexpected official range response " + str(response.status_code))
            data = extract(z,response.raw.read(stop-start+1))
        save(section, data)
    else:
        raise FileNotFoundError(str(section))
    if len(data)!=z.file_size or zlib.crc32(data)!=z.CRC:
        raise ValueError("Cached member CRC mismatch")
    return data


def verify(row, images, masks, stops, fetch):
    seg, nutr = row["seg"], row["nutr"]
    image = load_member(images[seg],stops,fetch)
    source = NUTR / "photos" / (nutr + ".png")
    digest_nutr = digest(source.read_bytes())
    if digest(image) != digest_nutr:
        raise ValueError("Image SHA-256 mismatch across archives")
    mask = load_member(masks[seg],stops,fetch)
    with Image.open(BytesIO(image)) as im, Image.open(BytesIO(mask)) as ma:
        if im.size!=ma.size or ma.mode!="L":
            raise ValueError("Mask and original have different orientations, sizes or modes")
        areas = dict((str(i),count) for count,i in ma.getcolors(256) if i)
        if not areas:
            raise ValueError("Empty mask")
        size = im.size
    return {**row,"image_sha256":digest_nutr, "mask_sha256":digest(mask),"size_xy":size,
            "mask_member":masks[seg].filename,"mask_path":str((VERIFIED/("seg-"+str(masks[seg].header_offset)+".png")).relative_to(ROOT)),
            "nutr_path":str(source.relative_to(ROOT)), "areas":areas}


def batch(selected, images, masks, stops, *, fetch, workers):
    results, errors = [], {}
    receipts = OUT / "verified"
    receipts.mkdir(parents=True,exist_ok=True)
    def process(r):
        path = receipts/(r["seg"]+".json")
        if path.exists():
            return read(path)
        result = verify(r, images, masks, stops, fetch)
        save(path,json.dumps(result,ensure_ascii=False).encode()); return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(process,r):r for r in selected}
        for task in as_completed(pending):
            r = pending[task]
            try: results.append(task.result())
            except (OSError,requests.RequestException,ValueError,zlib.error) as e: errors[r["seg"]]=str(e)
    return results, errors


def make_sheets(rows, group):
    import cv2
    folder = OUT / "blind" / group
    folder.mkdir(parents=True,exist_ok=False)
    private = OUT / "review_key"; private.mkdir(exist_ok=True)
    out = {}
    rows = sorted(rows,key=lambda r:stable("sheet/" + r["blind_id"]))
    try: font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",16)
    except OSError: font = ImageFont.load_default(size=16)
    for start in range(0,len(rows),8):
        page = Image.new("RGB",(4*255,2*224),(245,245,245)); draw=ImageDraw.Draw(page)
        for j,r in enumerate(rows[start:start+8]):
            with Image.open(ROOT/r["nutr_path"]) as src: img=src.convert("RGB")
            with Image.open(ROOT/r["mask_path"]) as mask: labels=np.asarray(mask)
            yy,xx=np.nonzero(labels)
            bounds=(max(0,xx.min()-3),max(0,yy.min()-3),min(img.width,xx.max()+4),min(img.height,yy.max()+4))
            # Remove EVERY source background pixel including tray, scale, timestamps and photo borders.
            foreground=Image.fromarray((labels>0).astype("uint8")*255)
            tile=Image.composite(img,Image.new("RGB",img.size,(205,205,205)),foreground).crop(bounds)
            tile.thumbnail((248,192))
            marks=np.asarray(Image.fromarray(labels).crop(bounds).resize(tile.size,Image.Resampling.NEAREST))
            marks_draw=ImageDraw.Draw(tile); codes=sorted((int(i) for i in r["areas"]), key=lambda v:stable(r["blind_id"]+str(v)))
            out[r["blind_id"]]={"seg":r["seg"],"nutr":r["nutr"],"indices":{str(i+1):n for i,n in enumerate(codes)}}
            for i,n in enumerate(codes,1):
                binary=(marks==n).astype("uint8")
                if not binary.any():continue
                dist=cv2.distanceTransform(np.pad(binary,1),cv2.DIST_L2,3)[1:-1,1:-1]
                y,x=np.unravel_index(int(np.argmax(dist)),dist.shape)
                marks_draw.ellipse((x-9,y-9,x+9,y+9), fill=(12,12,12),outline='white')
                marks_draw.text((x,y),str(i),font=font,fill="white",anchor="mm")
            x=(j%4)*255;y=(j//4)*224
            page.paste(tile,(x+(254-tile.width)//2,y+(198-tile.height)//2))
            draw.text((x+12,y+200),r["blind_id"],font=font,fill="black")
        page.save(folder/f"sheet_{start//8+1:02d}.jpg",quality=93)
    (folder/"template.csv").write_text("blind_id,visible_rice_mask,notes\n"+"".join(f"{k},,\n" for k in out))
    (private/(group+".json")).write_text(json.dumps(out,indent=2))
    return len(out)


def single_audit(pairs, images, masks, stops, online):
    sources = {r["id"]:r for r in read(CLEAN)}
    roles = {k:role for role,ids in read(SPLITS).items() for k in ids}
    candidates = [r for r in pairs if r["nutr"] in roles and len(sources[r["nutr"]]["portions"]) == 1]
    selected=[]
    for row in candidates:
        src = sources[row["nutr"]]
        result = {**row,"role":roles[row["nutr"]],"group":src["patient_group"],
                  "food_id":src["portions"][0]["food_id"],"weight_verified":False}
        try:
            evidence = verify(row,images,masks,stops,online)
            result.update(image_sha256=evidence["image_sha256"],mask_sha256=evidence["mask_sha256"],
                          mask_instances=len(evidence["areas"]),weight_verified=len(evidence["areas"]) == 1)
            if result["weight_verified"]:
                result["grams"] = src["grams"]
        except (OSError, requests.RequestException, ValueError, zlib.error) as e:
            result["unavailable"] = str(e)
        selected.append(result)
    save(OUT/"single_identity_support.json",json.dumps({"unique_source_candidates":len(pairs),
         "weighed_clean_candidates":sum(r["nutr"] in sources for r in pairs),
         "deduplicated_role_assigned_candidates":sum(r["nutr"] in roles for r in pairs),
         "source_single_dish_candidates":selected,
         "no_independent_single_dish_validation":len({r["group"] for r in selected})<2},indent=2).encode())
    print("Single dish sources",len(selected),"unique eligible instances",sum(r["weight_verified"] for r in selected))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","verify","sheets","single"));p.add_argument("--online",action="store_true")
    p.add_argument("--workers",type=int,default=6);p.add_argument("--roles",nargs="+");p.add_argument("--batch")
    args=p.parse_args()
    pairs,im,masks,stops=setup()
    OUT.mkdir(exist_ok=True); VERIFIED.mkdir(exist_ok=True)
    if args.stage=="single":
        single_audit(pairs,im,masks,stops,args.online)
        return
    if args.stage=="freeze":
        selected=choose(pairs,im,masks)
        with (OUT/"candidates.json").open("x") as f: json.dump({"all_unique_candidates":pairs,"cohort":selected},f,indent=2)
        print(len(pairs),"unique signature matches;",len(selected),"different role-assigned meals selected")
        return
    selected=read(OUT/"candidates.json")["cohort"]
    if args.roles: selected=[r for r in selected if r["role"] in args.roles]
    if args.stage=="verify":
        records,errors=batch(selected,im,masks,stops,fetch=args.online,workers=args.workers)
        print("verified",len(records),"missing",len(errors),Counter(r["role"] for r in records),flush=True)
        if errors: (OUT/("errors_"+("-".join(args.roles or ["all"]))+".json")).write_text(json.dumps(errors,indent=2))
    else:
        done={k for file in (OUT/"review_key").glob("*.json") for k in read(file)}
        records=[read(OUT/"verified"/(r["seg"]+".json")) for r in selected if (OUT/"verified"/(r["seg"]+".json")).exists() and r["blind_id"] not in done]
        if records and args.batch: print("blind rows",make_sheets(records,args.batch))


if __name__=="__main__":
    main()
