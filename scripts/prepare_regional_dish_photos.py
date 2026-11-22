"""Freeze recent Commons dish photos and keep photographers disjoint across evaluation splits."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import unescape
from io import BytesIO
import json
from pathlib import Path
import re
import time

from PIL import Image, ImageOps
import requests

from prepare_dishseg_pilot import ROOT, difference_hash, digest_file

MENU = ROOT / "data/regional_dishes.json"
RAW = ROOT / "data/raw/regional_dishes_commons"
DATA = ROOT / "data/processed/regional_dishes_commons"
CONTROLS = ("Mashed potatoes", "French fries", "Tiramisu", "Sushi", "Chocolate cakes", "Pizza Margherita",
            "Fish and chips", "Hot dogs", "Macarons", "Spaghetti alla carbonara")
HEADERS = {"User-Agent": "FoodcalCourse/1.0 (local university course study of dish recognition)"}
API = "https://commons.wikimedia.org/w/api.php"
LIMIT = 10


def clean(s):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", s)).split())


def stable(value):
    return sha256(value.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def get(url, **kwargs):
    for attempt in range(3):
        try:
            reply = requests.get(url, headers=HEADERS, timeout=(10, 25), **kwargs)
            reply.raise_for_status()
            return reply
        except requests.RequestException as exc:
            if attempt == 2 or (exc.response is not None and exc.response.status_code in (403,404)):
                raise
            delay = (exc.response.headers.get("Retry-After") if exc.response is not None else None)
            time.sleep(min(30, int(delay)) if delay and delay.isdigit() else 2**attempt)


def collect(spec, metadata):
    name, category = spec
    path = RAW / "queries" / (stable(category)[:16] + ".json")
    if not path.exists():
        params = {"action":"query","format":"json","formatversion":2,"generator":"categorymembers",
                  "gcmtitle":"Category:" + category,"gcmtype":"file","gcmlimit":50,
                  "gcmsort":"timestamp","gcmdir":"descending","prop":"imageinfo",
                  "iiprop":"url|user|timestamp|sha1|size|mime|extmetadata","iiurlwidth":640,
                  "iiextmetadatafilter":"LicenseShortName|Artist|DateTimeOriginal|ImageDescription|LicenseUrl"}
        result = get(API, params=params).json()
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        write(path, result)
    rows = []
    for page in read(path).get("query", {}).get("pages", []):
        if not page.get("imageinfo"):
            continue
        info = page["imageinfo"][0]
        ext = {k:clean(v["value"]) for k,v in info.get("extmetadata",{}).items()}
        year = re.search(r"\b(19\d\d|20\d\d)\b", ext.get("DateTimeOriginal", ""))
        if (info.get("mime") != "image/jpeg" or info["timestamp"][:4] < "2023" or not year or year[0] < "2023"
                or min(info["width"], info["height"]) < 240 or not ext.get("Artist")
                or not re.match(r"^(CC (BY|Zero)|CC0|Public domain)", ext.get("LicenseShortName",""), re.I)):
            continue
        if re.search(r"\b(menu|diagram|logo|poster|packaging|storefront|advertisement)\b",page["title"],re.I):
            continue
        rows.append({"dish":name,"category":category,"page":page["pageid"],"title":page["title"],
                     "artist":ext["Artist"],"uploaded_by":info["user"],"license":ext["LicenseShortName"],
                     "license_url":ext.get("LicenseUrl"),"captured":ext["DateTimeOriginal"],"uploaded":info["timestamp"],
                     "description":ext.get("ImageDescription",""),"source_url":info["descriptionurl"],
                     "image_url":info["url"],"thumb_url":info.get("thumburl"),"original_sha1":info["sha1"],
                     "width":info["width"], "height":info["height"]})
    if metadata:
        print(category, len(rows), "eligible", flush=True)
        return []
    seen = set()
    out = []
    for row in sorted(rows,key=lambda r:stable(str(r["page"]))):
        key = row["artist"].casefold()
        if key in seen or not row["thumb_url"]:
            continue
        dest = RAW / "photos" / f'{row["page"]}.jpg'
        if not dest.exists():
            try:
                # Use the thumbnail URL returned by the API to limit transfer size.
                b = get(row["thumb_url"]).content
                with Image.open(BytesIO(b)) as im:
                    if im.format != "JPEG" or abs(im.width / im.height - row["width"] / row["height"]) > .02:
                        raise ValueError("Thumbnail format or proportions differ from Commons")
                    im.verify()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(b)
                tmp.replace(dest)
            except (OSError, ValueError, requests.RequestException) as exc:
                print("unavailable", row["page"], str(exc)[:140],flush=True)
                continue
        with Image.open(dest) as im:
            fingerprint = difference_hash(ImageOps.exif_transpose(im).convert("RGB"))
        out.append({**row, "path": str(dest.relative_to(ROOT)), "sha256": digest_file(dest), "dhash":f"{fingerprint:016x}"})
        seen.add(key)
        if len(out) >= LIMIT:
            break
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",action="store_true")
    args=parser.parse_args()
    specs=[(r["name"],r["category"]) for r in read(MENU)] + [(None,name) for name in CONTROLS]
    (RAW/"photos").mkdir(parents=True,exist_ok=True)
    results=[]
    def retrieve(spec):
        try:
            return collect(spec,args.metadata)
        except (requests.RequestException, RuntimeError) as exc:
            print("source unavailable", spec[1],str(exc)[:160],flush=True)
            return []
    with ThreadPoolExecutor(max_workers=2 if args.metadata else 1) as pool:
        for rows in pool.map(retrieve,specs):
            results.extend(rows)
    if args.metadata:
        return
    manifest=DATA/"photos.json"
    if manifest.exists():
        raise ValueError("The sample is already frozen")
    # An upload in several dish categories has an ambiguous main dish.
    labels=defaultdict(set)
    for r in results:
        labels[r["original_sha1"]].add(r["dish"])
    fingerprints=[]
    accepted=[]
    for r in sorted(results,key=lambda r:stable(str(r["page"]))):
        value=int(r["dhash"],16)
        if len(labels[r["original_sha1"]])>1 or any((value ^ old).bit_count()<=5 for old in fingerprints):
            continue
        fingerprints.append(value)
        r["split"]="development" if int(stable("regional-42/"+r["artist"].casefold()),16)%2==0 else "held_out"
        accepted.append(r)
    write(manifest,accepted)
    write(DATA/"source.json",{"menu_sha256":digest_file(MENU),"photos_sha256":digest_file(manifest),
          "source":"Wikimedia Commons direct category membership; JPEG with identifiable artist, free license and original capture and upload years >=2023. Source dish tags can include other foods in the same frame.",
          "selection":"Fifty most recently added files per category, order by hashed page ID. At most one photo per credited artist per category and ten per category. Remove ambiguous bytes and identical/near-duplicate images. Split by hashed credited photographer. No predictions used.",
          "counts":dict(Counter(r["split"] for r in accepted)), "dishes":len({r["dish"] for r in accepted if r["dish"]}),
          "out_of_catalog":sum(r["dish"] is None for r in accepted)})
    print(read(DATA/"source.json"),flush=True)


if __name__=="__main__":
    main()
