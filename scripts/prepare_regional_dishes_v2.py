"""Reserve independent Commons photographers for a second regional-dish study."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.parse import urlsplit, urlunsplit

from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests

from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json
from prepare_regional_dish_photos import API, DATA as LEGACY, MENU, RAW as OLD_RAW, clean, read, stable, write

RAW = ROOT / "data/raw/regional_dishes_commons_v2"
DATA = ROOT / "data/processed/regional_dishes_commons_v2"
HEADERS = {"User-Agent": "FoodcalCourse/2.0 (academic dish recognition evaluation; https://github.com/Yukikazct/food-calorie-estimation)"}
CONTROLS = {
    "Cheesecakes": "芝士蛋糕",
    "Takoyaki": "章鱼烧",
    "Bibimbap": "韩式拌饭",
    "Pho": "越南河粉",
    "Ramen": "日式拉面",
    "Tom yum": "冬阴功汤",
    "Fried chicken": "炸鸡",
    "Chow mein": "炒面",
    "Steamed rice": "白米饭",
    "Boiled eggs": "白煮蛋",
    "Fried wontons": "炸馄饨",
    "Jiaozi": "水饺",
    "Cantonese roasted goose": "烧鹅",
    "Hamburgers": "汉堡包",
    "Pizza Margherita": "玛格丽特披萨",
    "Sushi": "寿司",
    "Signed contracts": "纸质文件",
    "Coffee cups": "咖啡杯",
}
# Exact Commons category aliases and dish/location subcategories.
EXTRA_CATEGORIES = {
    "萝卜糕":["Radish cakes"],
    "芋头糕":["Taro cakes"],
    "马蹄糕":["Water chestnut cakes"],
    "菠萝包":["Pineapple bun","Pineapple buns in Taiwan","Pineapple buns in Hong Kong",
             "Pineapple buns in China","Pineapple buns with butter"],
    "皮蛋瘦肉粥":["Pork congee with preserved egg"],
    "扬州炒饭":["Yeung Chow fried rice"],
    "麻婆豆腐":["Mapo doufu","Mapo doufu in Paris","Mapo doufu in Hong Kong"],
    "回锅肉":["Twice cooked pork","Twice cooked pork in Paris","Twice cooked pork in Japan"],
    "鱼香肉丝":["Yuxiang rousi"],
    "卤肉饭":["Lurou fan"],
    "火鸡肉饭":["Chiayi turkey rice"],
    "蚵仔煎":["Oyster omelette","Oyster omelette in Taiwan","Oyster omelette in China",
              "Oyster omelette in Macau","Oyster omelette in Hong Kong"],
    "刈包":["Taiwanese hamburger"],
    "糖醋排骨":["Tang cu pai gu"],
}
CAP = 20
MAX_BYTES = 8_000_000
SEED = "regional-20261122"
ALLOW_PHOTO = re.compile(r"^CC (BY|Zero)|^CC0|^Public domain", re.I)
EXCLUDE_TITLE = re.compile(r"\b(menu|diagram|logo|poster|packaging|storefront|advertise\w*|box of)\b", re.I)
REQUEST_LOCK = Lock()
next_request = 0.


def params(category):
    return {
        "action": "query", "format": "json", "formatversion": 2, "generator": "categorymembers",
        "gcmtitle": "Category:" + category, "gcmtype": "file", "gcmlimit": 100, "gcmsort": "timestamp",
        "gcmdir": "descending", "prop": "imageinfo", "iiprop": "url|user|timestamp|sha1|size|mime|extmetadata",
        "iiurlwidth": 960, "iiextmetadatafilter": "LicenseShortName|Artist|DateTimeOriginal|ImageDescription|LicenseUrl",
    }


def old_metadata(category):
    p = OLD_RAW/"queries"/(stable(category)[:16] + ".json")
    return read(p).get("query", {}).get("pages", []) if p.exists() else []


def metadata(session, category):
    path = RAW/"queries"/(stable(category)[:16]+".json")
    if not path.exists():
        try:
            with session.get(API, params=params(category), timeout=(7,18)) as response:
                if response.status_code==429:
                    raise RuntimeError("Commons requested backoff")
                response.raise_for_status()
                body = response.json()
                if "error" in body or "warnings" in body and "imageinfo" in body["warnings"]:
                    raise ValueError("Commons rejected metadata query")
                write_json(path, body)
        except (OSError, requests.RequestException, ValueError) as exc:
            print("Metadata unavailable", category, type(exc).__name__, flush=True)
        time.sleep(1)
    pages = {p["pageid"]:p for p in old_metadata(category)}
    if path.exists():
        pages.update({p["pageid"]:p for p in read(path).get("query", {}).get("pages", [])})
    return pages.values()


def eligible(page, dish, category):
    if not page.get("imageinfo"):
        return None
    info = page["imageinfo"][0]
    ext = {k:clean(v["value"]) for k,v in info.get("extmetadata",{}).items()}
    year = re.search(r"\b(19\d\d|20\d\d)\b", ext.get("DateTimeOriginal", ""))
    if (info.get("mime") != "image/jpeg" or not year or year[0] < "2020"
        or min(info["width"], info["height"]) < 240 or not ext.get("Artist") or not ext.get("LicenseUrl")
        or not ALLOW_PHOTO.match(ext.get("LicenseShortName","")) or EXCLUDE_TITLE.search(page["title"])):
        return None
    return {
        "dish":dish,"category":category,"page":page["pageid"],"title":page["title"],
        "artist":ext["Artist"],"uploaded_by":info["user"],"license":ext["LicenseShortName"],"license_url":ext["LicenseUrl"],
        "captured":ext["DateTimeOriginal"],"description":ext.get("ImageDescription",""),"source_url":info["descriptionurl"],
        "image_url":info["url"],"thumb_url":info.get("thumburl"),"original_sha1":info["sha1"],"width":info["width"],
        "height":info["height"],"source_size":info["size"],
    }


def labels_and_rows(session=None, archived_only=False):
    specs = (
        [(r["name"],r["category"]) for r in read(MENU)]
        + [(name,c) for name,cs in EXTRA_CATEGORIES.items() for c in cs]
        + [(None,k) for k in CONTROLS]
    )
    by_hash=defaultdict(set)
    rows={}
    for dish,category in specs:
        path = RAW/"queries"/(stable(category)[:16]+".json")
        pages = ({p["pageid"]: p for p in [*old_metadata(category), *read(path).get("query",{}).get("pages",[])]}.values()
                 if archived_only and path.exists() else old_metadata(category) if archived_only else metadata(session, category))
        kept=0
        for page in pages:
            row=eligible(page,dish,category)
            if row:
                by_hash[row["original_sha1"]].add(dish)
                rows[row["page"]]=row
                kept+=1
        print(category,kept,"eligible",flush=True)
    return [r for r in rows.values() if len(by_hash[r["original_sha1"]])==1]


def blocked(row, prior):
    return (row["page"] in prior["page"] or row["original_sha1"] in prior["original_sha1"]
            or row["artist"].casefold() in prior["artist"] or row["uploaded_by"].casefold() in prior["uploaded_by"])


def download(row):
    dest = RAW/"photos"/f"{row['page']}.jpg"
    # Prefer the exact thumbnail URL to limit transfer sizes. Original fallbacks are SHA-checked.
    tries = [(row["thumb_url"],False)] if row.get("thumb_url") else []
    if 0<row["source_size"]<=MAX_BYTES:
        parsed=urlsplit(row["image_url"])
        tries.append((urlunsplit(parsed._replace(query="")),True))
    if dest.exists():
        raw=dest.read_bytes()
        with Image.open(BytesIO(raw)) as im:
            return {**row,"path":str(dest.relative_to(ROOT)),"sha256":digest_file(dest),
                    "dhash":f"{difference_hash(ImageOps.exif_transpose(im).convert('RGB')):016x}",
                    "derivative":sha1(raw).hexdigest()!=row["original_sha1"]}
    for url, original in tries:
        try:
            global next_request
            with REQUEST_LOCK:
                time.sleep(max(0., next_request-time.monotonic()))
                next_request=time.monotonic()+.65
            start=time.monotonic()
            with requests.get(url,headers=HEADERS,timeout=(6,10),stream=True) as response:
                if response.status_code==429:
                    with REQUEST_LOCK:
                        next_request=time.monotonic()+120
                    raise RuntimeError("Commons requested backoff")
                response.raise_for_status()
                if int(response.headers.get("Content-Length") or 0)>MAX_BYTES:
                    continue
                buffer=BytesIO()
                for block in response.iter_content(chunk_size=65536):
                    buffer.write(block)
                    if buffer.tell()>MAX_BYTES:
                        raise ValueError("Photo too large")
                    if time.monotonic()-start>22:
                        raise ValueError("Transfer too slow")
            raw=buffer.getvalue()
            if original and sha1(raw).hexdigest()!=row["original_sha1"]:
                raise ValueError("Original photo checksum differs")
            with Image.open(BytesIO(raw)) as im:
                ratio=row["width"]/row["height"]
                if im.format!="JPEG" or min(im.size)<180 or min(abs(im.width/im.height-ratio),abs(im.height/im.width-ratio))>.02:
                    raise ValueError("Photo is inconsistent with Commons metadata")
                im.verify()
            temporary=dest.with_suffix(".part")
            temporary.write_bytes(raw)
            temporary.replace(dest)
            return download(row)
        except (requests.RequestException,ValueError,OSError) as exc:
            print("Photo unavailable",row["page"],"original" if original else "thumb",type(exc).__name__,
                  getattr(getattr(exc,"response",None),"status_code",""),flush=True)
    return None


def sample(rows, maximum):
    prior=read(LEGACY/"photos.json")
    blocked_names={k:{r[k].casefold() if k in ("artist","uploaded_by") else r[k] for r in prior}
                   for k in ("page","original_sha1","artist","uploaded_by")}
    blocked_names["artist"] |= blocked_names["uploaded_by"]
    blocked_names["uploaded_by"] = blocked_names["artist"]
    by_category=defaultdict(list)
    for row in rows:
        if not blocked(row,blocked_names):
            by_category[row["category"]].append(row)
    groups=list(by_category.values())
    for candidates in groups:
        candidates.sort(key=lambda r:stable(SEED+"/"+str(r["page"])),reverse=True)
    used_hashes=[int(r["dhash"],16) for r in prior]
    used_originals=set(blocked_names["original_sha1"])
    taken=Counter()
    same_creator=Counter()
    accepted=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        while groups and len(accepted)<maximum:
            remaining=[]
            batch=[]
            for candidates in groups:
                if not candidates:
                    continue
                row=candidates.pop()
                source=row["category"]
                artist=(source,row["artist"].casefold())
                if taken[source]>=CAP:
                    continue
                remaining.append(candidates)
                if same_creator[artist]>=2 or row["original_sha1"] in used_originals:
                    continue
                batch.append(row)
            for record in pool.map(download,batch):
                if not record or record["original_sha1"] in used_originals:
                    continue
                point=int(record["dhash"],16)
                if any((point ^ other).bit_count()<=5 for other in used_hashes):
                    continue
                used_hashes.append(point)
                used_originals.add(record["original_sha1"])
                same_creator[(record["category"],record["artist"].casefold())]+=1
                taken[record["category"]]+=1
                accepted.append(record)
                if len(accepted)%10==0:
                    print("Available photos:",len(accepted),flush=True)
                    write(DATA/"in_progress.json",accepted)
                if len(accepted)>=maximum:
                    break
            groups=remaining
    return accepted


def assign(rows):
    """Link both artist and uploader so repeated photo shoots cannot cross a split."""
    nodes={}
    def find(x):
        root=nodes.setdefault(x,x)
        if root!=x:
            nodes[x]=find(root)
        return nodes[x]
    for row in rows:
        a,b=sorted([find(row["artist"].casefold()),find(row["uploaded_by"].casefold())])
        nodes[b]=a
    groups=defaultdict(list)
    for row in rows:
        groups[find(row["artist"].casefold())].append(row)
    weights={"prospective":.4,"development":.4,"support":.2}
    def counts(xs):
        labels=Counter(r["dish"] or r["category"] for r in xs)
        labels["__MENU__"]=sum(r["dish"] is not None for r in xs)
        labels["__CONTROL__"]=len(xs)-labels["__MENU__"]
        return labels
    targets=counts(rows)
    allocation={role:Counter() for role in weights}
    for key in sorted(groups,key=lambda k:(-len(groups[k]),stable(SEED+"/split/"+k))):
        stratum=counts(groups[key])
        def increase(role):
            current=allocation[role]
            target=weights[role]
            return sum((count*(2*(current[name]-target*targets[name])+count))/(targets[name]+2)
                       for name,count in stratum.items())
        role=min(weights,key=lambda r:(increase(r),stable(SEED+"/"+key+"/"+r)))
        allocation[role].update(stratum)
        for row in groups[key]:
            row["artist_group"]=stable(key)[:16]
            row["split"]=role


def review_sheets(rows, destination):
    destination.mkdir(parents=True,exist_ok=True)
    index=sorted(rows,key=lambda r:(r["dish"] is None,r["dish"] or r["category"],r["page"]))
    path="/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
    font=ImageFont.truetype(path,16)
    for offset in range(0,len(index),36):
        sheet=Image.new("RGB",(1296,990),"white")
        write=ImageDraw.Draw(sheet)
        for local,row in enumerate(index[offset:offset+36]):
            with Image.open(ROOT/row["path"]) as source:
                image=ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"),(212,141))
            x=216*(local%6)
            y=165*(local//6)
            sheet.paste(image,(x+(216-image.width)//2,y))
            name=row["dish"] or CONTROLS[row["category"]]
            write.text((x+4,y+143),f"{offset+local+1:03d} {name}",font=font,fill="#222222")
        sheet.save(destination/f"sheet_{offset//36+1:02d}.jpg",quality=85)
    write_json(destination/"index.json",[{"index":i+1,"page":r["page"],"label":r["dish"] or r["category"]}
                                        for i,r in enumerate(index)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("metadata","download","review","freeze"))
    parser.add_argument("--number",type=int,default=420)
    parser.add_argument("--review",type=Path)
    args=parser.parse_args()
    for path in (RAW/"queries",RAW/"photos",DATA):
        path.mkdir(parents=True,exist_ok=True)
    frozen=DATA/"photos.json"
    if frozen.exists():
        raise ValueError("Second Commons collection is frozen")
    with requests.Session() as session:
        session.headers.update(HEADERS)
        if args.stage=="metadata":
            rows=labels_and_rows(session)
            write(DATA/"candidates.json",rows)
        elif args.stage=="download":
            rows=sample(read(DATA/"candidates.json"),args.number)
            write(DATA/"downloaded.json",rows)
        elif args.stage=="review":
            review_sheets(read(DATA/"downloaded.json"), ROOT/"runs/regional_dishes_v2/review")
        else:
            rows=read(DATA/"downloaded.json")
            excluded=read(args.review) if args.review else {}
            if set(excluded)-{str(r["page"]) for r in rows} or any(not isinstance(s,str) or not s for s in excluded.values()):
                raise ValueError("Each excluded photo must be in the sample with a review reason")
            rows=[r for r in rows if str(r["page"]) not in excluded]
            assign(rows)
            versions={role:Counter("menu" if r["dish"] else "control" for r in rows if r["split"]==role)
                      for role in ("prospective","development","support")}
            write_json(frozen,rows)
            write_json(DATA/"source.json",{"collection":"Wikimedia Commons CC/PD category metadata, taken from 2020 onward.",
                       "previous_manifest_sha256":digest_file(LEGACY/"photos.json"),"manifest_sha256":digest_file(frozen),
                       "selection":f"SHA-ordered round-robin across categories, including {len(CONTROLS)} control categories; "
                                   "dish/category-stratified 40:40:20 partition by linked credited photographers and uploaders before scoring. All original-study "
                                   "photographer/uploader identities and page IDs excluded. Original SHA-1 and dHash ≤5 deduplication.",
                       "evaluation_inheritance":"Only the 134 old development photos may participate as additional prototype support. "
                                                "None of the old held-out labels or scores are used.",
                       "counts":versions,"seed":SEED,"reviewed_exclusions":excluded})
            print(json.dumps(versions,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
