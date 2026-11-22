"""Freeze a grouped sample from Foodmass-transfer's external FPB list and verify its weights."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

from PIL import Image

from benchmark_foodmass_three_domain import OUT
from benchmark_public_plate_weights import SOURCES
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_fpb_instance_mass import REPO, REVISION, download, source_group, verify_object

GIT = ROOT/"runs/instance_mass_research_v2/fpb_source.git"
RAW = ROOT/"data/raw/fpb_foodmass_author_val_v1"
RGB = "FPB_Dataset/RGB/val"
ARCHIVE = SOURCES/"transfer_code.zip"
SEED = "foodcal-fpb-author-val-v1:"


def git(*args):
    return subprocess.check_output(["git","--git-dir",str(GIT),*args],env={**os.environ,"GIT_NO_LAZY_FETCH":"1"})


def priority(value):
    return sha256((SEED+value).encode()).hexdigest()


def signature(values):
    return tuple(sorted((int(c),Decimal(g)) for c,g in values))


def from_table(row):
    return signature(part.split(":") for part in row["portion"].split(";"))


def tree():
    rows={}
    for line in git("ls-tree","-r",REVISION+":"+RGB).decode().splitlines():
        record,name = line.split("\t")
        rows[name] = record.split()[2]
    return rows


def select():
    with ZipFile(ARCHIVE) as z:
        def table(role):
            with z.open(f"foodmass-transfer-1.0/sets/fpb_{role}.csv") as f:
                return list(csv.DictReader(io.TextIOWrapper(f,encoding="utf-8")))
        train,test=table("train"),table("test")
    trnames={r["image_file"] for r in train}
    trgroups={source_group(r["image_file"]) for r in train}
    trweights={from_table(r) for r in train}
    groups=defaultdict(list)
    for r in test:
        name=r["image_file"]
        group=source_group(name)
        if name not in trnames and group and group not in trgroups and from_table(r) not in trweights:
            groups[group].append(r)
    index=tree()
    selected=[]
    signatures={}
    for group,rows in sorted(groups.items()):
        included=0
        for row in sorted(rows,key=lambda r:priority(r["image_file"])):
            name=row["image_file"]
            key=from_table(row)
            if key in signatures and signatures[key] != group:
                continue
            photo, label = "images/"+name, "labels/"+Path(name).with_suffix(".txt").name
            raw=git("cat-file","blob",index[label])
            if not verify_object(raw,{"size":len(raw),"blob_id":index[label]}):
                raise ValueError("Git label digest mismatch")
            cols=[line.split() for line in raw.decode().splitlines() if line.strip()]
            if (not cols or any(len(c)!=6 for c in cols) or
                    signature((c[0],c[5]) for c in cols)!=key):
                raise ValueError("Author weight signature differs from official measured records")
            pointer=str(git("cat-file","blob",index[photo]),encoding="ascii").splitlines()
            if pointer[0]!="version https://git-lfs.github.com/spec/v1":
                raise ValueError("Photo is missing a pinned LFS pointer")
            item={"path":RGB+"/"+photo,"size":int(pointer[2].removeprefix("size ")),
                  "blob_id":index[photo],"lfs_sha256":pointer[1].removeprefix("oid sha256:")}
            selected.append({"photo":name,"group":group,"actual":float(sum(g for _,g in key)),
                             "signature":row["portion"],"label_sha256":sha256(raw).hexdigest(),
                             "label_path":RGB+"/"+label,"object":item})
            included+=1
            signatures[key] = group
            if included==4:
                break
    return selected


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    RAW.mkdir(exist_ok=True,parents=True)
    protocol_path=OUT/"external_selection.json"
    manifest_path=OUT/"external_manifest.json"
    if manifest_path.exists():
        raise ValueError("Availability has already been frozen")
    rows=select()
    protocol={"source":f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
              "authors":"https://github.com/yongshenglian/foodmass-transfer/tree/v1.0/sets",
              "author_archive_sha256":digest_file(ARCHIVE),
              "scope":"FPB official val, three-domain authors' filtered test list. Exclude matching filenames, "
                      "normalized dish-and-size groups and complete weight lists from the authors' train list. "
                      "Choose at most four official views per retained normalized group by frozen filename hash. No model outputs.",
              "seed":SEED,"photos":rows}
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError("Different source photo selection")
    write_json(protocol_path,protocol)
    def fetch(row):
        try:
            receipt=download(row["object"],RAW,"https://hf-mirror.com")
            path=ROOT/receipt["local_path"]
            with Image.open(path) as photo:
                photo.verify()
            return {**row,"path":receipt["local_path"],"sha256":receipt["sha256"]}
        except (RuntimeError,OSError,ValueError) as error:
            return {"photo":row["photo"],"group":row["group"],"error":type(error).__name__}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched=list(pool.map(fetch,rows))
    photos=[r for r in fetched if "path" in r]
    if len({r["sha256"] for r in photos})!=len(photos):
        raise ValueError("Duplicate official photo content")
    write_json(manifest_path,{"selection_sha256":digest_file(protocol_path),"selected":len(rows),
               "photos":photos,"unavailable":[r for r in fetched if "path" not in r]})
    print(f"Verified {len(photos)}/{len(rows)} official photos",flush=True)


if __name__=="__main__":
    main()
