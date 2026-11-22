"""Verify why no new official FPB test dish/portion groups qualify as an independent VLM readout."""
from collections import Counter
from decimal import Decimal
import io
import os
from pathlib import Path
import subprocess

from benchmark_direct_vlm_mass import OUT, ROOT, dump
from prepare_fpb_instance_mass import REPO, REVISION, source_group, verify_object

GIT = ROOT / "runs/instance_mass_research_v2/fpb_source.git"
PREFIX = "FPB_Dataset/RGB/"


def git(*args, data=None):
    return subprocess.run(["git","--git-dir",str(GIT),*args],input=data,capture_output=True,check=True,
                          env={**os.environ,"GIT_NO_LAZY_FETCH":"1"}).stdout


def tree(role):
    entries = {}
    for line in git("ls-tree","-r",REVISION+":"+PREFIX+role).decode().splitlines():
        fields, name = line.split("\t",1)
        entries[name] = fields.split()[2]
    return entries


def label_blobs(oids):
    keys = sorted(set(oids))
    stream = io.BytesIO(git("cat-file","--batch",data=("\n".join(keys)+"\n").encode()))
    blobs = {}
    for oid in keys:
        header = stream.readline().decode().strip().split()
        if len(header)!=3 or header[:2]!=[oid,"blob"]:
            raise ValueError("Missing original label in pinned git source")
        size=int(header[2])
        raw=stream.read(size)
        if stream.read(1)!=b"\n" or not verify_object(raw,{"size":size,"blob_id":oid}):
            raise ValueError("Source label hash or length mismatch")
        blobs[oid]=raw
    return blobs


def signature(raw):
    items=[]
    for row in raw.decode().splitlines():
        cols=row.split()
        if len(cols)!=6 or not cols[0].isdigit():
            return None
        grams=Decimal(cols[5])
        if not grams.is_finite() or grams<=0:
            return None
        items.append((int(cols[0]),grams))
    return tuple(sorted(items)) if items else None


def main():
    roles={r:tree(r) for r in ("train","val","test")}
    old=[roles["train"],roles["val"]]
    groups={source_group(k) for t in old for k in t if k.startswith("images/")}
    prior_images={v for t in old for k,v in t.items() if k.startswith("images/")}
    labels=label_blobs(v for t in old for k,v in t.items() if k.startswith("labels/"))
    weights={vector for raw in labels.values() if (vector:=signature(raw))}
    test=roles["test"]
    candidate={k:source_group(k) for k in test if k.startswith("images/") and source_group(k) and source_group(k) not in groups}
    reference={k:test["labels/"+Path(k).with_suffix(".txt").name] for k in candidate}
    measured=label_blobs(reference.values())
    reasons={}
    for name,group in candidate.items():
        vector=signature(measured[reference[name]])
        if test[name] in prior_images:
            why="shared_RGB_pointer"
        elif vector is None:
            why="no_complete_weighed_label"
        elif vector in weights:
            why="same_complete_class_grams_vector"
        else:
            why="eligible"
        reasons[name]={"group":group,"label_git_blob":reference[name],"reason":why}
    counts=dict(Counter(r["reason"] for r in reasons.values()))
    audit={"source":f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}", "roles":{r:sum(k.startswith("images/") for k in t) for r,t in roles.items()},
           "novel_groups":sorted(set(candidate.values())),"candidate_photos":len(candidate),"trainval_label_blobs_verified":len(labels),
           "exclusions":counts,"eligible":counts.get("eligible",0),"photos":reasons}
    dest=OUT/"fpb_official_test"
    dest.mkdir(parents=True,exist_ok=True)
    dump(dest/"overlap_audit.json",audit)
    print({k:audit[k] for k in ("roles","novel_groups","candidate_photos","exclusions","eligible")})


if __name__=="__main__":
    main()
