"""Check released FoodDialogues input IDs and CalorieBench image paths without using food labels or answers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import requests

from prepare_named_rgb_mass import digest, read, write_new
from verify_nutrition5k_external_inputs import sessions

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/foodcal_upstream_photo_roles_v1"
RELEASE = ROOT / "data/raw/nutrition5k/dish_ids"
CAFE = ROOT / "runs/nutrition5k_cafe2_external_v1"
SIDE = ROOT / "runs/nutrition5k_mixed_side_external_v1"
OUT = CAFE / "upstream_training_membership.json"
SOURCES = {
    "fooddialogues": ("Yueha0/FoodDialogues","ed22fa957e4ff1b0796471340cf3876579232304",{
        "train_id.json":(76893,"46cd818130affa802bff94f57190a09c5843f3fa"),
        "test_id.json":(13471,"8fdb04f76fa3e8ec44473346d5868015fc99a599"),
        "train_desc_id.json":(672581,"69e165b70d215321289dc987a86886b9ef7975b1"),
        "test_desc_id.json":(120604,"f26723b81456476b4bbc4fb60c59a4e6aa2602c1"),
        "FoodDialogues_train.json":(18356891,"5a445dfb2ee4612f18ff9c2795c091f57d92cf540a9f38f1ed05f5f8d79e1c27"),
        "FoodDialogues_test.json":(3103109,"81ca62c33d3b5b3ac2ba6ac3823774de6661b5be"),
    }),
    "caloriebench": ("zy12123/CalorieBench-80K","2648042514d650f819d558745c095d22e4b97e71",{
        "CalorieBench-80K_75k_train_sft.json":(413204655,"177d288709b312329659f28d9f77f1714b1bad2de0d5e1f92f4c41d8da4dd112"),
        "CalorieBench-80K_75k_train_sft_rl.json":(321213295,"f107e975a59fb0b8ba698842ce4c75eb3cf941ae59ad07d301d08dcc2ad85746"),
        "CalorieBench-80K_5k_test.json":(5974918,"4f76946c635cc987fae2c1617a4b4cd859504deb"),
        "CalorieBench-80K_cot.json":(24926715,"54010956e7c33dd0a0361357b49cd3b38cc664b1e9c40001041e8a08191f8469"),
    }),
}
DISH = re.compile(rb"(?<![a-zA-Z0-9])dish_(\d{10})(?![0-9])")
CHUNK = 8 * 1024**2


def valid(path, size, sha):
    if not path.exists() or path.stat().st_size != size:
        return False
    if len(sha)==64:
        return digest(path)==sha
    h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(CHUNK),b""):
            h.update(chunk)
    return h.hexdigest()==sha


def fetch_one(repo, rev, path, size, sha):
    if valid(path,size,sha):
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    url = f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{path.name}"
    tmp = path.with_suffix(path.suffix+".part")
    if not tmp.exists(): tmp.touch()
    while tmp.stat().st_size<size:
        start = tmp.stat().st_size
        end = min(start+CHUNK,size)-1
        params = {"download":"true"}
        partial = size>CHUNK
        headers = {"Accept-Encoding":"identity"}
        if partial:
            headers["Range"] = f"bytes={start}-{end}"
            params.update(part=start,nbytes=end-start+1)
        for attempt in range(4):
            try:
                with requests.get(url,params=params,headers=headers,timeout=(12,36),stream=True) as reply:
                    reply.raise_for_status()
                    if partial and (reply.status_code!=206 or reply.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}"):
                        raise ValueError("Unexpected HTTP range")
                    blob = reply.content
                    if len(blob)!=end-start+1:
                        raise ValueError("Incomplete public input bytes")
                with tmp.open("ab") as stream: stream.write(blob)
                break
            except (ValueError, requests.RequestException):
                if attempt==3: raise
                time.sleep(attempt+1)
    if not valid(tmp,size,sha):
        raise ValueError(f"Pinned bytes differ from original repository object {path.name}")
    tmp.replace(path)
    print("Verified",path.name,size,flush=True)


def fetch(which):
    repo,rev,objects = SOURCES[which]
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = [pool.submit(fetch_one,repo,rev,RAW/which/name,n,sha) for name,(n,sha) in objects.items()]
        for task in checks: task.result()


def used_ids(path):
    ids = set()
    carry = b""
    # Parse only released input-file identifiers. Do not display conversation text, labels or nutritional values.
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2*1024**2), b""):
            buffer = carry+block
            ids.update("dish_"+value.decode("ascii") for value in DISH.findall(buffer))
            carry = buffer[-32:]
    return ids


def audit(which):
    repo,rev,objects = SOURCES[which]
    names = [name for name in objects if valid(RAW/which/name,*objects[name])]
    if len(names)!=len(objects):
        raise ValueError("All requested upstream objects must verify before claiming membership")
    all_ids = set((RELEASE/"dish_ids_all.txt").read_text().split())
    group = sessions(all_ids)
    cohorts = {c:read(p/"photos.json") for c,p in (("cafe2",CAFE),("side",SIDE))}
    source = {}
    for n in names:
        path = RAW/which/n
        ids = used_ids(path)
        observed = ids & all_ids
        references = {}
        if which=="fooddialogues" and n in ("train_id.json","test_id.json"):
            order = read(path)
            if len(order)!=len(ids) or set(order)!=ids:
                raise ValueError("Source list is not a unique list of real scan IDs")
            official = set((RELEASE/"splits"/("rgb_"+n.split("_")[0]+"_ids.txt")).read_text().split())
            references = {"official_ids_absent":len(official-ids),"unexpected_ids":len(ids-official)}
        overlap = {}
        for name,rows in cohorts.items():
            held = {r["photo"] for r in rows}
            groups = {r["group"] for r in rows}
            overlap[name] = {"exact_scan_matches":len(observed&held),
                             "sessions_sharing_at_least_one_published_scan":len({group[i] for i in observed}&groups)}
        source[n] = {"bytes":path.stat().st_size, "sha256":digest(path),"repository_hash":objects[n][1],
                     "distinct_literal_dish_ids":len(ids),"official_scan_ids":len(observed),
                     "unrecognized_scan_ids":len(ids-all_ids),"cohorts":overlap,**references}
    target = CAFE / f"upstream_{which}_membership.json"
    write_new(target,{"repository":repo,"revision":rev,"source":"https://huggingface.co/datasets/"+repo+"/tree/"+rev,
         "method":"Search the complete pinned upstream files for original dish_XXXXXXXXXX scan IDs; verify plain split lists against parsed unique JSON IDs and official RGB splits. For dialogue/train manifests, this tests only explicit traceable IDs. Images renamed upstream or unlisted upstream datasets cannot be ruled out.",
         "audited":source})
    print(json.dumps({n:r["cohorts"] for n,r in source.items()},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("fetch","audit"))
    cli.add_argument("source",choices=tuple(SOURCES))
    arg=cli.parse_args()
    (fetch if arg.action=="fetch" else audit)(arg.source)
