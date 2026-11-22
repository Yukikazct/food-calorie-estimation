"""Fetch open FSC147 counted buns and spring rolls for an external counting check."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import requests

from prepare_dishseg_pilot import ROOT, write_json

REV = "3e420cb6537e803dd6d4516623ce82a79c0317b8"
BASE = "https://hf-mirror.com/datasets/isentropic/FSC147/resolve/"+REV+"/"
DATA = ROOT/"data/raw/fsc147_piece_check"
OUT = ROOT/"runs/chinese_portion_study_v1/visible_pieces"
SOURCES = ROOT/"runs/chinese_portion_sources_v1"


def checked_image(raw,entry):
    with Image.open(BytesIO(raw)) as image:
        expected=(round(entry["W"]*entry["ratio_w"]),round(entry["H"]*entry["ratio_h"]))
        if image.size != expected or not all(0 <= x <= image.width and 0 <= y <= image.height for x,y in entry["points"]):
            raise ValueError("FSC view dimensions differ from dot annotation")
        image.verify()


def main():
    DATA.mkdir(exist_ok=True)
    annotations=json.loads((SOURCES/"fsc_annotations.json").read_text())
    labels=dict(line.split("\t") for line in (SOURCES/"fsc_classes.txt").read_text().splitlines())
    if sha256((SOURCES/"fsc_annotations.json").read_bytes()).hexdigest()!="6a1d0f43d12274219a5307cb35b24c85fb275a34b3d5acf5b67f2066f9e0bfe1":
        raise ValueError("Changed author dot labels")
    names=sorted(n for n in labels if labels[n] in ("buns","spring rolls"))
    def fetch(name):
        dest=DATA/name
        error=None
        if not dest.exists():
            url=BASE+"images_384_VarV2/"+name
            for suffix in ("?download=true",""):
                try:
                    response=requests.get(url+suffix,timeout=(6,15))
                    response.raise_for_status()
                    checked_image(response.content,annotations[name])
                    dest.write_bytes(response.content)
                    break
                except (requests.RequestException,ValueError,OSError) as exc:
                    error=type(exc).__name__
                    if isinstance(exc,requests.HTTPError) and exc.response.status_code==429:
                        break
        if not dest.exists():
            return {"unavailable":name,"error":error}
        raw=dest.read_bytes()
        checked_image(raw,annotations[name])
        return {"page":name,"path":str(dest.relative_to(ROOT)),"sha256":sha256(raw).hexdigest(),
                "count":len(annotations[name]["points"]),"dish":"buns" if labels[name]=="buns" else "春卷"}
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(fetch,names))
    ok=[r for r in records if "path" in r]
    write_json(OUT/"fsc_manifest.json",ok)
    write_json(OUT/"fsc_availability.json",{"source":"https://huggingface.co/datasets/isentropic/FSC147/tree/"+REV,
               "eligible":len(names),"available":len(ok),"unavailable":[r for r in records if "unavailable" in r]})
    print(len(ok),"/",len(names))


if __name__=="__main__":
    main()
