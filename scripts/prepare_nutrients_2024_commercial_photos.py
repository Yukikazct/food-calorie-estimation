"""Extract the 22 unlabeled photographs from the publisher's actual supplementary Figure S1."""

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data/raw/commercial_nutrients_2024_v1"
PROCESSED = ROOT/"data/processed/commercial_nutrients_2024_v1"
OUT = ROOT/"runs/commercial_nutrients_2024_v1"
# Half-open content bounds in native pixels of the figure's concatenated JPEG strips.
# Derived only from white gutter continuity and the rendered original figure, before modeling.
FIGURES = {
 "A":{"strips":[0,1,2],"pages":[6],"rows":[
     (14,629,[(10,583),(591,1160),(1170,1742)]),(638,1253,[(10,583),(591,1160),(1170,1742)]),
     (1262,1868,[(10,582),(591,1161),(1169,1742)]),(1878,2488,[(22,590),(598,1163),(1172,1739)]),
     (2497,3107,[(22,590),(598,1163),(1171,1739)])]},
 "B":{"strips":[3,4],"pages":[7],"rows":[
     (9,562,[(15,529),(537,1049),(1057,1571)]),(570,1123,[(15,530),(537,1049),(1057,1571)]),
     (1132,1685,[(15,530)])]}}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def prepare():
    if sha(RAW/"publisher_supplement.zip")!="ea9e3da20f93527cf1047affa61a53d0aac30f4bf2a3fe7c1c522b4ba8d7885c":
        raise ValueError("Publisher supplement changed")
    with ZipFile(RAW/"publisher_supplement.zip") as z:
        if z.read("nutrients-3120123-supplementary.pdf")!=(RAW/"supplement.pdf").read_bytes():
            raise ValueError("PDF differs from original archive")
    OUT.mkdir(exist_ok=False)
    photos = PROCESSED/"photos"
    photos.mkdir(parents=True,exist_ok=False)
    geometry,inputs = [],[]
    with TemporaryDirectory() as folder:
        prefix = Path(folder)/"strip"
        subprocess.run(["pdfimages","-f","6","-l","7","-j",str(RAW/"supplement.pdf"),str(prefix)],check=True)
        for name,plan in FIGURES.items():
            strips = []
            for n in plan["strips"]:
                with Image.open(prefix.with_name(f"strip-{n:03d}.jpg")) as im:
                    strips.append(np.asarray(im.convert("RGB")))
            panel = Image.fromarray(np.concatenate(strips,axis=0))
            for y,(top,bottom,spans) in enumerate(plan["rows"],1):
                for x,(left,right) in enumerate(spans,1):
                    slot=f"{name}{y}{x}"
                    token="img-"+hashlib.sha256(("commercial-photographs-2024/"+slot).encode()).hexdigest()[:12]
                    path=photos/(token+".png")
                    cut=panel.crop((left,top,right,bottom))
                    cut.save(path,compress_level=6)
                    geometry.append({"photo":token,"figure":"S1","page":plan["pages"][0],"panel":name,
                        "row":y,"column":x,"crop_native_xyxy":[left,top,right,bottom],"sha256":sha(path)})
                    inputs.append({"photo":token,"path":str(path.relative_to(ROOT)),"width":cut.width,"height":cut.height,"sha256":sha(path)})
    if len(inputs)!=22 or len({i["sha256"] for i in inputs})!=22:
        raise ValueError("Expected all 22 distinct photographs")
    write(OUT/"images_only.json",sorted(inputs,key=lambda r:r["photo"]))
    write(OUT/"figure_geometry.json",geometry)
    write(OUT/"image_lock.json",{"source_doi":"10.3390/nu16152573","article_open_url":"https://doi.org/10.3390/nu16152573",
        "publisher_archive":"https://mdpi-res.com/d_attachment/nutrients/nutrients-16-02573/article_deploy/nutrients-16-02573-s001.zip",
        "publisher_archive_sha256":sha(RAW/"publisher_supplement.zip"),"pdf_sha256":sha(RAW/"supplement.pdf"),
        "license":"Research article CC BY 4.0, © 2024 authors; publisher supplement linked by the paper. Attribution retained.",
        "source":"Supplementary Figure S1 on pages 6 and 7 is explicitly identified as the 22 photographs captured and uploaded by researchers. "
            "These are reprinted crops from the publisher's JPEG strips, converted once to lossless PNG; original phone file bytes and EXIF are unavailable. "
            "No reshaping, food-cropping, labels, tables, calories or target amount supplied. Photograph boundaries follow printed white gutters.",
        "extraction_sha256":sha(Path(__file__)),"images_sha256":sha(OUT/"images_only.json"),"geometry_sha256":sha(OUT/"figure_geometry.json"),
        "photos":len(inputs)})
    print(OUT/"images_only.json",sha(OUT/"images_only.json"))


if __name__=="__main__":
    prepare()
