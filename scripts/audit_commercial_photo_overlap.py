"""Check the 22 published crops against available project training images without reading external reference answers."""

import csv
import json
from pathlib import Path

from PIL import Image,ImageOps
from prepare_dishseg_pilot import difference_hash
from prepare_nutrients_2024_commercial_photos import ROOT,OUT,sha,write


def index():
    datasets = {}
    for name,path in (("dfood_mixed","runs/named_rgb_grams_v1/dfood/train.json"),("cafe1_energy","runs/named_rgb_grams_v1/nutrition5k/train.json"),
                      ("dfood_single","runs/dfood_single_dish_views_v1/singleton_train.json")):
        rows = json.loads((ROOT/path).read_text())
        if name=="dfood_single":
            imgs = [(ROOT/"data/raw/dfood_tj_v3/portion_food_v1/photos"/(r["photo"]+".png"),r["image_sha256"]) for r in rows]
        else:
            imgs=[(ROOT/r["path"],r["image_sha256"]) for r in rows]
        datasets[name] = (ROOT/path,dict(imgs))
    for name,path in (("food101_ten","data/processed/food101_10_clean_v2/manifest.csv"),("nutrition5k_mass","data/processed/nutrition5k_mass_v1/manifest.csv"),
                      ("fpb_instances","data/processed/fpb_instance_mass_v3/records.jsonl")):
        f=ROOT/path
        with f.open() as src:
            rows = csv.DictReader(src) if f.suffix==".csv" else (json.loads(x) for x in src)
            imgs = {}
            for r in rows:
                if r["split"]!="train":
                    continue
                img = (f.parent if name=="food101_ten" else ROOT)/r["image_path"]
                imgs[img.resolve()] = r.get("sha256",r.get("image_sha256"))
        datasets[name] = (f,imgs)
    return datasets


def main():
    queries = json.loads((OUT/"images_only.json").read_text())
    qhash = {}
    for r in queries:
        with Image.open(ROOT/r["path"]) as im:
            qhash[r["photo"]] = difference_hash(im)
    pairs = sorted(((h^qhash[j]).bit_count(),i,j) for i,h in qhash.items() for j in qhash if i<j)
    result = {"within_figure":{"minimum_dhash_hamming":pairs[0][0],"pairs_at_or_below_five":sum(p[0]<=5 for p in pairs)},
              "compared_training_only":{}}
    cache = {}
    q_sha = {r["sha256"] for r in queries}
    for name,(manifest,files) in index().items():
        mind = 65
        close = []
        for f,expected in files.items():
            if f not in cache:
                if sha(f)!=expected:
                    raise ValueError(f"Changed training source {f}")
                with Image.open(f) as im:
                    cache[f] = difference_hash(ImageOps.exif_transpose(im))
            h = cache[f]
            for photo,ref in qhash.items():
                distance=(ref^h).bit_count()
                mind=min(mind,distance)
                if distance<=5:
                    close.append({"query":photo,"training_sha256":expected,"distance":distance})
        result["compared_training_only"][name] = {"unique_images":len(files),"manifest_sha256":sha(manifest),"exact_bytes":len(q_sha & set(files.values())),
            "minimum_dhash_hamming":mind,"all_pairs_with_hamming_at_most_five":close}
        print("identity check",name,len(files),mind,len(close),flush=True)
    result.update({"method":"SHA256 of local training images and 64-bit grayscale adjacent-column dHash after EXIF correction, "
        "one common implementation for source images and publisher crops. This checks the listed training collections and visible "
        "near-duplicates at Hamming <=5. Commercial training, foundation pretraining and other unreleased training images cannot be screened.",
        "unique_training_paths":len(cache),"images_lock":sha(OUT/"image_lock.json"),"code_sha256":sha(Path(__file__))})
    write(OUT/"training_overlap.json",result)


if __name__=="__main__":
    main()
