"""Resume image-only relative-depth measurements on the frozen DFood-TJ crops."""
import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np
from PIL import Image, ImageOps
import torch

from extract_chinese_portion_features import OUTPUT
from fetch_dfood_portion_images import RAW, ROOT
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import digest_file
from foodcal.chinese_portions import plate_image
from foodcal.plate_depth import DEPTH_DIR, DEPTH_SHA, PlateDepth

EXPERIMENT = OUTPUT / "depth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = EXPERIMENT / "features"
    output.mkdir(parents=True,exist_ok=True)
    protocol = {"source":digest_file(OUTPUT/"feature_protocol.json"), "depth":DEPTH_SHA,
                "code":digest_file(ROOT/"foodcal/plate_depth.py"), "extract":digest_file(Path(__file__)),
                "config":digest_file(DEPTH_DIR/"config.json"), "processor":digest_file(DEPTH_DIR/"preprocessor_config.json"),
                "scope":"Single detected plate ellipse; ViT-S relative depth without a metric reference."}
    path = EXPERIMENT/"features.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Depth extraction protocol changed")
    if not path.exists():
        path.write_text(json.dumps(protocol,indent=2)+"\n")
    keys = {r["id"] for r in json.loads((DATASET/"photos.json").read_text())}
    missing = {key for key in keys if not (output/(key+".npy")).exists()}
    model = PlateDepth("mps" if torch.backends.mps.is_available() else "cpu")
    while missing:
        ready = sorted(key for key in missing if (OUTPUT/"features"/(key+".npz")).exists())
        if not ready:
            if not args.watch:
                break
            sleep(15)
            continue
        for start in range(0,len(ready),6):
            batch = ready[start:start+6]
            boxes, sizes, images, selected, results = [], [], [], [], {}
            for key in batch:
                with np.load(OUTPUT/"features"/(key+".npz")) as ref:
                    box = ref["plate"].tolist()
                    if not box:
                        results[key] = np.empty(0,dtype=np.float32)
                        continue
                    photo = RAW/"photos"/(key+".png")
                    if digest_file(photo) != str(ref["source_sha"]):
                        raise ValueError("Changed source photo")
                    with Image.open(photo) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                    images.append(plate_image(image,box))
                    sizes.append(image.size)
                    boxes.append(box)
                    selected.append(key)
            if selected:
                results.update(zip(selected,model.extract(images, boxes, sizes),strict=True))
            for key, values in results.items():
                path = output/(key+".npy")
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp,values)
                tmp.replace(path)
                missing.remove(key)
            if (len(keys)-len(missing))//100 != (len(keys)-len(missing)-len(batch))//100:
                print(f"Depth {len(keys)-len(missing)}/{len(keys)}",flush=True)
    print(f"Prepared {len(keys)-len(missing)}/{len(keys)}",flush=True)


if __name__ == "__main__":
    main()
