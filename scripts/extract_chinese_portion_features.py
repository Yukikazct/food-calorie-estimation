"""Freeze image-only inputs, online-model baselines and plate crops while source photos arrive."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import sleep
from zlib import crc32

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import efficientnet_b0
from transformers import ChineseCLIPModel, Dinov2Model

from fetch_dfood_portion_images import RAW, ROOT, source_directory
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import difference_hash, digest_file
from foodcal.chinese_portions import CLIP_SHA, DINO_SHA, PlateLocator, encoder_tokens, plate_box, plate_image
from foodcal.mass import load_mass_checkpoint, mass_transform

OUTPUT = ROOT / "runs/chinese_portion_study_v1"
PUBLIC = ROOT / "runs/chinese_portion_sources_v1/nutrition5k_model"
PUBLIC_SHA = "0c8dc82ccff5c101aef88d041b8d93a272c620f88100d77cf8a634b991d0b888"


def baseline(device):
    path = PUBLIC/"nutrition5k_model.pth"
    if digest_file(path) != PUBLIC_SHA:
        raise ValueError("Public EfficientNet weights changed")
    network = efficientnet_b0(weights=None)
    network.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(1280,256), nn.ReLU(), nn.Linear(256,5))
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not all(key.startswith("backbone.") for key in state):
        raise ValueError("Unexpected checkpoint")
    network.load_state_dict({k.removeprefix("backbone."):v for k,v in state.items()}, strict=True)
    columns = json.loads((PUBLIC/"target_columns.json").read_text())
    stats = json.loads((PUBLIC/"target_stats.json").read_text())
    return network.eval().to(device), columns.index("mass"), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Wait for verified missing source photos")
    args = parser.parse_args()
    output = OUTPUT/"features"
    output.mkdir(parents=True, exist_ok=True)
    clip_dir, dino_dir = ROOT/"models/chinese-clip-vit-base-patch16", ROOT/"models/dinov2-small"
    if digest_file(clip_dir/"pytorch_model.bin") != CLIP_SHA or digest_file(dino_dir/"model.safetensors") != DINO_SHA:
        raise ValueError("Image encoder weights differ")
    protocol = {"photos_sha256":digest_file(DATASET/"photos.json"), "encoder_script":digest_file(Path(__file__)),
                "visual_code":digest_file(ROOT/"foodcal/chinese_portions.py"), "public_mass_model":PUBLIC_SHA,
                "public_stats":digest_file(PUBLIC/"target_stats.json"), "public_columns":digest_file(PUBLIC/"target_columns.json"),
                "public_inference_assumptions":"EfficientNet-B0, ReLU head, ImageNet RGB normalization, full-frame square resize; standardized targets from card files. Publisher did not release a full inference recipe.",
                "existing_mass":digest_file(ROOT/"models/food_mass/best.pt"), "clip":CLIP_SHA,"dino":DINO_SHA,
                "locator":digest_file(ROOT/"models/grounding-dino-tiny/model.safetensors"),
                "scope":"Class-agnostic frozen visual features, entire plate ellipse only. No image receives a manual target box."}
    frozen = OUTPUT/"feature_protocol.json"
    if frozen.exists() and json.loads(frozen.read_text()) != protocol:
        raise ValueError("Feature protocol changed; choose a separate run")
    if not frozen.exists():
        frozen.write_text(json.dumps(protocol,indent=2)+"\n")
    _, entries, _ = source_directory()
    checks = {Path(e.filename).stem:e.CRC for e in entries if e.filename.endswith(".png")}
    rows = json.loads((DATASET/"photos.json").read_text())
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    dino = Dinov2Model.from_pretrained(dino_dir, local_files_only=True).to(device).eval()
    clip = ChineseCLIPModel.from_pretrained(clip_dir, local_files_only=True).to(device).eval()
    detector = PlateLocator(device=device)
    existing, _ = load_mass_checkpoint(ROOT/"models/food_mass/best.pt", device)
    existing.eval()
    public, mass_index, stats = baseline(device)
    process = mass_transform()
    todo = {r["id"] for r in rows if not (output/(r["id"]+".npz")).exists()}
    while todo:
        available = sorted(k for k in todo if (RAW/"photos"/(k+".png")).exists())
        if not available:
            if not args.watch:
                break
            sleep(15)
            continue
        for pos in range(0,len(available),8):
            keys = available[pos:pos+8]
            images, boxes, records = [], [], []
            for k in keys:
                raw = (RAW/"photos"/(k+".png")).read_bytes()
                if crc32(raw) != checks[k]:
                    raise ValueError("Source CRC mismatch: "+k)
                with Image.open(BytesIO(raw)) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
                boxes.append(plate_box(images[-1],detector))
                records.append({"source_sha":sha256(raw).hexdigest(), "dhash":f"{difference_hash(images[-1]):016x}",
                                "size":images[-1].size, "plate":np.array(boxes[-1] or [],np.float32)})
            with torch.inference_mode():
                batch = torch.stack([process(im) for im in images]).to(device)
                known = existing(batch).cpu().tolist()
                ref = (public(batch)[:,mass_index]*stats["std"]["mass"]+stats["mean"]["mass"]).cpu().tolist()
                valid = [i for i,box in enumerate(boxes) if box is not None]
                if valid:
                    views = [plate_image(images[i],boxes[i]) for i in valid]
                    for name,model in (("dino",dino),("clip",clip)):
                        features = encoder_tokens(model,views,name).float().cpu().numpy()
                        if not np.isfinite(features).all():
                            raise ValueError("Nonfinite image features")
                        for i,feat in zip(valid,features,strict=True):
                            records[i][name] = feat.astype(np.float16)
            for k,record,old,new in zip(keys,records,known,ref,strict=True):
                path = output/(k+".npz")
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp,**record,deployed_total=old,public_total=new)
                tmp.replace(path)
                todo.remove(k)
            if (len(rows)-len(todo)) // 100 != (len(rows)-len(todo)-len(keys)) // 100:
                print(f"Extracted {len(rows)-len(todo)}/{len(rows)}",flush=True)
    print(f"Prepared {len(rows)-len(todo)} of {len(rows)}",flush=True)


if __name__ == "__main__":
    main()
