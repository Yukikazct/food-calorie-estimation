"""Reproduce two published whole-plate estimators on DFood-TJ development photos."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.transforms import functional as vision

from fetch_dfood_portion_images import RAW, ROOT
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import digest_file
from train_chinese_portion_menu import STUDY, error_stats, read, role

SOURCES = ROOT / "runs/chinese_portion_sources_v1"
OUT = STUDY.parent / "published"
FOLD_HASHES = (
    "09b125589056144b41a9df821707a547ca7ba62c77aed48110883a5738d6683f",
    "a47776e0bdd5947632dad4f8666782d9c20697f3a5c1832f3cd8372c8b5c4201",
    "54ac43e9daf30554f62ae6945ff96dc846f14a7374c00a4bf62da7451218fa42",
    "8dc1f2d39a8cbac5e51ac2eb3ed764b7e08e2514f1e5dbf2c433fb26799661f4",
    "998de81f5674a908648cf1b0655969f2064ef15c77284c98a1fd9b33d67d7735",
)
OMNI_REV = "6315061f6766ba691683168e3d18ea06411ab619"


def checked(relative, expected):
    path = SOURCES / relative
    if digest_file(path) != expected:
        raise ValueError(f"Public artifact digest mismatch: {relative}")
    return path


def normalized(image, size, resampling):
    pixels = vision.to_tensor(image.resize(size, resampling))
    return vision.normalize(pixels, [.485, .456, .406], [.229, .224, .225]).unsqueeze(0)


class TransferNet(nn.Module):
    """Released Nutrition5k-only DINOv2-base network, with zeroed side inputs."""
    def __init__(self, state, vocab):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        config_path = checked("transfer_dino_config.json", "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70")
        config = Dinov2Config.from_json_file(str(config_path))
        self.backbone = Dinov2Model(config)
        width = config.hidden_size * 2
        self.side = nn.Sequential(nn.Linear(len(vocab) + 3, 128), nn.GELU())
        self.trunk = nn.Sequential(nn.Linear(width + 128, 512), nn.GELU(), nn.Dropout(.2))
        self.residual = nn.Linear(512, 1)
        self.volume = nn.Linear(width, 1)
        # Transformers 5 renamed the four DINOv2 linear projections. Only names
        # differ for these tensors in the project's fixed Transformers 4 runtime.
        names = {"q_proj":"attention.query", "k_proj":"attention.key",
                 "v_proj":"attention.value", "o_proj":"output.dense"}
        mapped = {}
        for key, tensor in state.items():
            for new, local in names.items():
                key = key.replace(f".attention.{new}.", f".attention.{local}.")
            if key in mapped:
                raise ValueError("Ambiguous DINOv2 projection mapping")
            mapped[key] = tensor
        self.load_state_dict(mapped, strict=True)

    def forward(self, rgb):
        tokens = self.backbone(pixel_values=rgb).last_hidden_state
        image = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)
        side = rgb.new_zeros((len(rgb), self.side[0].in_features))
        return self.residual(self.trunk(torch.cat([image, self.side(side)], dim=1))).flatten()


def load_fold(index, device):
    path = checked(f"transfer_stage_b_fold{index}.pt.part", FOLD_HASHES[index])
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if ck["target"] != "log_mass" or ck.get("n_nutr", 0) != 0:
        raise ValueError("Unexpected public transfer target or nutrients")
    return TransferNet(ck["state_dict"], ck["vocab"]).to(device).eval()


class OmniFood:
    def __init__(self, device, package):
        import matplotlib
        from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor
        self.device = device
        self.colors = matplotlib.colormaps["Spectral_r"]
        directory = SOURCES / "depth-anything-v2-large"
        checked(directory / "model.safetensors", "4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9")
        checked(directory / "config.json", "0ceca59ffa2350fb7c19e4565e2e5d28e2d491ec296ba91ab8c779474f9a7458")
        checked(directory / "preprocessor_config.json", "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84")
        self.depth = DepthAnythingForDepthEstimation.from_pretrained(directory, local_files_only=True).to(device).eval()
        self.processor = DPTImageProcessor.from_pretrained(directory, local_files_only=True)
        source = checked("omni_code.zip", "9719d20715a27b88957cb97afcb8534e395f00e4be6511155872dd3a40b7c25e")
        wheel = checked("timm-1.0.22-py3-none-any.whl", "888981753e65cbaacfc07494370138b1700a27b1f0af587f4f9b47bc024161d0")
        # Only the inference modules imported by the authors' test.py are needed.
        names = ("model/__init__.py", "model/convnext1.py", "model/myswinb.py", "model/dual_swin_convnext.py",
                 "modules/__init__.py", "modules/AFPN.py", "modules/adapter.py", "modules/fusion.py")
        with ZipFile(source) as archive:
            for name in names:
                body = archive.read("OmniFood8K-food-" + OMNI_REV + "/" + name).decode("utf-8")
                if name == "model/dual_swin_convnext.py":
                    # This released FFT implementation never calls the wavelet library.
                    body = body.replace("from pytorch_wavelets import DTCWTForward, DTCWTInverse", "")
                path = package / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(body)
        sys.path[:0] = [str(package), str(wheel)]
        from model.convnext1 import convnext_small
        from model.myswinb import SwinTransformer
        from model.dual_swin_convnext import FusionNet_3Branch_UNet_FFT
        from modules.adapter import DepthAdapterV4
        from modules.fusion import FeatureFusionNetwork222_Mask
        path = checked("omni_ckpt_best.pth.part", "b5d80774006d96af92935f7f4d6698004e4717944bbcc587edb00a6f99bb2c6e")
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.networks = {"net": SwinTransformer(), "net2": convnext_small(pretrained=False, in_22k=False),
                         "adapter": DepthAdapterV4(in_ch=3, base_ch=32), "net_cat": FusionNet_3Branch_UNet_FFT(),
                         "pre_net2": FeatureFusionNetwork222_Mask(dropout=.1)}
        for key, model in self.networks.items():
            model.load_state_dict(ck[key], strict=True)
            model.eval().to(device)

    @torch.inference_mode()
    def __call__(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        prediction = self.depth(pixel_values=inputs.pixel_values.to(self.device)).predicted_depth
        depth = nn.functional.interpolate(prediction.unsqueeze(1).cpu(), size=(image.height, image.width),
                                          mode="bilinear", align_corners=True)[0, 0].numpy()
        span = float(np.ptp(depth))
        if not np.isfinite(depth).all() or span <= 0:
            raise ValueError("No finite relative-depth range")
        quantized = ((depth - depth.min()) * (255 / span)).astype(np.uint8)
        palette = Image.fromarray((self.colors(quantized)[:, :, :3] * 255).astype(np.uint8))
        rgb, rgbd = [normalized(im, (384,384), Image.Resampling.BILINEAR).to(self.device) for im in (image, palette)]
        nets = self.networks
        rgb_features = nets["net"](rgb)[1:]
        depth_features = nets["net2"](nets["adapter"](rgbd))
        fused = nets["net_cat"](rgb_features, depth_features)
        return float(nets["pre_net2"](*fused).item())


def image_for(key):
    with Image.open(RAW / "photos" / (key + ".png")) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


def selection(stage):
    photos = read(DATASET / "photos.json")
    if stage == "smoke":
        return [next(r for r in photos if role(r["patient_group"]) == "train" and
                     (RAW / "photos" / (r["id"] + ".png")).is_file())]
    # Compare on exactly the plate-located development photos used for the primary baselines.
    ids = set(read(STUDY / "splits.json")["development"])
    rows = []
    for row in photos:
        if row["id"] in ids:
            with np.load(STUDY.parent / "features" / (row["id"] + ".npz")) as features:
                if features["plate"].size:
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("omni", "transfer"))
    parser.add_argument("stage", choices=("smoke", "development"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    directory = OUT / (args.model + "_" + args.stage + "_" + args.device)
    directory.mkdir(exist_ok=True)
    sources = selection(args.stage)
    ids = [r["id"] for r in sources]
    protocol = {"stage":args.stage, "device":args.device, "photo_ids":ids, "implementation":digest_file(Path(__file__)),
                "model":args.model, "targets":"weighed total of all names on plate, grams",
                "omni":"Authors' mass head; predicted depth from V2-Large HF, 518 processor, Spectral_r alone, original image aspect ratio.",
                "transfer":"Five released Nutrition5k-only fold models. Zero side vector, geometric mean mass clipped to [10,1500]."}
    lock = directory / "protocol.json"
    if lock.exists() and read(lock) != protocol:
        raise ValueError("Benchmark protocol changed")
    if not lock.exists():
        lock.write_text(json.dumps(protocol, indent=2) + "\n")
    folds = range(5) if args.model == "transfer" else [0]
    predictions = defaultdict(list)
    with TemporaryDirectory() as package, torch.inference_mode():
        for fold in folds:
            dest = directory / f"fold{fold}.jsonl"
            saved = {r["photo"]: r["value"] for r in (json.loads(line) for line in dest.read_text().splitlines())} if dest.exists() else {}
            model = None
            for i, key in enumerate(ids):
                if key not in saved:
                    if model is None:
                        model = load_fold(fold, args.device) if args.model == "transfer" else OmniFood(args.device, Path(package))
                    image = image_for(key)
                    if args.model == "transfer":
                        value = float(model(normalized(image, (448,336), Image.Resampling.BICUBIC).to(args.device)).item())
                    else:
                        value = model(image)
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite public model output")
                    with dest.open("a") as stream:
                        stream.write(json.dumps({"photo":key, "value":value}) + "\n")
                    saved[key] = value
                predictions[key].append(saved[key])
                if (i+1) % 50 == 0:
                    print(args.model, fold, i+1, "/", len(ids), flush=True)
            del model
            if args.device == "mps":
                torch.mps.empty_cache()
    grams = [float(np.clip(np.exp(np.mean(predictions[k])),10,1500)) if args.model == "transfer" else predictions[k][0] for k in ids]
    result = {"photos":len(ids), "predictions":dict(zip(ids,grams,strict=True))}
    if args.stage == "development":
        result["metrics"] = error_stats(np.array([r["grams"] for r in sources]),np.array(grams),np.array([r["patient_group"] for r in sources]))
    (directory/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result.get("metrics", {"smoke":grams}))


if __name__ == "__main__":
    main()
