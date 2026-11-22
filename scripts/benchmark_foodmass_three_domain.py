"""Replay the published three-domain Foodmass-transfer ensemble on DFood-TJ RGB."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pickletools import genops
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests
import torch

from benchmark_public_plate_weights import checked, image_for, normalized, selection
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from train_chinese_portion_menu import error_stats, read

OUT = ROOT/"runs/chinese_portion_study_v2/foodmass_three_domain"
BASE = "https://github.com/yongshenglian/foodmass-transfer/releases/download/v1.0/"
SIZE = 352551054
HASHES = (
    "36ae81039ba6674305a0abc339408e21701673f0ce44d4e88395d4588d544780",
    "fcb696766e513c5ebff6ca4d8277f7fd1473477bdf307ef9d5fc94de6d7566b8",
    "582609051e2897f91ce9874f9198a82834010b5409674e1fb9b18b747f6c78cb",
    "bd3598a001647b145002818c00a0345d055910725aba494441f7866379182fff",
    "23f5ab472ac74c8f8d8dc1e9a514caa3f4cbbe3a0fd9db055258f8b06bd5d1d2",
)


def model_path(fold):
    return OUT/f"joint3_base_fold{fold}.pt"


def download(fold):
    destination = model_path(fold)
    if destination.is_file():
        if digest_file(destination) != HASHES[fold]:
            raise ValueError("Changed public fold checkpoint")
        return
    part = destination.with_suffix(".part")
    start = part.stat().st_size if part.exists() else 0
    if start > SIZE:
        raise ValueError("Partial checkpoint too large")
    with requests.Session() as client:
        while start < SIZE:
            stop = min(start + 4*1024**2, SIZE) - 1
            for attempt in range(8):
                try:
                    with client.get(BASE+destination.name, params={"part":start}, headers={
                            "Range":f"bytes={start}-{stop}", "Accept-Encoding":"identity"}, timeout=(10,35)) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{SIZE}":
                            raise ValueError("Unverified release byte range")
                        data = response.content
                        if len(data) != stop-start+1:
                            raise ValueError("Truncated release byte range")
                    break
                except (requests.RequestException, ValueError) as error:
                    if attempt == 7:
                        raise RuntimeError(f"Public fold {fold} unavailable at byte {start}") from None
                    sleep(min(10, 2**attempt))
            with part.open("ab") as stream:
                if stream.tell() != start:
                    raise OSError("Fold modified while downloading")
                stream.write(data)
            start = stop+1
            if start//(64*1024**2) != (start-len(data))//(64*1024**2):
                print(f"Fold {fold} downloaded {start}/{SIZE}",flush=True)
    if digest_file(part) != HASHES[fold]:
        raise ValueError("Published checkpoint hash mismatch")
    part.rename(destination)
    print(f"Fold {fold} verified",flush=True)


def fold_model(fold, device):
    path = model_path(fold)
    if digest_file(path) != HASHES[fold]:
        raise ValueError("Changed public fold checkpoint")
    from torch import nn
    from transformers import Dinov2Config, Dinov2Model
    # The published file includes pandas training tables after the weights. Inspect the
    # pinned pickle structure to omit that top-level key before the restricted weights loader.
    with TemporaryDirectory(dir=OUT) as tmp, ZipFile(path) as source:
        safe = Path(tmp)/"weights.pt"
        metadata, = (n for n in source.namelist() if n.endswith("/data.pkl"))
        payload=source.read(metadata)
        ops=list(genops(payload))
        i, = (i for i, (op,value,_) in enumerate(ops) if op.name=="BINUNICODE" and value=="args")
        if (ops[0][0].name!="PROTO" or ops[4][1]!="state_dict" or ops[i-3][1]!="n_side"
                or ops[i-1][0].name not in {"BININT","BININT1","BININT2"} or ops[-2][0].name!="SETITEMS"):
            raise ValueError("Unexpected released checkpoint structure")
        with ZipFile(safe,"x") as target:
            for name in source.namelist():
                if name==metadata:
                    target.writestr(name,payload[:ops[i][2]]+b"u.")
                else:
                    with source.open(name) as src,target.open(name,"w") as dst:
                        copyfileobj(src,dst,1024**2)
        record=torch.load(safe,map_location="cpu",weights_only=True)
    state=record["state_dict"]
    config_path=checked("transfer_dino_config.json","f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70")
    conf=Dinov2Config.from_json_file(str(config_path))
    width=2*conf.hidden_size
    model=nn.Module()
    model.backbone=Dinov2Model(conf)
    model.side=nn.Sequential(nn.Linear(record["n_side"],128),nn.GELU())
    model.trunk=nn.Sequential(nn.Linear(width+128,512),nn.GELU(),nn.Dropout(.2))
    model.residual=nn.Linear(512,1)
    model.volume=nn.Linear(width,1)
    projections={"q_proj":"attention.query","k_proj":"attention.key","v_proj":"attention.value","o_proj":"output.dense"}
    mapped={}
    for key,tensor in state.items():
        for new,old in projections.items():
            key=key.replace(f".attention.{new}.",f".attention.{old}.")
        if key in mapped:
            raise ValueError("Ambiguous published backbone keys")
        mapped[key]=tensor
    model.load_state_dict(mapped,strict=True)
    return model.eval().to(device)


def predict(model,pixels):
    features=model.backbone(pixel_values=pixels).last_hidden_state
    tokens=torch.cat([features[:,0],features[:,1:].mean(1)],dim=1)
    side=model.side(pixels.new_zeros((len(pixels),model.side[0].in_features)))
    return model.residual(model.trunk(torch.cat([tokens,side],dim=1))).flatten()


def dfood():
    rows = selection("development")
    return [{"photo":r["id"],"group":r["patient_group"],"actual":r["grams"]} for r in rows]


def evaluate(stage):
    if stage == "development":
        rows = dfood()
    else:
        manifest = read(OUT/"external_manifest.json")
        rows = manifest["photos"]
    protocol = {"role":stage,"photos":rows,"source":BASE,"hashes":list(HASHES),
                "recipe":"RGB, bicubic 448x336, ImageNet normalization, side features zero, mean log mass and clamp 10 to 1500 g",
                "implementation":digest_file(Path(__file__))}
    lock = OUT/(stage+"_protocol.json")
    if lock.is_file() and read(lock) != protocol:
        raise ValueError("Benchmark inputs changed")
    if not lock.is_file():
        write_json(lock,protocol)
    logs = []
    with torch.inference_mode():
        for fold in range(5):
            cache = OUT/(stage+f"_fold{fold}.json")
            if cache.is_file():
                logs.append(read(cache))
                continue
            mdl = fold_model(fold,"mps")
            results = {}
            for row in rows:
                photo = row["photo"]
                if stage == "development":
                    rgb = image_for(photo)
                else:
                    path = ROOT/row["path"]
                    if digest_file(path) != row["sha256"]:
                        raise ValueError("FPB photo changed")
                    with Image.open(path) as source:
                        rgb = source.convert("RGB")
                pixels = normalized(rgb,(448,336),Image.Resampling.BICUBIC).to("mps")
                value = float(predict(mdl,pixels).item())
                if not np.isfinite(value):
                    raise ValueError("Non-finite checkpoint output")
                results[photo] = value
            write_json(cache,results)
            logs.append(results)
            del mdl
            torch.mps.empty_cache()
            print(stage,"fold",fold+1,"of 5",flush=True)
    for row in rows:
        row["estimated_grams"] = float(np.clip(np.exp(np.mean([result[row["photo"]] for result in logs])),10,1500))
    metrics = error_stats(np.array([r["actual"] for r in rows]),np.array([r["estimated_grams"] for r in rows]),
                          np.array([r["group"] for r in rows]))
    write_json(OUT/(stage+".json"),{"protocol_sha256":digest_file(lock),"metrics":metrics,"rows":rows})
    print(metrics,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("download","development","external"))
    args = cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == "download":
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(download,range(5)))
    else:
        evaluate(args.stage)
