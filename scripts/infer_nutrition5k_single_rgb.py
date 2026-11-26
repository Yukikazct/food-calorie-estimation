"""Estimate a specified Nutrition5k ingredient on one photograph with the corrected trained head."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch
from transformers import AutoModel

from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import DINO, ROOT, digest, read, rgb, write_new
from rebuild_nutrition5k_single_rgb_features import OUT, SRC, stamp
from study_named_rgb_mass import NamedPool
from study_nutrition5k_named_mass_share import PortionModel


def load_model(device):
    spec = read(OUT / "model.json")
    proto = read(OUT / "protocol.json")
    if digest(OUT / "head.safetensors") != spec["head_sha256"] or digest(OUT / "selection.json") != spec["selection_sha256"]:
        raise ValueError("Corrected head or selection has changed")
    for path in (DINO/"model.safetensors",DINO/"config.json",ROOT/"foodcal/dino_patch_features.py",
                 ROOT/"scripts/study_nutrition5k_named_mass_share.py"):
        if digest(path) != proto["source_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Model dependency differs from frozen version: {path.name}")
    state = load_file(str(OUT / "head.safetensors"))
    net = PortionModel(state["base"].numpy(),state["frac"].sigmoid().numpy(),spec["total_anchor_g"],spec["use_total"])
    net.load_state_dict(state,strict=True)
    encoder = AutoModel.from_pretrained(DINO,local_files_only=True).to(device).eval()
    return spec, net.to(device).eval(), encoder


@torch.inference_mode()
def one(image, encoder, net, device):
    token = encode_single_rgb_batch([image],encoder,device,validate=True).astype(np.float32)
    t = torch.from_numpy(token).to(device)
    return net(t)[0][0].cpu().numpy(), t


def predict(path, target, device):
    spec, net, encoder = load_model(device)
    target = target.casefold().strip()
    if target not in spec["names"]:
        raise ValueError(f"No trained target named '{target}'. Run 'names' to see available names.")
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    values,_ = one(image,encoder,net,device)
    return {"target_name":target,"estimated_grams":float(values[spec["names"].index(target)]),
            "model":spec["method"],"source_sha256":digest(path),"device":device,"research_estimate":True,
            "requires_confirmation":True}


def lock_singleton_replay():
    from study_nutrition5k_single_rgb_mass import fit_pool, load_inputs

    lock = read(OUT / "prediction_lock.json")
    assert lock["predictions_sha256"] == digest(OUT / "predictions.json")
    trained, net, encoder = load_model("mps")
    train, names, ids, photos, tokens, grams, _ = load_inputs(use_query=True)
    assert names == trained["names"]
    fit = np.arange(len(train))
    held = np.arange(len(train), len(photos))
    snapshots = []

    def capture(module, args, result):
        if isinstance(module,NamedPool) and not module.training:
            if not snapshots:
                snapshots.append(module)
    # The baseline learns 24 epochs even though its routine also returns an 8-epoch checkpoint.
    # Keep the model object so the final parameters after all 24 epochs are used for raw-image inference.
    with torch.nn.modules.module.register_module_forward_hook(capture):
        pool, prior = fit_pool(tokens,grams,train,fit,held,ids)
    baseline, = snapshots
    baseline.eval()
    by_photo = defaultdict(list)
    for r in read(OUT / "predictions.json"):
        by_photo[r["photo"]].append(r)
    delta, rows = [], []
    with torch.inference_mode():
        for index in held:
            p = photos[index]
            candidate, vector = one(rgb(p,"nutrition5k"),encoder,net,"mps")
            old = (torch.from_numpy(prior).to("mps") * baseline(vector)[0][0].exp()).cpu().numpy()
            for r in by_photo[p["photo"]]:
                k = ids[r["name"]]
                assert abs(float(pool[index-len(train),k])-r["pool_24"]) <= .001
                row = dict(r,candidate=float(candidate[k]),pool_24=float(old[k]))
                delta.append([abs(row[m]-r[m]) for m in ("candidate","pool_24")])
                rows.append(row)
    maximum = np.max(delta,axis=0)
    assert len(rows) == 90 and len(by_photo)==30 and max(maximum) <= .1
    write_new(OUT/"single_rgb_predictions.json",rows)
    write_new(OUT/"single_rgb_lock.json",{"utc":stamp(),"inference":"one raw input image per encoder, no batching across photos; validated against manual CPU per-image 2x2 pool",
        "photos":len(by_photo),"queries":len(rows),"model":trained["method"],"head_sha256":trained["head_sha256"],
        "code_sha256":digest(Path(__file__)),"fit_lock_sha256":digest(OUT/"prediction_lock.json"),
        "predictions_sha256":digest(OUT/"single_rgb_predictions.json"),
        "candidate_max_abs_difference_vs_corrected_batched_g":float(maximum[0]),
        "pool_24_max_abs_difference_vs_corrected_batched_g":float(maximum[1]),"scoring_labels_read":False})
    print("Single-image predictions locked",maximum,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="phase",required=True)
    cmd.add_parser("names")
    cmd.add_parser("lock-replay")
    query = cmd.add_parser("predict")
    query.add_argument("image",type=Path)
    query.add_argument("ingredient")
    query.add_argument("--device",choices=("cpu","mps"),default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "names":
        print("\n".join(read(OUT/"model.json")["names"]))
    elif args.phase == "lock-replay":
        lock_singleton_replay()
    else:
        try:
            result = predict(args.image,args.ingredient,args.device)
        except (ValueError,OSError) as exc:
            parser.exit(2,f"{exc}\n")
        print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
