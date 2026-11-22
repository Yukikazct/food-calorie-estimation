"""Patient-disjoint 94-dish multi-label tray classifier on DFood-TJ.

Development selects the epoch; held-out is evaluated exactly once after the
checkpoint is frozen.  This is a menu-restricted product experiment, not a
claim of open-world Chinese dish recognition.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "data/processed/chinese_portions_v2/photos.json"
MENU = ROOT / "data/processed/chinese_portions_v2/menu.json"
SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
IMAGES = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
WEIGHTS = ROOT / "models/pretrained/mobilenet_v3_small-047dcff4.pth"
OUT = ROOT / "runs/dfood_multilabel_v1"
SIZE = 256
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def read(path):
    return json.loads(Path(path).read_text())


def letterbox(path):
    with Image.open(path) as image:
        image = ImageOps.pad(image.convert("RGB"), (SIZE, SIZE), color=(0, 0, 0))
        return np.asarray(image, dtype=np.uint8)


def load_cache(ids):
    cache_path = OUT / "cache_256_uint8.npy"
    index_path = OUT / "cache_index.json"
    if cache_path.is_file() and index_path.is_file():
        index = read(index_path)
        if index.get("ids") == ids and index.get("size") == SIZE:
            return np.load(cache_path, mmap_mode="r")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8,
                                      shape=(len(ids), SIZE, SIZE, 3))
    for i, identifier in enumerate(ids, 1):
        cache[i - 1] = letterbox(IMAGES / (identifier + ".png"))
        if i % 250 == 0:
            print(json.dumps({"cached": i, "seconds": round(time.time() - started, 1)}), flush=True)
    cache.flush()
    index_path.write_text(json.dumps({"ids": ids, "size": SIZE, "source": str(IMAGES),
                                      "seconds": round(time.time() - started, 1)}))
    return np.load(cache_path, mmap_mode="r")


def labels_for(rows, codes):
    y = np.zeros((len(rows), len(codes)), np.float32)
    lookup = {code: j for j, code in enumerate(codes)}
    for i, row in enumerate(rows):
        for portion in row["portions"]:
            y[i, lookup["dfood_%03d" % portion["food_id"]]] = 1.0
    return y


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def batch(cache, y, cache_indices, target_indices, device, train):
    x = torch.from_numpy(np.asarray(cache[cache_indices])).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    x = normalize(x)
    if train:
        flip = torch.rand(len(target_indices), device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), torch.flip(x, dims=[3]), x)
        gain = 0.9 + 0.2 * torch.rand(len(target_indices), 1, 1, 1, device=device)
        x = (x * gain).clamp(-3.0, 3.0)
    return x, torch.from_numpy(y[target_indices]).to(device)


def metrics(y, scores, k):
    y = y.astype(bool)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    hit = np.take_along_axis(y, order, axis=1)
    return {"topk": k, "hits": int(hit.sum()), "targets": int(y.sum()),
            "recall": float(hit.sum() / max(1, y.sum())),
            "precision": float(hit.sum() / max(1, order.size)),
            "images_all_hit": float(hit.all(axis=1).mean()),
            "images_any_hit": float(hit.any(axis=1).mean())}


def predict(model, cache, y, device, cache_indices):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(y), 64):
            local = np.arange(start, min(start + 64, len(y)))
            x, _ = batch(cache, y, cache_indices[local], local, device, False)
            outputs.append(torch.sigmoid(model(x)).cpu())
    return torch.cat(outputs).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1

    OUT.mkdir(parents=True, exist_ok=True)
    photos = {row["id"]: row for row in read(PHOTOS)}
    menu = read(MENU)
    codes = ["dfood_%03d" % row["id"] for row in menu]
    names = {code: row["name"] for code, row in zip(codes, menu, strict=True)}
    splits = read(SPLITS)
    ids = splits["train"] + splits["development"] + splits["held_out"]
    cache = load_cache(ids)
    if args.cache_only:
        print(json.dumps({"cached": len(ids), "shape": list(cache.shape)}), flush=True)
        return
    offset = {"train": 0, "development": len(splits["train"]),
              "held_out": len(splits["train"]) + len(splits["development"])}
    data = {}
    for key in ("train", "development", "held_out"):
        rows = [photos[i] for i in splits[key]]
        data[key] = {"rows": rows, "y": labels_for(rows, codes),
                     "idx": np.arange(offset[key], offset[key] + len(rows))}

    protocol = {
        "purpose": "Menu-restricted 94-dish multi-label tray classifier; product candidate generation.",
        "source": "DFood-TJ V3 portion_food_v1; patient-disjoint splits copied from runs/chinese_portion_study_v1/menu/splits.json",
        "counts": {key: len(data[key]["rows"]) for key in data},
        "classes": len(codes), "input": [SIZE, SIZE], "letterbox": True,
        "augmentation": "random horizontal flip; brightness gain 0.9-1.1",
        "model": "torchvision mobilenet_v3_small, local ImageNet weights " + str(WEIGHTS.relative_to(ROOT)),
        "selection": "best development top-3 recall, tie-break precision; held-out evaluated once after freeze",
        "held_out_used_for_selection": False,
        "caveat": "Only 94 DFood menu dishes. Not open-world recognition and not a per-region detector.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))

    device = torch.device(args.device)
    torch.manual_seed(42)
    np.random.seed(42)
    model = mobilenet_v3_small(weights=None, num_classes=len(codes))
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = {key: value for key, value in state.items() if not key.startswith("classifier.3.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if any(not key.startswith("classifier.3") for key in missing):
        raise RuntimeError("unexpected missing pretrained keys: %s" % [k for k in missing if not k.startswith("classifier.3")])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    counts = data["train"]["y"].sum(axis=0)
    pos_weight = torch.from_numpy(np.sqrt((len(data["train"]["y"]) - counts) / np.maximum(counts, 1)).clip(1, 12).astype(np.float32)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = {"recall": -1.0, "precision": -1.0, "epoch": 0, "scores": None}
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(data["train"]["y"]))
        losses = []
        for start in range(0, len(order), args.batch_size):
            local = order[start:start + args.batch_size]
            x, y = batch(cache, data["train"]["y"], data["train"]["idx"][local], local, device, True)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        dev_scores = predict(model, cache, data["development"]["y"], device, data["development"]["idx"])
        dev = {f"top{k}": metrics(data["development"]["y"], dev_scores, k) for k in (1, 3, 5)}
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - started, 1),
               "dev_top3_recall": dev["top3"]["recall"], "dev_top3_precision": dev["top3"]["precision"],
               "dev_top1_present": dev["top1"]["recall"], "dev_top5_recall": dev["top5"]["recall"],
               "lr": scheduler.get_last_lr()[0]}
        history.append(row)
        print(json.dumps(row), flush=True)
        if dev["top3"]["recall"] > best["recall"] or (dev["top3"]["recall"] == best["recall"] and dev["top3"]["precision"] > best["precision"]):
            best = {"recall": dev["top3"]["recall"], "precision": dev["top3"]["precision"],
                    "epoch": epoch, "scores": dev_scores}
            torch.save({"state": model.state_dict(), "codes": codes, "epoch": epoch,
                        "development": dev, "protocol": protocol}, OUT / "checkpoint.pt")
            (OUT / "development_metrics.json").write_text(json.dumps(dev, ensure_ascii=False, indent=2))
        if epoch - best["epoch"] >= 8:
            print(json.dumps({"early_stop": epoch, "best_epoch": best["epoch"]}), flush=True)
            break

    (OUT / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2))
    with (OUT / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(OUT / "checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state"])
    held_scores = predict(model, cache, data["held_out"]["y"], device, data["held_out"]["idx"])
    held = {f"top{k}": metrics(data["held_out"]["y"], held_scores, k) for k in (1, 3, 5)}
    held["photos"] = len(data["held_out"]["rows"])
    held["measured_dishes"] = int(data["held_out"]["y"].sum())
    held["epoch"] = checkpoint["epoch"]
    (OUT / "heldout_metrics.json").write_text(json.dumps(held, ensure_ascii=False, indent=2))

    with (OUT / "heldout_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo_id", "patient_group", "rank", "code", "name", "score", "present"])
        for i, row in enumerate(data["held_out"]["rows"]):
            order = np.argsort(-held_scores[i])[:5]
            for rank, j in enumerate(order, 1):
                writer.writerow([row["id"], row["patient_group"], rank, codes[j], names[codes[j]],
                                 f"{held_scores[i, j]:.6f}", int(data["held_out"]["y"][i, j] > 0)])

    print(json.dumps({"best_epoch": checkpoint["epoch"], "development": checkpoint["development"],
                      "held_out": held, "seconds": round(time.time() - started, 1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()