"""Run controlled local detection fine-tuning on the frozen DishSeg24k pilot."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from prepare_dishseg_pilot import ROOT, SEED, SOURCE, digest_file, write_json, yolo_box


DATA = ROOT / "data/processed/dishseg_pilot_v1"
WEIGHTS = SOURCE / "yolo11n.pt"
WEIGHTS_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
CONTROLS = {
    "frozen_plain": {"freeze": 11, "hsv_h": 0., "hsv_s": 0., "hsv_v": 0.},
    "partial_plain": {"freeze": 8, "hsv_h": 0., "hsv_s": 0., "hsv_v": 0.},
    "partial_color": {"freeze": 8, "hsv_h": .015, "hsv_s": .4, "hsv_v": .3},
}


def validate_data():
    protocol = json.loads((DATA / "protocol.json").read_text())
    if digest_file(DATA / "manifest.jsonl") != protocol["manifest_sha256"]:
        raise ValueError("Frozen manifest hash differs")
    manifest = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines()]
    configuration = json.loads((DATA / "data.yaml").read_text())
    if configuration != {"path": str(DATA), "train": "images/train", "val": "images/val", "names": protocol["labels"]}:
        raise ValueError("Dataset YAML changed")
    for split in ("train", "val"):
        entries = [row for row in manifest if row["split"] == split]
        actual_images = set((DATA / "images" / split).iterdir())
        actual_labels = set((DATA / "labels" / split).glob("*.txt"))
        if actual_images != {DATA / row["path"] for row in entries}:
            raise ValueError(f"Unexpected image files in {split}")
        if actual_labels != {DATA / "labels" / split / (row["id"] + ".txt") for row in entries}:
            raise ValueError(f"Unexpected label files in {split}")
        for row in entries:
            if digest_file(DATA / row["path"]) != row["sha256"]:
                raise ValueError(f"Image hash changed: {row['id']}")
            label = DATA / "labels" / split / (row["id"] + ".txt")
            expected = "".join(f"{item['class_id']} " + " ".join(f"{value:.8f}" for value in yolo_box(item["bbox"])) + "\n"
                               for item in row["objects"])
            if label.read_text() != expected:
                raise ValueError(f"Label differs from frozen manifest: {row['id']}")
    groups = {split: {row["group"] for row in manifest if row["split"] == split} for split in ("train", "val")}
    if groups["train"] & groups["val"]:
        raise ValueError("Source groups cross the training and validation split")
    return protocol, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/dishseg_pilot_v1")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs") or args.epochs < 1:
        parser.error("Use a new output directory under runs and a positive epoch count")
    protocol, _ = validate_data()
    if digest_file(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Unexpected upstream YOLO11n checkpoint hash")

    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    integrations = ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "neptune", "raytune", "hub")
    settings.update({name: False for name in integrations if name in settings})
    torch.set_num_threads(5)
    common = {"epochs": args.epochs, "device": args.device, "imgsz": 384, "batch": 16, "seed": SEED,
              "deterministic": True, "workers": 0, "amp": False, "plots": False, "val": True,
              "optimizer": "AdamW", "lr0": .001, "warmup_epochs": 1., "patience": args.epochs,
              "mosaic": 0., "close_mosaic": 0, "mixup": 0., "cutmix": 0., "copy_paste": 0.,
              "translate": 0., "scale": 0., "fliplr": 0., "flipud": 0., "exist_ok": False}
    write_json(output / "protocol.json", {"manifest_sha256": protocol["manifest_sha256"],
               "weight_sha256": WEIGHTS_SHA, "train_script_sha256": digest_file(Path(__file__)), "torch": torch.__version__,
               "ultralytics": version("ultralytics"), "common": common, "controls": CONTROLS,
               "selection": "Ultralytics validation checkpoint fitness; compare all arms, no canonical test or deployment"})
    for name, parameters in CONTROLS.items():
        print(f"START {name}", flush=True)
        model = YOLO(str(WEIGHTS))
        model.train(data=str(DATA / "data.yaml"), project=str(output), name=name, **common, **parameters)
        checkpoint = output / name / "weights/best.pt"
        if not checkpoint.exists():
            raise RuntimeError(f"Training did not write best.pt for {name}")
        print(f"DONE {name} {digest_file(checkpoint)}", flush=True)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
