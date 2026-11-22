"""Train matched YOLO11n food-box controls with nine labels versus one."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from prepare_dishseg_pilot import ROOT, SEED, digest_file, write_json, yolo_box
from train_dishseg_pilot import CONTROLS, DATA, WEIGHTS, WEIGHTS_SHA, validate_data


ARMS = ("nine_labels", "one_label")
GROWTH = ROOT / "data/processed/dish_crop_growth_v1"
TRAIN_DATA = ROOT / "data/processed/dish_localizer_train_v1"


def label_text(objects, single):
    return "".join(f"{0 if single else item['class_id']} " + " ".join(f"{value:.8f}" for value in yolo_box(item["bbox"])) + "\n"
                   for item in objects)


def prepare_training(output):
    pilot, rows = validate_data()
    growth = json.loads((GROWTH / "protocol.json").read_text())
    additional = GROWTH / "additional.json"
    if pilot["labels"] != growth["labels"] or growth["base_manifest_sha256"] != pilot["manifest_sha256"] \
            or digest_file(additional) != growth["sha256"]["additional.json"]:
        raise ValueError("Training extension disagrees with the pilot")
    add_rows = json.loads(additional.read_text())
    if {row["group"] for row in add_rows} - set(pilot["train_groups"]):
        raise ValueError("A held-out group entered training")
    inputs = [(DATA / row["path"], row) for row in rows]
    inputs.extend((GROWTH / row["path"], {**row, "split": "train"}) for row in add_rows)
    if (len({row["source_name"] for _, row in inputs}) != len(inputs)
            or len({row["source_sha256"] for _, row in inputs}) != len(inputs)):
        raise ValueError("Training sources contain duplicates")
    for path, row in inputs:
        if digest_file(path) != row["sha256"]:
            raise ValueError(f"Changed input image: {row['id']}")
    output.mkdir()
    for arm in ARMS:
        folder = output / arm
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (folder / kind / split).mkdir(parents=True)
        for path, row in inputs:
            split = row["split"]
            photo = folder / "images" / split / f"{row['id']}.jpg"
            photo.hardlink_to(path)
            label = folder / "labels" / split / f"{row['id']}.txt"
            label.write_text(label_text(row["objects"], arm == "one_label"))
        write_json(folder / "data.yaml", {"path": str(folder), "train": "images/train", "val": "images/val",
                   "names": ["food"] if arm == "one_label" else pilot["labels"]})
    protocol = {"base_manifest_sha256": pilot["manifest_sha256"], "additional_sha256": digest_file(additional),
                "canonical_labels": pilot["labels"], "train": sum(row["split"] == "train" for _, row in inputs),
                "validation": sum(row["split"] == "val" for _, row in inputs),
                "train_groups": pilot["train_groups"], "validation_groups": pilot["val_groups"]}
    write_json(output / "protocol.json", protocol)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-output", default=str(TRAIN_DATA))
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    dataset = (ROOT / args.data_output).resolve()
    output = (ROOT / args.output).resolve()
    if (output.exists() or not output.is_relative_to(ROOT / "runs") or dataset.exists()
            or not dataset.is_relative_to(ROOT / "data/processed")):
        parser.error("Use new directories under runs and data/processed")
    if digest_file(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("COCO initialization changed")
    protocol = prepare_training(dataset)
    output.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    integrations = ("sync", "wandb", "clearml", "mlflow", "comet", "tensorboard", "dvc", "neptune", "raytune", "hub")
    settings.update({name: False for name in integrations if name in settings})
    torch.set_num_threads(5)
    common = {"epochs": 8, "device": args.device, "imgsz": 384, "batch": 16, "seed": SEED,
              "deterministic": True, "workers": 0, "amp": False, "plots": False, "val": True,
              "optimizer": "AdamW", "lr0": .001, "warmup_epochs": 1., "patience": 8,
              "mosaic": 0., "close_mosaic": 0, "mixup": 0., "cutmix": 0., "copy_paste": 0.,
              "translate": 0., "scale": 0., "fliplr": 0., "flipud": 0., **CONTROLS["partial_color"]}
    write_json(output / "protocol.json", {**protocol, "train_data_protocol_sha256": digest_file(dataset / "protocol.json"),
               "script_sha256": digest_file(Path(__file__)), "weights_sha256": WEIGHTS_SHA, "torch": str(torch.__version__),
               "ultralytics": version("ultralytics"), "common": common, "arms": ARMS,
               "checkpoint": "fixed last.pt; only head label cardinality and target labels differ"})
    checkpoints = {}
    for arm in ARMS:
        model = YOLO(str(WEIGHTS))
        print(f"Starting {arm}", flush=True)
        model.train(data=str(dataset / arm / "data.yaml"), project=str(output), name=arm, **common)
        checkpoint = output / arm / "weights/last.pt"
        checkpoints[arm] = digest_file(checkpoint)
        print(f"Finished {arm}: {checkpoints[arm]}", flush=True)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    write_json(output / "checkpoints.json", checkpoints)


if __name__ == "__main__":
    main()
