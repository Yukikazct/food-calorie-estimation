"""Zero-shot localization of the known ACETADA fruit salad, before scoring any boxes or grams."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from study_acetada_card_geometry import (ANNOTATIONS, DEFAULT_OUTPUT, SOURCE, fruit_area,
    hashfile, paired, read, robust_prediction, save, summarize, table_area)

MODEL = Path("models/grounding-dino-tiny")
PROMPT = "fruit salad."
THRESHOLD = .25


@torch.inference_mode()
def detect(out, plan):
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, disable_custom_kernels=True).eval()
    records = []
    for i, meal in enumerate(plan):
        assert meal["role"] == "development"
        path = Path(meal["image_path"])
        assert hashfile(path) == meal["sha256"]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        inputs = processor(images=rgb, text=PROMPT, return_tensors="pt")
        result = processor.post_process_grounded_object_detection(
            model(**inputs), inputs.input_ids, threshold=THRESHOLD, text_threshold=.2,
            target_sizes=[(240, 320)])[0]
        boxes = result["boxes"].numpy()
        scores = result["scores"].numpy()
        best = None
        if len(scores):
            best_idx = np.argmax(scores)
            box = np.clip(boxes[best_idx], 0., [320., 240., 320., 240.])
            if np.all(box[2:]-box[:2] > 1):
                best = {"score": float(scores[best_idx]), "bbox_320_240": box.tolist()}
        records.append({"photo_id": meal["photo_id"], "top": best})
        if (i+1) % 10 == 0:
            print("Grounding DINO", i+1, "/", len(plan), flush=True)
    save(out/"auto_fruit_detections.json", {"model_revision": read(MODEL/"provenance.json")["revision"],
         "weights_sha256": hashfile(MODEL/"model.safetensors"), "prompt": PROMPT, "threshold": THRESHOLD,
         "onnx": False, "device": "cpu", "detections": records})


def overlap(one, two):
    a, b = np.array(one), np.array(two)
    common = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    return float(common/((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - common))


def score(out, plan):
    detections = read(out/"auto_fruit_detections.json")
    tops = {r["photo_id"]: r["top"] for r in detections["detections"]}
    cards = {r["photo_id"]: r for r in read(out/"development_cards.json")}
    assert set(tops) == set(cards) == {r["photo_id"] for r in plan}
    rois = read(ANNOTATIONS)["regions"]
    fruit, neg_detected = [], 0
    for meal in plan:
        top = tops[meal["photo_id"]]
        targets = [x for x in meal["known_items"] if x["name"] == "Fruit salad"]
        if not targets:
            neg_detected += top is not None
            continue
        item, = targets
        row = {"photo_id": meal["photo_id"], "participant": meal["participant"],
               "item_id": item["item_id"], "detected": top is not None,
               "iou": 0., "raw_px":None, "ratio":None, "table_plane_ratio":None}
        if top is not None:
            # The manual region is used only to score localization, never to gate a detection.
            box = top["bbox_320_240"]
            row["iou"] = overlap(box, rois[item["item_id"]])
            bgr = cv2.imread(meal["image_path"])
            rows, cols, _ = fruit_area(bgr, box)
            if len(rows):
                row["raw_px"] = float(len(rows))
                card = cards[meal["photo_id"]]
                if card["card_quad"] is not None:
                    row["ratio"] = len(rows) / card["card_area_px"]
                    row["table_plane_ratio"] = table_area(np.float32(card["card_quad"]), rows, cols)
        fruit.append(row)
    labels = {item["item_id"]: item["grams"] for r in read(SOURCE/"development_answers.json") for item in r["items"]}
    for row in fruit:
        row["grams"] = labels[row["item_id"]]
    features = ("raw_px","ratio","table_plane_ratio")
    def usable(row):
        return all(row[f] is not None and row[f] > 0 for f in features)
    predictions=[]
    for row in fruit:
        train = [r for r in fruit if row["participant"] != r["participant"]]
        assert all(row["photo_id"] != r["photo_id"] for r in train)
        fit = [r for r in train if usable(r)]
        median = float(np.median([r["grams"] for r in train]))
        pred = {k:row[k] for k in ("photo_id","participant","item_id","grams","detected","iou")}
        pred.update({"training_median":median, "geometry_available":usable(row), "n_fit":len(fit)})
        for f in features:
            pred[f] = robust_prediction(fit, row, f) if usable(row) else median
        predictions.append(pred)
    methods = ("training_median", *features)
    valid = [r for r in predictions if r["geometry_available"]]
    result = {"development_photos": len(plan), "fruit_targets":len(fruit),
              "returned_on_positive":sum(r["detected"] for r in fruit),
              "positive_iou_ge_0.5":sum(r["iou"]>=.5 for r in fruit),
              "positive_median_iou_misses_as_zero":float(np.median([r["iou"] for r in fruit])),
              "menu_negatives":len(plan)-len(fruit), "returned_on_menu_negatives":neg_detected,
              "geometry_available":len(valid), "all_53_fallback_included":summarize(predictions, methods),
              "matched":summarize(valid, methods),
              "paired_all_53":[paired(predictions,a,b) for a,b in [("ratio","raw_px"),
                ("ratio","training_median"), ("table_plane_ratio","raw_px"), ("table_plane_ratio","training_median")]],
              "fallback": "Median for this food on all other development participants. Missing boxes or cards trigger the same fallback across paired arms. IoU never triggers a fallback.",
              "reserved_reads":0,
              "inputs_sha256":{str(p):hashfile(p) for p in [SOURCE/"development_rgb_plan.json",
                 SOURCE/"development_answers.json",out/"auto_fruit_detections.json",out/"development_cards.json",
                 ANNOTATIONS, Path(__file__), Path(__file__).with_name("study_acetada_card_geometry.py")]}}
    save(out/"auto_fruit_features.json", fruit)
    save(out/"auto_fruit_predictions.json",predictions)
    save(out/"auto_fruit_result.json",result)
    print(result, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("detect","score","all"),default="all")
    parser.add_argument("--out",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    plan=read(SOURCE/"development_rgb_plan.json")
    assert len({r["participant"] for r in plan}) == 100
    if args.stage in ("detect","all"):
        detect(args.out,plan)
    if args.stage in ("score","all"):
        score(args.out,plan)
