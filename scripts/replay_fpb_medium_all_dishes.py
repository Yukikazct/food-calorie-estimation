"""Predict with the released FPB YOLOv12-M on the same image-only cohort as the S model."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.fpb import MEDIUM_CHECKPOINT_SHA256, load_reviewed_source_checkpoint, postprocess, preprocess
from foodcal.runtime import file_sha256
from verify_fpb_web_fusion import DEFAULT as CPU, store

OUT = ROOT / "runs/fpb_all_dishes_v1/released_medium"
WEIGHTS = ROOT / "runs/chinese_portion_sources_v1/YOLOv12M.pt.part"


@torch.inference_mode()
def predict(output, threads):
    cpu_lock = json.loads((CPU / "lock.json").read_text())
    if file_sha256(CPU / "plan.json") != cpu_lock["plan_sha256"]:
        raise ValueError("Changed external image manifest")
    cohort = json.loads((CPU / "plan.json").read_text())["cohort"]
    model, checkpoint = load_reviewed_source_checkpoint(WEIGHTS, variant="M")
    del checkpoint
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=False)
    store(output / "plan.json", {
        "image_manifest_sha256": cpu_lock["plan_sha256"], "weights_sha256": MEDIUM_CHECKPOINT_SHA256,
        "script_sha256": file_sha256(Path(__file__)), "adapter_sha256": file_sha256(ROOT / "foodcal/fpb.py"),
        "inputs": "Original RGB only. Same RGB letterboxing, confidence, NMS and 12 returned box limit as served S.",
        "phase": "No tuning. Frozen independent author M comparator on the historical official-val cohort.",
    })
    rows = []
    for record in cohort:
        path = ROOT / record["path"]
        if file_sha256(path) != record["sha256"]:
            raise ValueError("Changed input photograph")
        with Image.open(path) as image:
            tensor, geometry = preprocess(image)
        detections = postprocess(model(tensor), model.names, geometry)
        rows.append({"photo": record["photo"], "sha256": record["sha256"],
                     "candidate_count": len(detections), "regions": detections[:12]})
        if len(rows) % 20 == 0:
            print(f"{len(rows)} / {len(cohort)}", flush=True)
    store(output / "predictions.json", rows)
    store(output / "lock.json", {"plan_sha256": file_sha256(output / "plan.json"),
                                 "predictions_sha256": file_sha256(output / "predictions.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    predict(args.output, args.threads)
