"""Replay the author's Nutrition5k Space and describe the alternative recipe on the same photos."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from fetch_dfood_portion_images import RAW, ROOT
from prepare_dishseg_pilot import digest_file, write_json
from train_chinese_portion_menu import STUDY, error_stats, read


def main():
    archive = ROOT / "runs/chinese_portion_sources_v1"
    graph = archive / "nutrition5k_model/author.onnx"
    if digest_file(graph) != "cf8f6e4f2291c60721c7ddcb1192a288cf5a0d9822c2a5f56de074fc24cc357e":
        raise ValueError("The downloaded Space graph differs from its LFS object")
    columns, stats = read(archive / "author_cols.json"), read(archive / "author_stats.json")
    if columns != list(stats["mean"]) or columns != list(stats["std"]) or columns[1] != "mass":
        raise ValueError("Target order differs from the author's implementation")
    means, scales = [np.array([stats[key][c] for c in columns]) for key in ("mean","std")]
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    model = ort.InferenceSession(str(graph), settings, providers=["CPUExecutionProvider"])
    metadata = {r["id"]:r for r in read(ROOT/"data/processed/chinese_portions_v2/photos.json")}
    splits = read(STUDY/"splits.json")
    out = STUDY.parent / "published" / "author_onnx"
    out.mkdir(exist_ok=True)
    for role in ("development","held_out"):
        ids, grams = [], []
        for photo in splits[role]:
            with np.load(STUDY.parent / "features" / (photo + ".npz")) as features:
                if not features["plate"].size:
                    continue
            with Image.open(RAW/"photos"/(photo+".png")) as image:
                rgb = image.convert("RGB").resize((224,224))
                pixels = (np.asarray(rgb,dtype=np.float32)/255.).transpose(2,0,1)[None]
            pred = model.run(None, {"input":pixels})[0][0] * scales + means
            ids.append(photo)
            grams.append(float(pred[1]))
        metrics = error_stats(np.array([metadata[i]["grams"] for i in ids]),np.array(grams),
                              np.array([metadata[i]["patient_group"] for i in ids]))
        write_json(out/(role+".json"), {"source":"https://huggingface.co/spaces/twstorial144/nutrition-api/tree/a143cb0e90a42ff6aa9873f6ef3957daf9495600",
                   "graph_sha256":digest_file(graph),"code_sha256":digest_file(Path(__file__)),
                   "onnxruntime":ort.__version__,"grams":dict(zip(ids,grams,strict=True)), "metrics":metrics})
        print(role,json.dumps(metrics),flush=True)


if __name__ == "__main__":
    main()
