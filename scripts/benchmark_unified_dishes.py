"""Measure the deployed 180-way classifier on real validation photos with batch-one CUDA inference."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.context_mass import letterbox_tensor
from foodcal.runtime import file_sha256
from foodcal.unified_classifier import UnifiedDishClassifier

DEFAULT_OUTPUT = ROOT / "reports/course_submission/unified_benchmark.json"
RUN = ROOT / "runs/unified_dishes_20261209"


def validation_photos():
    with (ROOT / "data/processed/food101_10_clean_v2/manifest.csv").open(encoding="utf8") as f:
        by_class = {}
        for row in csv.DictReader(f):
            if row["split"] == "val":
                by_class.setdefault(row["class_name"], row)
    vireo = json.loads((ROOT / "runs/vireofood172_dinobase_20261209/selected_rows.json").read_text(encoding="utf8"))["val"]
    picks = np.linspace(0, len(vireo) - 1, len(by_class), dtype=int)
    samples = []
    for cn_idx, course in zip(picks, by_class.values(), strict=True):
        key, _, sha = vireo[cn_idx]
        samples.append((ROOT / "data/raw/vireofood172/images" / key, sha))
        samples.append((ROOT / "data/raw/food-101/images" / (course["sample_id"] + ".jpg"), course["sha256"]))
    for path, sha in samples:
        if file_sha256(path) != sha:
            raise ValueError(f"Validation photo changed: {path}")
    return samples


def model_logits(model, tensor):
    # Same encoder precision, CLS normalization/roundtrip and head as the web entry point.
    with torch.autocast("cuda", dtype=torch.float16):
        tokens = model.encoder(pixel_values=tensor).last_hidden_state
    return model.head(F.normalize(tokens[:, 0].float(), dim=1).half().float())


def complexity(model, sample):
    costs = {"conv2d": 0, "linear": 0, "attention_qk_and_av": 0}
    lengths = []
    def conv_linear(module, args, output):
        if isinstance(module, nn.Linear):
            costs["linear"] += output.numel() * module.in_features
        else:
            kh, kw = module.kernel_size
            costs["conv2d"] += output.numel() * module.in_channels // module.groups * kh * kw

    def attention(module, args):
        batch, tokens, dim = args[0].shape
        lengths.append(tokens)
        costs["attention_qk_and_av"] += 2 * batch * tokens * tokens * dim

    blocks = model.encoder.encoder.layer
    handles = [m.register_forward_hook(conv_linear) for root in (model.encoder, model.head)
               for m in root.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    handles.extend(layer.attention.attention.register_forward_pre_hook(attention) for layer in blocks)
    try:
        scores = model_logits(model, sample)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    if lengths != [257] * len(blocks) or scores.shape != (1, 180):
        raise ValueError("Unexpected input or Transformer layout")
    frozen = sum(p.numel() for p in model.encoder.parameters())
    fitted = sum(p.numel() for p in model.head.parameters())
    return {"total_parameters": frozen + fitted, "frozen_encoder_parameters": frozen,
            "trained_head_parameters": fitted, "macs": {**costs, "total": sum(costs.values())},
            "mac_scope": "One multiply-accumulate is one MAC. Conv2d and Linear output shapes from forward hooks "
                         "plus QK^T and probability-times-V contractions (2 * batch * tokens^2 * width per layer). "
                         "Bias, interpolation, softmax, GELU, residual additions, normalization and top-k excluded.",
            "transformer_layers": len(blocks), "tokens_per_layer": lengths[0]}


def distribution(ms):
    return {"count": len(ms), "mean_ms": mean(ms), "p50_ms": float(np.quantile(ms, .50)),
            "p95_ms": float(np.quantile(ms, .95)), "min_ms": min(ms), "max_ms": max(ms)}


def local_top3(model, photo):
    # Pass the open PIL source prior to pixel decoding, as in a user's file upload.
    with Image.open(photo) as im:
        return model.predict_scoped([im], "auto")[0]


def timed(function, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    function(*args)
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


def official_test_scores():
    ids = json.loads((RUN / "class_ids.json").read_text(encoding="utf8"))
    index = {key: i for i, key in enumerate(ids)}
    src = RUN / "test_predictions.json"
    predictions = json.loads(src.read_text(encoding="utf8"))
    result = {}
    for role in ("vireo", "food101", "pooled"):
        examples = [r for r in predictions if role == "pooled" or role == r["domain"]]
        matrix = np.zeros((len(ids), len(ids)), dtype=np.int64)
        truth = [index[r["truth"]] for r in examples]
        pred = [index[r["top3"][0]] for r in examples]
        np.add.at(matrix, (truth, pred), 1)
        support = matrix.sum(1)
        valid = support > 0
        f1 = (2 * matrix.diagonal()[valid]) / (support + matrix.sum(0))[valid]
        result[role] = {"n": len(truth), "support_classes": int(valid.sum()), "macro_f1": float(f1.mean())}
    return {"test_predictions_sha256": file_sha256(src), "scope": "Score the full 180-way argmax; "
            "average per-class F1 over labels with nonzero ground-truth support in each cohort.", **result}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-ups per measured path.")
    parser.add_argument("--repeat", type=int, default=5, help="Cycles over the 20 validation photos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.warmup, args.repeat) < 1 or not torch.cuda.is_available():
        raise RuntimeError("Use the project CUDA environment, positive warm-ups and repeats.")
    torch.set_num_threads(4)
    config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf8"))
    model = UnifiedDishClassifier(config, device="cuda")
    samples = validation_photos()
    model._load()
    tensors = []
    for path, _ in samples:
        with Image.open(path) as im:
            tensor = letterbox_tensor(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).cuda()
        reference = local_top3(model, path)
        ranks = model_logits(model, tensor).topk(3).indices[0].tolist()
        if [model.all_rows[i]["class_name"] for i in ranks] != [r["class_name"] for r in reference]:
            raise ValueError(f"Timed tensor path disagrees with the deployed model: {path}")
        tensors.append(tensor)
    stats = complexity(model, tensors[0])
    for i in range(args.warmup):
        j = i % len(samples)
        model_logits(model, tensors[j])
        local_top3(model, samples[j][0])
    forward, application = [], []
    torch.cuda.synchronize()
    for i in range(args.repeat * len(samples)):
        j = i % len(samples)
        if i % 2:
            application.append(timed(local_top3, model, samples[j][0]))
            forward.append(timed(model_logits, model, tensors[j]))
        else:
            forward.append(timed(model_logits, model, tensors[j]))
            application.append(timed(local_top3, model, samples[j][0]))
    summary = {"model": model.model_id, "head_sha256": file_sha256(model.head_file),
               "encoder_sha256": file_sha256(model.encoder_dir / "model.safetensors"),
               "class_ids_sha256": file_sha256(model.ids_file), "input_shape": [1, 3, 224, 224],
               "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "precision": "FP16 encoder autocast, normalized CLS rounded to FP16 then FP32 linear head",
               "torch_cpu_threads": torch.get_num_threads(), **stats,
               "warmups_per_path": args.warmup, "repeats_per_photo": args.repeat,
               "timing_protocol": "Synchronized CUDA wall time, two paths interleaved with alternating order. "
                                  "20 SHA-verified validation photos: ten per source, deterministic selection.",
               "tensor_to_logits": distribution(forward),
               "tensor_to_logits_scope": "Resident 224x224 CUDA input through encoder, normalized CLS and linear "
                                          "head; excludes image decode, host transfer, top-k and HTTP.",
               "local_file_to_top3": distribution(application),
               "local_file_to_top3_scope": "Warm local file open and decode, EXIF, resizing, CPU transform, H2D, "
                                           "deployed encoder/head, softmax and top-three result on CPU. Excludes "
                                           "HTTP, browser rendering, model loading and mixed-plate estimation.",
               "timing_photos": [str(p.relative_to(ROOT).as_posix()) for p, _ in samples],
               "official_test_macro_f1": official_test_scores()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".part")
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(args.output)
    print(json.dumps({k: summary[k] for k in ("gpu", "total_parameters", "trained_head_parameters", "macs",
                                              "tensor_to_logits", "local_file_to_top3")}))


if __name__ == "__main__":
    main()
