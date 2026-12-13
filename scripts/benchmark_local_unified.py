"""Measure the deployed 180-way classifier on real validation photos with batch-one MPS inference."""
import argparse
import gzip
import subprocess
import platform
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

DEFAULT_OUTPUT = ROOT / "runs/benchmark_mps.json"
REFERENCE = ROOT / "reports/course_submission/unified_benchmark.json"
MANIFEST = ROOT / "notebooks/data/unified_train_val.csv.gz"


def validation_photos():
    with gzip.open(MANIFEST, 'rt', encoding='utf8') as stream:
        val = {(row['dataset'], '/'.join(row['image_path'].split('/')[-2:])): row['sha256']
               for row in csv.DictReader(stream) if row['split'] == 'val'}
    samples = []
    for i, original in enumerate(json.loads(REFERENCE.read_text())['timing_photos']):
        domain = 'vireo' if i%2==0 else 'food101'
        key = '/'.join(original.split('/')[-2:])
        sha = val[domain, key]
        layouts = [ROOT / original]
        if domain == 'vireo':
            layouts += [ROOT / 'data/raw/vireofood172/splitedDataset' / mode / key for mode in ('train','eval')]
        matches = [p for p in layouts if p.is_file() and file_sha256(p)==sha]
        if not matches:
            raise ValueError(f'Missing or changed validation photo: {key}')
        samples.append((matches[0], sha))
    assert len(samples) == len(set(sha for _,sha in samples)) == 20
    return samples


def model_logits(model, tensor):
    # Same encoder precision, CLS normalization/roundtrip and head as the web entry point.
    with torch.autocast("mps", dtype=torch.float16, enabled=model.mps_autocast):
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
        torch.mps.synchronize()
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
    torch.mps.synchronize()
    start = perf_counter()
    function(*args)
    torch.mps.synchronize()
    return (perf_counter() - start) * 1000


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-ups per measured path.")
    parser.add_argument("--repeat", type=int, default=5, help="Cycles over the 20 validation photos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.warmup, args.repeat) < 1 or not torch.backends.mps.is_available():
        raise RuntimeError("Use the project MPS environment, positive warm-ups and repeats.")
    torch.set_num_threads(4)
    config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf8"))
    model = UnifiedDishClassifier.for_web(config, device="mps")
    if not model or not model.model_id.endswith("-local") or not model.mps_autocast:
        raise ValueError("Install the MPS-trained head before benchmarking")
    protocol = json.loads((model.head_file.parent / "protocol.json").read_text())
    if file_sha256(MANIFEST) != protocol["train_val_sha256"]:
        raise ValueError("Unexpected validation manifest")
    samples = validation_photos()
    model._load()
    tensors = []
    for path, _ in samples:
        with Image.open(path) as im:
            tensor = letterbox_tensor(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).to("mps")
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
    torch.mps.synchronize()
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
               "gpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
               "torch": str(torch.__version__), "backend": "mps", "macos": platform.mac_ver()[0],
               "precision": "FP32 encoder weights with MPS FP16 autocast, normalized CLS rounded to FP16 then FP32 linear head",
               "torch_cpu_threads": torch.get_num_threads(), **stats,
               "warmups_per_path": args.warmup, "repeats_per_photo": args.repeat,
               "timing_protocol": "Synchronized MPS wall time, two paths interleaved with alternating order. "
                                  "20 SHA-verified validation photos: ten per source, deterministic selection.",
               "tensor_to_logits": distribution(forward),
               "tensor_to_logits_scope": "Resident 224x224 MPS input through encoder, normalized CLS and linear "
                                          "head; excludes image decode, host transfer, top-k and HTTP.",
               "local_file_to_top3": distribution(application),
               "local_file_to_top3_scope": "Warm local file open and decode, EXIF, resizing, CPU transform, H2D, "
                                           "deployed encoder/head, softmax and top-three result on CPU. Excludes "
                                           "HTTP, browser rendering, model loading and mixed-plate estimation.",
               "timing_photos": [str(p.relative_to(ROOT).as_posix()) for p, _ in samples],
               "validation_photo_sha256": [sha for _,sha in samples],
               "validation_manifest_sha256": file_sha256(MANIFEST),
               "timing_samples_ms": {"tensor_to_logits": forward, "local_file_to_top3": application},
               "source_benchmark": str(REFERENCE.relative_to(ROOT)),
               "model_consistency": "Each file and tensor path agreed on all three class IDs for all 20 photos before timing.",
               "changes": "Same ordered validation photos as the published CUDA measurements. Paths resolved from splitedDataset using validation SHA-256. Local MPS-selected head. No test images or scoring."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".part")
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(args.output)
    print(json.dumps({k: summary[k] for k in ("gpu", "total_parameters", "trained_head_parameters", "macs",
                                              "tensor_to_logits", "local_file_to_top3")}))


if __name__ == "__main__":
    main()
