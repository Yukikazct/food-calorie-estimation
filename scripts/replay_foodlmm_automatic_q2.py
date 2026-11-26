"""Single-photo FoodLMM original Q2 prompt, using unchanged released tensors."""

import argparse
import ast
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageOps
import torch

from compare_dfood_external_auto_portions import NUTRITION_TEMPLATES, OUT, ROOT, checked
from evaluate_foodlmm_mass import (LANGUAGE_FILES, OUT as RELEASE, REVISION, VISION_FILES, VISION_REVISION,
                                    digest, image_patches, load_vision, read, reference_image)
from extract_dfood_nonrice_auto_rois import write_new
from verify_foodlmm_readout import SOURCE, SOURCE_COMMIT, author_fn, upstream_conversation


MAX_TOKENS = 512
MARKER = re.compile(r"\[MASS([1-9]|1\d|20)\]")
NAMED_LINE = re.compile(r"(?mi)^[\t ]*(?P<name>[^:\r\n()\[\]]{1,100}?)\s*\(\s*(?:about|approximately)\s+"
                        r"(?P<mark>\[MASS(?:[1-9]|1\d|20)\])\s+(?:g|grams?)\s*\)\s*:")


def author_prompt():
    tree = ast.parse(NUTRITION_TEMPLATES.read_text())
    item, = [node for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
             and node.targets[0].id=="Q2"]
    return ast.literal_eval(item.value)[0]


def export(output):
    from safetensors.torch import save_file
    dest = output / "foodlmm_unquantized"
    dest.mkdir(exist_ok=False)
    source = RELEASE / "weights"
    expected = read(source / "pytorch_model.bin.index.json")["weight_map"]
    received = {}
    projection = {}
    batch = {}
    bytes_in_batch = 0
    index = 0
    files = []

    def flush():
        nonlocal index, bytes_in_batch
        if batch:
            path = dest / f"model-{index:03d}.safetensors"
            save_file(batch, str(path))
            files.append(path)
            index += 1
            batch.clear()
            bytes_in_batch = 0

    for name, sha in LANGUAGE_FILES.items():
        if digest(source / name) != sha:
            raise ValueError(f"Original FoodLMM release asset changed: {name}")
    for name in sorted(set(expected.values())):
        original = torch.load(source / name, map_location="cpu", weights_only=True, mmap=True)
        for key, tensor in original.items():
            if expected[key] != name:
                raise ValueError("Source checkpoint index and shard disagree")
            if key.startswith(("model.mm_projector.", "model.text_hidden_fcs.", "mass_head.")):
                projection[key] = tensor.detach().contiguous()
            elif key.startswith(("model.layers.", "model.norm.", "model.embed_tokens.", "lm_head.")) and not key.endswith("rotary_emb.inv_freq"):
                batch[key] = tensor.detach().contiguous()
                received[key] = str(tensor.dtype)
                bytes_in_batch += tensor.numel()*tensor.element_size()
                if bytes_in_batch >= 384*1024**2:
                    flush()
        flush()
        print("copied original dtype tensors from", name, flush=True)
    if len(received) != 32*9+3 or len(projection) != 8:
        raise ValueError("Incomplete original language or mass head tensors")
    head = output / "foodlmm_mass_head.safetensors"
    save_file(projection, str(head))
    config = read(source / "config.json") | {"model_type": "llama"}
    write_new(dest / "config.json", config)
    quote = lambda path: str(path.relative_to(output))
    write_new(output / "foodlmm_weight_receipt.json", {"revision": REVISION, "mode": "copy tensors to safetensors unchanged, no quantization or dtype cast",
              "source_sha256": LANGUAGE_FILES, "tensor_dtypes": sorted(set(received.values())),
              "model_tensors": len(received), "readout_tensors": len(projection),
              "outputs_sha256": {quote(path): digest(path) for path in (*files, head, dest / "config.json")}})


def patches(output):
    rows = checked(output, "foodlmm_inputs.json")
    target = output / "foodlmm_clip_patches"
    target.mkdir(exist_ok=True)
    model, processor = load_vision()
    for row in rows:
        path = ROOT / row["path"]
        if digest(path) != row["image_sha256"]:
            raise ValueError("Changed true DFood RGB")
        with Image.open(path) as img:
            image = reference_image(ImageOps.exif_transpose(img).convert("RGB"), "original", None)
        np.save(target / f"{row['photo']}.npy", image_patches(image, model, processor))
    del model, processor
    torch.mps.empty_cache()
    write_new(output / "foodlmm_clip_receipt.json", {"revision": VISION_REVISION, "original_assets": VISION_FILES,
                      "precision": "FP16 local CLIP replay", "patch_sha256": {p.name: digest(p) for p in sorted(target.glob('*.npy'))}})


def decoded_regions(text, markers):
    observed = list(MARKER.finditer(text))
    if [value.group() for value in observed] != [r["marker"] for r in markers]:
        raise ValueError("Generated text and projected head markers disagree")
    by_pos = {link.start(): r for link,r in zip(observed,markers,strict=True)}
    seen = set()
    results = []
    for row in NAMED_LINE.finditer(text):
        pos = row.start("mark")
        if pos not in by_pos or pos in seen:
            raise ValueError("Parser used a mass marker more than once")
        seen.add(pos)
        name = row["name"].strip(" \t.-*•0123456789")
        if name:
            results.append({"source_class": name, "grams_estimate": by_pos[pos]["grams"], "marker": by_pos[pos]["marker"]})
    return results, len(observed) - len(seen)


def infer(output):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from transformers import LlamaTokenizer

    tune = author_prompt()
    if subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"],text=True).strip() != SOURCE_COMMIT:
        raise ValueError("Unexpected original FoodLMM source revision")
    subprocess.run(["git", "-C", str(SOURCE), "diff", "--exit-code", "HEAD", "--", "utils", "model", "online_demo.py"],check=True)
    match, visual = (read(output / f"foodlmm_{suffix}_receipt.json") for suffix in ("weight", "clip"))
    if any(digest(output / path) != sha for path, sha in match["outputs_sha256"].items()):
        raise ValueError("Unquantized FoodLMM export changed")
    rows = checked(output, "foodlmm_inputs.json")
    policy = {"model": "Yueha0/FoodLMM-Chat", "release": REVISION, "source": SOURCE_COMMIT,
              "prompt_q2_first_template": tune, "max_new_tokens": MAX_TOKENS, "decoding": "greedy", "image_input": "Author online demo Default resize and CLIP patch pipeline on original RGB.",
              "language_precision": "Original raw tensor dtypes, verified BF16, MLX Llama execution", "names_and_grams": "Q2 native answer structure NAME (about [MASSn] grams):. Use only freely generated markers. Read original ingredient mass head from preceding hidden states. Do not use totals or force a rice name.",
              "receipt_sha256": {k: digest(output / f"foodlmm_{k}_receipt.json") for k in ("weight", "clip")}}
    lock = output / "foodlmm_q2_protocol.json"
    if lock.exists():
        if read(lock)!=policy:
            raise ValueError("FoodLMM protocol changed")
    else:
        write_new(lock,policy)
    journal = output / "foodlmm_predictions.jsonl"
    previous = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    if [r["photo"] for r in previous] != [r["photo"] for r in rows[:len(previous)]]:
        raise ValueError("Changed resume order")
    lm, _ = load_model(output / "foodlmm_unquantized", lazy=True)
    token = LlamaTokenizer.from_pretrained(RELEASE / "weights", local_files_only=True, legacy=True)
    heads = mx.load(str(output / "foodlmm_mass_head.safetensors"))
    conv = upstream_conversation()
    conv.append_message(conv.roles[0], "<image>\n" + tune)
    conv.append_message(conv.roles[1], None)
    tokenize = author_fn("model/llava/mm_utils.py", "tokenizer_image_token", {"IMAGE_TOKEN_INDEX": -200, "torch": torch})
    prompt_ids = tokenize(conv.get_prompt(), token)
    (picture,) = [index for index, value in enumerate(prompt_ids) if value == -200]
    start = lm.model.embed_tokens(mx.array([prompt_ids[:picture]]))
    end = lm.model.embed_tokens(mx.array([prompt_ids[picture+1:]]))
    mass_ids = {token.convert_tokens_to_ids(f"[MASS{i}]") for i in range(1,21)}

    def linear(x, stem):
        w, b = (heads[f"{stem}.{name}"] for name in ("weight", "bias"))
        return x.astype(w.dtype) @ w.T + b

    with journal.open("a") as stream:
        for i, row in enumerate(rows[len(previous):], len(previous)+1):
            npfile = output / "foodlmm_clip_patches" / (row["photo"]+".npy")
            if digest(npfile)!=visual["patch_sha256"][npfile.name]:
                raise ValueError("Changed official-source RGB embedding")
            grid = mx.array(np.load(npfile,allow_pickle=False))
            feed = mx.concatenate((start,linear(grid,"model.mm_projector"),end),axis=1)
            cache = lm.make_cache()
            h = lm.model(None,cache=cache,input_embeddings=feed)[:,-1]
            tokens, markers = [], []
            for n in range(MAX_TOKENS):
                code = int(mx.argmax(lm.lm_head(h),axis=-1).item())
                tokens.append(code)
                if code in mass_ids:
                    z = linear(mx.maximum(linear(h,"model.text_hidden_fcs.0.0"),0),"model.text_hidden_fcs.0.2")
                    value = float(linear(z,"mass_head").item())
                    markers.append({"marker":token.convert_ids_to_tokens(code),"grams":value if math.isfinite(value) else None,"token":n})
                if code==token.eos_token_id or n==MAX_TOKENS-1:
                    break
                h = lm.model(mx.array([[code]]), cache=cache)[:,-1]
            transcript = token.decode(tokens,skip_special_tokens=False)
            regions, unassociated = decoded_regions(transcript,markers)
            dump = row | {"regions":regions,"raw_text":transcript,"markers":markers,"unassociated_markers":unassociated,
                          "tokens":len(tokens),"stopped_at_eos":tokens[-1]==token.eos_token_id}
            stream.write(json.dumps(dump,ensure_ascii=False,allow_nan=False)+"\n")
            stream.flush()
            print(f"Q2 {i}/{len(rows)}: {len(tokens)} tokens, {len(regions)} named masses",flush=True)
    write_new(output / "foodlmm_receipt.json",{"sha256":digest(journal),"protocol_sha256":digest(lock),"photos":len(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify-parser","export","patches","infer"))
    parser.add_argument("--output", type=Path, default=OUT)
    a = parser.parse_args()
    if a.stage == "verify-parser":
        t = "The image contains:\n\trice (about [MASS1] grams):\n\t\tCalories: [CAL1] kcal\nWeight: [MASS_TOTAL]g"
        assert decoded_regions(t,[{"marker":"[MASS1]","grams":125.}])==([{"source_class":"rice","grams_estimate":125.,"marker":"[MASS1]"}],0)
        print(author_prompt())
    else:
        globals()[a.stage](a.output)
