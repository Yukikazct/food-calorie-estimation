"""Train one 180-way DINOv2-Base head on the joint VIREO and course dish vocabulary."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModel

from train_vireofood172 import (CHUNK, ENCODER, ENCODER_HASH, ROOT, file_sha256, fingerprint,
                                letterbox_tensor, read_rgb, write_json)


VIREO = ROOT / "runs/vireofood172_dinobase_20261209"
FOOD_MANIFEST = ROOT / "data/processed/food101_10_clean_v2/manifest.csv"
AUDIT = ROOT / "runs/unified_dish_split_audit_20261209"
DEFAULT_RUN = ROOT / "runs/unified_dishes_20261209"
ROLES = ("train", "val", "test")
SHARED = {"gyoza": "vireo_128", "spaghetti_bolognese": "vireo_169"}
SEED = 1209180
EPOCHS = 60
COURSE_WEIGHTS = (1.0, 2.0)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def input_rows():
    prep = read(VIREO / "protocol.json")
    raw = read(VIREO / "selected_rows.json")
    if (prep["selected_sha256"] != fingerprint(raw) or prep["encoder_sha256"] != ENCODER_HASH
            or file_sha256(ENCODER / "model.safetensors") != ENCODER_HASH
            or file_sha256(ENCODER / "config.json") != prep["config_sha256"]
            or file_sha256(ROOT / "foodcal/context_mass.py") != prep["preprocessing_sha256"]):
        raise ValueError("The VIREO source cache protocol changed")
    course_names = read(ROOT / "configs/default.json")["classes"]
    ids = [f"vireo_{i:03d}" for i in range(1, 173)] + [key for key in course_names if key not in SHARED]
    if len(set(ids)) != 180:
        raise ValueError("Expected 172 VIREO classes plus 8 unique course dishes")
    vireo = {role: [(key, label, sha) for key, label, sha in raw[role]] for role in ROLES}
    course = {role: [] for role in ROLES}
    with FOOD_MANIFEST.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            label = SHARED.get(r["class_name"], r["class_name"])
            course[r["split"]].append((r["sample_id"], ids.index(label), r["sha256"]))
    return {"food101": course, "vireo": vireo}, ids, prep


def ensure_record(path, contents):
    if path.exists() and read(path) != contents:
        raise ValueError(f"Refusing to mix differing experimental inputs: {path}")
    if not path.exists():
        write_json(path, contents)


def tensor_file(path, shape):
    values = load_file(str(path))["cls"]
    if values.shape != shape or values.dtype != torch.float16 or not torch.isfinite(values).all():
        raise ValueError(f"Invalid frozen CLS feature file: {path}")
    return values


def course_path(key):
    return ROOT / "data/raw/food-101/images" / (key + ".jpg")


def verified_tensor(record):
    key, _, expected = record
    path = course_path(key)
    if file_sha256(path) != expected:
        raise ValueError(f"Course photo differs from manifest: {key}")
    return letterbox_tensor(read_rgb(path))


@torch.inference_mode()
def encode(encoder, tensors):
    pixels = torch.stack(tensors).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        cls = encoder(pixel_values=pixels).last_hidden_state[:, 0]
    return F.normalize(cls.float(), dim=1).cpu().half()


def prepare_course(encoder, course, role, path, batch_size):
    rows = course[role]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for offset in range(0, len(rows), CHUNK):
            block = rows[offset:offset + CHUNK]
            dest = path / f"{role}-{offset:06d}.safetensors"
            if not dest.is_file():
                vectors = []
                for i in range(0, len(block), batch_size):
                    vectors.append(encode(encoder, list(workers.map(verified_tensor, block[i:i + batch_size]))))
                tmp = dest.with_suffix(".part")
                save_file({"cls": torch.cat(vectors)}, str(tmp))
                tmp.replace(dest)
            tensor_file(dest, (len(block), 768))
    print(f"Food-101 / {role}: {len(rows)} CLS vectors", flush=True)


def feature_cache(out, records, prep, batch):
    cache = out / "food101_features"
    cache.mkdir(parents=True, exist_ok=True)
    ensure_record(cache / "protocol.json", {
        "manifest_sha256": file_sha256(FOOD_MANIFEST), "rows_sha256": fingerprint(records["food101"]),
        "encoder_sha256": ENCODER_HASH, "encoder_config_sha256": prep["config_sha256"],
        "preprocessing_sha256": prep["preprocessing_sha256"], "feature": prep["feature"],
        "dtype": "normalized CLS cast to float16", "batch": batch, "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__)})
    return cache

def filtered_rows(records):
    excluded = read(AUDIT / "exclusions.json")
    keep = {}
    for domain, splits in records.items():
        keep[domain] = {}
        for role, rows in splits.items():
            drop = set(excluded[domain][role])
            if not drop <= {key for key, _, _ in rows}:
                raise ValueError(f"Duplicate exclusions disagree with {domain}/{role} identifiers")
            indices = [index for index, (key, _, _) in enumerate(rows) if key not in drop]
            if {rows[i][1] for i in indices} != {r[1] for r in rows}:
                raise ValueError(f"Duplicate filtering lost a class from {domain}/{role}")
            keep[domain][role] = indices
    split_hashes = {role: [records[d][role][i][2] for d in records for i in keep[d][role]] for role in ROLES}
    if len(set.union(*(set(shas) for shas in split_hashes.values()))) != sum(map(len, split_hashes.values())):
        raise ValueError("Unresolved exact file duplicates in joint cohorts")
    return keep


def tensors(domain, role, records, keep, food_cache, encoder, provenance):
    folder = VIREO / "features" if domain == "vireo" else food_cache
    rows = records[domain][role]
    chunks, digests = [], {}
    for offset in range(0, len(rows), CHUNK):
        path = folder / f"{role}-{offset:06d}.safetensors"
        vectors = tensor_file(path, (min(CHUNK, len(rows) - offset), 768))
        digests[path.name] = file_sha256(path)
        chunks.append(vectors)
    all_x = torch.cat(chunks)
    indices = keep[domain][role]
    # Validate selected-row order against the encoder, independently of the cache files.
    if domain == "vireo":
        probes = [indices[j] for j in sorted({0, len(indices) // 2, len(indices) - 1})]
        pics = []
        for i in probes:
            key, _, sha = rows[i]
            path = ROOT / "data/raw/vireofood172/images" / key
            if file_sha256(path) != sha:
                raise ValueError(f"Invalid VIREO source image: {key}")
            pics.append(letterbox_tensor(read_rgb(path)))
        check = F.cosine_similarity(encode(encoder, pics).float(), all_x[probes].float())
        if min(check).item() < .999:
            raise ValueError(f"Whole-image feature cache does not match frozen encoder for {role}")
        provenance[f"{domain}/{role}/probe_cosines"] = check.tolist()
    provenance[f"{domain}/{role}/file_sha256"] = digests
    return (all_x[indices].to(device="cuda", dtype=torch.float32),
            torch.tensor([rows[i][1] for i in indices], device="cuda"))


@torch.inference_mode()
def rank(head, examples):
    x, y = examples
    top = head(x).topk(3).indices
    correct = top.eq(y[:, None])
    return {"n": len(y), "top1_correct": int(correct[:, 0].sum()), "top3_correct": int(correct.any(1).sum()),
            "top1": correct[:, 0].sum().item() / len(y), "top3": correct.any(1).sum().item() / len(y)}, top


def train_head(train, validation, out):
    x = torch.cat([train[d][0] for d in ("vireo", "food101")])
    y = torch.cat([train[d][1] for d in ("vireo", "food101")])
    ncn = len(train["vireo"][1])
    history = []
    best_key = (-1., 0, 0.)
    for course_weight in COURSE_WEIGHTS:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        head = nn.Linear(x.shape[1], 180).to(x.device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
        weights = torch.ones(len(x), device=x.device)
        weights[ncn:] = course_weight
        for epoch in range(1, EPOCHS + 1):
            head.train()
            for mb in torch.randperm(len(y), generator=generator).split(256):
                idx = mb.to(x.device)
                optimizer.zero_grad(set_to_none=True)
                sample_loss = F.cross_entropy(head(x[idx]), y[idx], reduction="none")
                w = weights[idx]
                ((sample_loss * w).sum() / w.sum()).backward()
                optimizer.step()
            head.eval()
            scores = {domain: rank(head, value)[0] for domain, value in validation.items()}
            balanced = (scores["food101"]["top1"] + scores["vireo"]["top1"]) / 2
            entry = {"course_weight": course_weight, "epoch": epoch, "balanced_top1": balanced, "domains": scores}
            history.append(entry)
            key = (balanced, -epoch, -course_weight)
            if key > best_key:
                best_key = key
                tmp = out / "head.part"
                save_file({k: v.cpu().contiguous() for k, v in head.state_dict().items()}, str(tmp))
                tmp.replace(out / "head.safetensors")
                winner = entry
        print(f"Finished validation for course loss weight {course_weight}", flush=True)
    write_json(out / "validation.json", history)
    selected = {**winner, "head_sha256": file_sha256(out / "head.safetensors"),
                "protocol_sha256": file_sha256(out / "protocol.json"),
                "class_ids_sha256": file_sha256(out / "class_ids.json"),
                "validation_sha256": file_sha256(out / "validation.json")}
    write_json(out / "selection.json", selected)
    head.load_state_dict(load_file(str(out / "head.safetensors")))
    return head.eval(), selected


def reference_predictions(domain):
    if domain == "vireo":
        return {r["path"]: [f"vireo_{i:03d}" for i in r["top3"]]
                for r in read(VIREO / "test_predictions.json")}
    path = ROOT / "runs/course_food10_dino_20261209/test_predictions.csv"
    with path.open(encoding="utf8") as src:
        return {r["sample_id"]: [SHARED.get(r[k], r[k]) for k in ("top1", "top2", "top3")]
                for r in csv.DictReader(src)}


def evaluate(head, selected, records, keep, ids, food_cache, encoder, out, provenance):
    if selected["head_sha256"] != file_sha256(out / "head.safetensors"):
        raise ValueError("Frozen joint head changed before the test")
    report = {"head_sha256": selected["head_sha256"], "class_count": len(ids),
              "test": {}, "reference_single_domain": {}, "course_fried_rice": {}}
    preds = []
    for domain in ("vireo", "food101"):
        examples = tensors(domain, "test", records, keep, food_cache, encoder, provenance)
        score, top = rank(head, examples)
        report["test"][domain] = score
        old = reference_predictions(domain)
        ref_top1, ref_top3 = 0, 0
        rice = Counter()
        for i, ranked in zip(keep[domain]["test"], top.cpu().tolist(), strict=True):
            key, label, sha = records[domain]["test"][i]
            truth = ids[label]
            predicted = [ids[j] for j in ranked]
            ref_top1 += old[key][0] == truth
            ref_top3 += truth in old[key]
            if domain == "food101" and truth == "fried_rice":
                rice["total"] += 1
                if predicted[0] == truth:
                    rice["strict_correct"] += 1
                if predicted[0] in ("vireo_148", "vireo_156"):
                    rice["specific_recipe_first"] += 1
            preds.append({"domain": domain, "source_key": key, "sha256": sha, "truth": truth, "top3": predicted})
        n = score["n"]
        report["reference_single_domain"][domain] = {"n": n, "top1": ref_top1 / n, "top3": ref_top3 / n}
        if rice:
            report["course_fried_rice"] = dict(rice)
    write_json(out / "test_predictions.json", preds)
    write_json(out / "feature_sources.json", provenance)
    report["selection_sha256"] = file_sha256(out / "selection.json")
    report["test_predictions_sha256"] = file_sha256(out / "test_predictions.json")
    report["feature_sources_sha256"] = file_sha256(out / "feature_sources.json")
    write_json(out / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--feature-batch", type=int, default=48)
    parser.add_argument("--prepare-course-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.feature_batch < 1:
        raise ValueError("Use the course CUDA environment and a positive feature batch size")
    torch.set_num_threads(4)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    records, ids, prep = input_rows()
    cache = feature_cache(out, records, prep, args.feature_batch)
    ensure_record(out / "class_ids.json", ids)
    encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True, use_safetensors=True).to("cuda").eval()
    encoder.requires_grad_(False)
    for role in ("train", "val"):
        prepare_course(encoder, records["food101"], role, cache, args.feature_batch)
    if args.prepare_course_only:
        return
    kept = filtered_rows(records)
    protocol = {"architecture": "frozen DINOv2-Base, 768-dimensional L2-normalized CLS, one linear 180-way head",
                "encoder_sha256": ENCODER_HASH, "preprocessing_sha256": prep["preprocessing_sha256"],
                "vireo_feature_protocol_sha256": file_sha256(VIREO / "protocol.json"),
                "course_feature_protocol_sha256": file_sha256(cache / "protocol.json"),
                "vireo_selected_rows_sha256": prep["selected_sha256"], "course_manifest_sha256": file_sha256(FOOD_MANIFEST),
                "class_ids_sha256": file_sha256(out / "class_ids.json"), "source_aliases": SHARED,
                "audit_exclusions_sha256": file_sha256(AUDIT / "exclusions.json"),
                "audit_protocol_sha256": file_sha256(AUDIT / "protocol.json"), "kept_indices_sha256": fingerprint(kept),
                "counts": {d: {k: len(v) for k, v in splits.items()} for d, splits in kept.items()},
                "selection": "Highest unweighted mean of VIREO and Food-101 validation top-1; earliest epoch on tie, "
                             "then lower course-example loss weight. One test evaluation of the locked head.",
                "course_weights": list(COURSE_WEIGHTS), "seed": SEED, "epochs": EPOCHS,
                "optimizer": "AdamW(lr=0.002, weight_decay=0.01); weighted cross-entropy; shuffled batches of 256",
                "training_script_sha256": file_sha256(Path(__file__)), "gpu": torch.cuda.get_device_name(),
                "torch": str(torch.__version__)}
    ensure_record(out / "protocol.json", protocol)
    provenance = {}
    train = {d: tensors(d, "train", records, kept, cache, encoder, provenance) for d in records}
    val = {d: tensors(d, "val", records, kept, cache, encoder, provenance) for d in records}
    if (out / "selection.json").is_file():
        selected = read(out / "selection.json")
        if (selected["protocol_sha256"] != file_sha256(out / "protocol.json")
                or selected["head_sha256"] != file_sha256(out / "head.safetensors")
                or selected["class_ids_sha256"] != file_sha256(out / "class_ids.json")
                or selected["validation_sha256"] != file_sha256(out / "validation.json")):
            raise ValueError("Sealed model or experiment changed")
        head = nn.Linear(768, len(ids)).cuda()
        head.load_state_dict(load_file(str(out / "head.safetensors")))
        head.eval()
    else:
        print(f"Joint training on {protocol['gpu']}: {protocol['counts']}", flush=True)
        head, selected = train_head(train, val, out)
    del train, val
    print("Locked joint head:", selected["head_sha256"], flush=True)
    prepare_course(encoder, records["food101"], "test", cache, args.feature_batch)
    report = evaluate(head, selected, records, kept, ids, cache, encoder, out, provenance)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
