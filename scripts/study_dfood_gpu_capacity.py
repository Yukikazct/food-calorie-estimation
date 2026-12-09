"""Compare frozen DINOv2 Small and Base for DFood-TJ dish and mass estimation on CUDA."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

import run_dfood_energy_public as original
from extract_dfood_public_plate_features import chunks, load_receipt, validate_chunk
from infer_dfood_region_bags import prep_plate
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import evaluate_photo

from foodcal.context_mass import letterbox_tensor
from foodcal.dfood_set import RegionBags, SetDishHead, set_loss
from foodcal.public_dfood_preview import redact_scale, reference_masses


ROOT = original.ROOT
DATA = ROOT / "data/processed/dfood_energy_public_676"
CROPS = ROOT / "runs/dfood_plate_features_public_676"
MASSES = ROOT / "runs/dfood_public_plate_oracles_v1"
INCUMBENT = ROOT / "runs/dfood_public_plate_crop_v1"
DINO_BASE = ROOT / "models/dinov2-base"
BASE_SOURCE = {
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "config_git_blob": "5df0129f878aa42d71fa74d27a50f382d13ed71e",
    "weights_sha256": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}
ROLES = ("train", "development", "calibration")
MODEL_SIZES = ("small", "base")
ARMS = {
    "small_small": ("small", "small"),
    "base_small": ("base", "small"),
    "small_base": ("small", "base"),
    "base_base": ("base", "base"),
}
METRICS = ("meal_mae_kcal", "inclusive_g", "matched_mae_g", "missed", "extra", "complete")


def source_boxes(cohorts):
    receipt = load_receipt(CROPS)
    chunk_size = read(CROPS / "protocol.json")["chunk_size"]
    boxes = {}
    for name, rows in chunks(cohorts, chunk_size, ROLES):
        chunk = validate_chunk(CROPS / name, rows)
        for entry in chunk["photos"]:
            boxes[entry["photo"]] = entry["plate_box"]
    if len(boxes) != sum(len(cohorts[role]) for role in ROLES):
        raise ValueError("Missing frozen crop boxes")
    return boxes, receipt


def encoder_assets():
    config = (DINO_BASE / "config.json").read_bytes()
    header = f"blob {len(config)}\0".encode()
    if (hashlib.sha1(header + config).hexdigest() != BASE_SOURCE["config_git_blob"]
            or digest(DINO_BASE / "model.safetensors") != BASE_SOURCE["weights_sha256"]):
        raise ValueError("DINOv2 Base assets differ from the pinned upstream files")
    for name, sha in original.ENCODER_HASHES.items():
        if digest(original.ENCODER / name) != sha:
            raise ValueError(f"DINOv2 Small asset changed: {name}")


def prepare_views(rows, boxes):
    crops, full = [], []
    for row in rows:
        path = ROOT / row["path"]
        if digest(path) != row["image_sha256"]:
            raise ValueError(f"Photo digest differs: {row['photo']}")
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        box = boxes[row["photo"]]
        crops.append(letterbox_tensor(redact_scale(prep_plate(rgb, box)[0] if box is not None else rgb)))
        full.append(letterbox_tensor(redact_scale(rgb)))
    return torch.stack(crops), torch.stack(full)


@torch.inference_mode()
def extract(root, crops, full):
    encoder = AutoModel.from_pretrained(root, local_files_only=True, use_safetensors=True).cuda().eval()
    encoder.requires_grad_(False)
    count = sum(param.numel() for param in encoder.parameters())
    width = encoder.config.hidden_size
    crop_features, full_features = [], []
    for start in range(0, len(crops), 16):
        batch = crops[start:start + 16].cuda()
        features = encoder(pixel_values=batch).last_hidden_state
        if features.shape[1:] != (257, width):
            raise ValueError("Unexpected token shape")
        grid = features[:, 1:].transpose(1, 2).reshape(len(batch), width, 16, 16)
        patches = F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
        tokens = torch.cat((features[:, :1], patches), dim=1)
        crop_features.append(F.normalize(tokens, dim=-1).cpu().half())
        if full is not None:
            cls = encoder(pixel_values=full[start:start + 16].cuda()).last_hidden_state[:, 0]
            full_features.append(F.normalize(cls, dim=-1).cpu().half())
    return torch.cat(crop_features), torch.cat(full_features) if full_features else None, count


def head_model(kind, classes, width):
    model = RegionBags(classes) if kind == "region" else SetDishHead(classes, 4)
    if width != 384:
        layers = [(name, layer.out_features) for name, layer in model.named_children()
                  if isinstance(layer, nn.Linear) and layer.in_features == 384]
        for name, output_width in layers:
            setattr(model, name, nn.Linear(width, output_width))
        if kind == "set":
            model.hidden_queries = nn.Parameter(torch.randn(4, width) * .02)
    return model.cuda()


def gpu_inputs(tokens):
    tokens = tokens.cuda().float()
    regions = tokens[:, 1:]
    return regions, torch.ones(regions.shape[:2], device="cuda", dtype=torch.bool), tokens[:, 0]


def fit(name, tokens, weights, people, output, seed):
    elapsed = perf_counter()
    features = gpu_inputs(tokens)
    labels = torch.from_numpy(weights > 0).cuda().float()
    targets = [np.flatnonzero(row) for row in weights]
    counts = Counter(people)
    sample = np.asarray([1 / counts[person] for person in people])
    sample /= sample.sum()
    torch.cuda.reset_peak_memory_stats()
    models = {}
    for kind in ("region", "set"):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        region = kind == "region"
        model = head_model(kind, weights.shape[1], tokens.shape[-1])
        if region:
            with torch.no_grad():
                model.whole.bias.copy_(torch.logit((labels.sum(0) + .5) / (len(weights) + 1)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003 if region else .0025,
                                      weight_decay=.02 if region else .025)
        batch_size = 48 if region else 40
        epochs = original.REGION_EPOCHS if region else original.SET_EPOCHS
        for epoch in range(epochs):
            for start in range(0, len(weights), batch_size):
                ids = rng.choice(len(weights), size=min(batch_size, len(weights) - start), replace=True, p=sample)
                selected = torch.from_numpy(ids).cuda()
                result = model(*(feature[selected] for feature in features))
                if region:
                    loss = F.binary_cross_entropy_with_logits(result, labels[selected])
                else:
                    logits, valid = result
                    # Preserve the original CPU assignment and loss. This transfer keeps autograd intact.
                    loss = set_loss(logits.cpu(), valid.cpu(), [targets[i] for i in ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if epoch == 0 and start == 0 and model.category.weight.grad.device.type != "cuda":
                    raise RuntimeError("Training gradients did not reach the GPU")
                optimizer.step()
            if (epoch + 1) % 12 == 0 or epoch + 1 == epochs:
                print(f"{name} {kind}: epoch {epoch + 1}/{epochs}", flush=True)
        if not all(torch.isfinite(param).all() for param in model.parameters()):
            raise ValueError("Nonfinite trained weights")
        path = output / f"{name}-{kind}.safetensors"
        save_file({key: val.detach().cpu() for key, val in model.state_dict().items()}, str(path))
        models[kind] = model.eval()
    torch.cuda.synchronize()
    details = {
        "seconds": perf_counter() - elapsed,
        "trainable_head_parameters": sum(p.numel() for model in models.values() for p in model.parameters()),
        "peak_cuda_allocation_mib": torch.cuda.max_memory_allocated() / 2**20,
        "head_sha256": {kind: digest(output / f"{name}-{kind}.safetensors") for kind in models},
    }
    return models, details


@torch.inference_mode()
def menu_scores(models, tokens):
    features = gpu_inputs(tokens)
    return ((models["region"](*features).sigmoid() + models["set"].probabilities(*features)) * .5).cpu().numpy()


def existing_masses(rows, codes):
    reference_path = MASSES / "full_menu_grams.json"
    if digest(reference_path) != read(MASSES / "prediction_lock.json")["all_dish_grams_sha256"]:
        raise ValueError("Frozen Small mass forecasts changed")
    if digest(INCUMBENT / "predictions.json") != read(INCUMBENT / "prediction_lock.json")["predictions_sha256"]:
        raise ValueError("Incumbent forecasts changed")
    reference = read(reference_path)
    if reference["codes"] != codes:
        raise ValueError("Frozen label order differs")
    indexed = {row["photo"]: row for row in reference["meals"]}
    incumbent = {row["photo"]: row for row in read(INCUMBENT / "predictions.json")}
    result = []
    for row in rows:
        old = indexed[row["photo"]]
        if any(row[key] != old[key] for key in ("role", "image_sha256")):
            raise ValueError("Frozen candidate mass belongs to a different photo")
        if row["group"] != old["person"]:
            raise ValueError("Frozen candidate mass belongs to a different participant")
        expected = incumbent[row["photo"]]["proposals"]["plate_crop"]
        if any(old["grams"][codes.index(part["food_id"])] != part["estimated_g"] for part in expected):
            raise ValueError("Oracle masses differ from incumbent reported masses")
        result.append(old["grams"])
    return np.asarray(result, dtype=np.float32), incumbent


def make_proposals(codes, scores, masses):
    return [{"food_id": codes[i], "estimated_g": float(masses[i])}
            for i in np.argsort(-scores, kind="stable") if scores[i] >= original.THRESHOLD and masses[i] > 0]


def score_run(forecast_path, incumbent, run):
    rows = read(forecast_path)
    if digest(forecast_path) != read(run / "prediction_lock.json")["sha256"]:
        raise ValueError("Prediction lock differs")
    truth, density, truth_sha = weighed_references(
        {"truth": str(DATA / "evaluation_truth.json")}, rows, read(DATA / "menu.json")
    )
    rows = [row | {
        "errors": {arm: evaluate_photo(truth[row["photo"]], prediction, density)
                   for arm, prediction in (row["proposals"] | {
                       "archived_small": incumbent[row["photo"]]["proposals"]["plate_crop"]
                   }).items()}
    } for row in rows]
    results = {}
    for role in ROLES[1:]:
        paired = {}
        eligible = {}
        for arm in ("base_small", "small_base", "base_base", "archived_small"):
            cohort = [{"person": row["person"], "errors": {
                "baseline": row["errors"]["small_small"], "energy_weighted": row["errors"][arm]
            }} for row in rows if row["role"] == role]
            summary = summarize_cohort(cohort)
            after = summary["metrics"].pop("energy_weighted")
            summary["metrics"][arm] = after
            summary["gate"]["no_extra_misses"] = after["missed"] <= summary["metrics"]["baseline"]["missed"]
            summary["eligible"] = all(summary["gate"].values())
            paired[arm] = summary
            eligible[arm] = summary["eligible"]
        results[role] = {"paired_vs_small_small": paired, "eligible": eligible}
        print(role, {arm: {k: round(value, 3) if value is not None else None for k, value in cohort.items() if k in METRICS}
                     for arm, cohort in (paired["base_small"]["metrics"] | {
                         name: paired[name]["metrics"][name] for name in ("small_base", "base_base", "archived_small")
                     }).items()}, flush=True)
    passing = [arm for arm in ("base_small", "small_base", "base_base")
               if all(results[role]["eligible"][arm] for role in ROLES[1:])]
    write_new(run / "metrics.json", {"cohorts": results, "passing": passing, "truth_sha256": truth_sha})
    print("Candidate arms meeting both development and calibration gates:", passing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=original.SEED)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This capacity comparison requires a working CUDA PyTorch runtime")
    encoder_assets()
    saved_elapsed = perf_counter()
    run = args.output.resolve()
    cohorts = original.load_dataset(DATA)
    boxes, crop_receipt = source_boxes(cohorts)
    train = cohorts["train"]
    evaluation = [row for role in ROLES[1:] for row in cohorts[role]]
    codes, train_grams = original.load_training_truth(DATA, train)
    people = np.asarray([row["group"] for row in train])
    small_masses, incumbent = existing_masses(evaluation, codes)
    run.mkdir(parents=True, exist_ok=False)
    write_new(run / "protocol.json", {
        "purpose": "One prespecified CUDA backbone-size comparison using participant-separated crop features and matched scoring.",
        "deployment": "Research, no heldout images or truth opened. Select no arm unless both dev/cal lower kcal MAE with inclusive grams and omissions non-increasing.",
        "arms_recognition_retrieval": ARMS, "counts_by_role": {role: len(cohorts[role]) for role in ROLES},
        "seed": args.seed, "region_epochs": original.REGION_EPOCHS, "set_epochs": original.SET_EPOCHS,
        "threshold": original.THRESHOLD, "device": torch.cuda.get_device_name(),
        "pytorch": torch.__version__, "cuda": torch.version.cuda,
        "base_upstream": BASE_SOURCE, "crop_receipt": crop_receipt["protocol_sha256"],
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__).resolve(), DATA / "manifest.json", DATA / "train_truth.json",
            DATA / "evaluation_truth.json", DATA / "menu.json",
            CROPS / "receipt.json", MASSES / "full_menu_grams.json", INCUMBENT / "predictions.json",
            ROOT / "foodcal/dfood_set.py", ROOT / "foodcal/public_dfood_preview.py",
        )},
    })
    crops, full = prepare_views([*train, *evaluation], boxes)
    observations, scores = {}, {}
    for name, root in zip(MODEL_SIZES, (original.ENCODER, DINO_BASE), strict=True):
        launched = perf_counter()
        crop_tokens, full_cls, params = extract(root, crops, full if name == "base" else None)
        print(f"{name} DINOv2: {params:,} frozen parameters, CUDA feature extraction finished in "
              f"{perf_counter() - launched:.2f} s", flush=True)
        models, details = fit(name, crop_tokens[:len(train)], train_grams, people, run, args.seed)
        scores[name] = menu_scores(models, crop_tokens[len(train):])
        observations[name] = {"frozen_encoder_parameters": params, **details}
        if name == "base":
            features = full_cls.numpy().astype(np.float32)
            masses_base = np.stack([reference_masses(query, features[:len(train)], train_grams, people)
                                    for query in features[len(train):]])
        del models, crop_tokens
    mass = {"small": small_masses, "base": masses_base}
    write_new(run / "training.json", observations | {"workflow_seconds_before_scoring": perf_counter() - saved_elapsed})
    forecasts = [{
        "photo": row["photo"], "role": row["role"], "person": row["group"],
        "meal": row["meal"], "image_sha256": row["image_sha256"],
        "proposals": {arm: make_proposals(codes, scores[recog][i], mass[grams][i])
                      for arm, (recog, grams) in ARMS.items()}
    } for i, row in enumerate(evaluation)]
    forecast_path = run / "predictions.json"
    write_new(forecast_path, forecasts)
    write_new(run / "prediction_lock.json", {"sha256": digest(forecast_path),
                                              "training_sha256": digest(run / "training.json")})
    score_run(forecast_path, incumbent, run)


if __name__ == "__main__":
    main()

