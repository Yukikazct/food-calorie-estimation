"""Refit the published Base/Small mixed-plate recipe locally, without CUDA or heldout data."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import study_dfood_gpu_capacity as capacity
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import evaluate_photo
from foodcal.dfood_set import set_loss
from foodcal.local_plate import SEEDS, THRESHOLD, base_head, encode_crops, inputs, scores
from foodcal.mixed_plate import GALLERY
from foodcal.model import resolve_device
from foodcal.public_dfood_preview import reference_masses, require_digest

DATA = capacity.DATA
DEFAULT_OUTPUT = ROOT / "runs/dfood_local_base_v1"
ROLES = ("development", "calibration")


def fit_pair(tokens, grams, people, seed):
    features = inputs(tokens)
    labels = torch.from_numpy(grams > 0).to(tokens.device).float()
    targets = [np.flatnonzero(row) for row in grams]
    counts = Counter(people)
    sampling = np.array([1 / counts[person] for person in people])
    sampling /= sampling.sum()
    pair, history = nn.ModuleDict(), {}
    for kind, epochs, batch, lr, decay in (
        ("region", capacity.original.REGION_EPOCHS, 48, .003, .02),
        ("set", capacity.original.SET_EPOCHS, 40, .0025, .025),
    ):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = base_head(kind, grams.shape[1]).to(tokens.device)
        if kind == "region":
            with torch.no_grad():
                model.whole.bias.copy_(torch.logit((labels.sum(0) + .5) / (len(grams) + 1)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
        history[kind] = []
        for epoch in range(1, epochs + 1):
            total = 0.
            for start in range(0, len(grams), batch):
                count = min(batch, len(grams) - start)
                ids = rng.choice(len(grams), size=count, replace=True, p=sampling)
                index = torch.from_numpy(ids).to(tokens.device)
                output = model(*(value[index] for value in features))
                if kind == "region":
                    loss = F.binary_cross_entropy_with_logits(output, labels[index])
                else:
                    logits, valid = output
                    loss = set_loss(logits.cpu(), valid.cpu(), [targets[i] for i in ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if model.category.weight.grad.device != tokens.device:
                    raise RuntimeError("Missing training gradients on the selected device")
                optimizer.step()
                total += loss.item() * count
            history[kind].append(total / len(grams))
            if epoch % 12 == 0 or epoch == epochs:
                print(f"{seed} {kind} {epoch}/{epochs} loss={history[kind][-1]:.6f}", flush=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite head parameters")
        pair[kind] = model.eval()
    return pair, history


def validate(output, rows, codes, predictions):
    # Recompute full-image Small retrieval on CPU, as in the web service.
    queries = capacity.original.encode(rows, "cpu")[-1].numpy()
    previous = capacity.INCUMBENT / "predictions.json"
    require_digest(previous, read(previous.with_name("prediction_lock.json"))["predictions_sha256"])
    baseline = {row["photo"]: row for row in read(previous)}
    records = []
    with np.load(GALLERY, allow_pickle=False) as gallery:
        vectors, grams, people = (gallery[name] for name in ("vectors", "grams", "people"))
        for row, query, score in zip(rows, queries, predictions, strict=True):
            prior = baseline[row["photo"]]
            if prior["image_sha256"] != row["image_sha256"] or prior["role"] != row["role"]:
                raise ValueError("Mismatched baseline photo")
            masses = reference_masses(query, vectors, grams, people)
            items = [{"food_id": codes[j], "estimated_g": float(masses[j]), "score": float(score[j])}
                     for j in np.argsort(-score, kind="stable") if score[j] >= THRESHOLD and masses[j] > 0]
            records.append({"photo": row["photo"], "person": row["group"], "role": row["role"],
                            "image_sha256": row["image_sha256"], "candidates": items})
    write_new(output / "predictions.json", records)
    write_new(output / "prediction_lock.json", {
        name: digest(output / name) for name in ("predictions.json", "protocol.json", "heads.safetensors")})
    truth, density, truth_sha = weighed_references(
        {"truth": str(DATA / "evaluation_truth.json")}, records, read(DATA / "menu.json"))
    summaries = {}
    for role in ROLES:
        paired = []
        for row in records:
            if row["role"] == role:
                key = row["photo"]
                before = baseline[key]["proposals"]["plate_crop"]
                paired.append({"person": row["person"], "errors": {
                    "baseline": evaluate_photo(truth[key], before, density),
                    "energy_weighted": evaluate_photo(truth[key], row["candidates"], density)}})
        summary = summarize_cohort(paired)
        metrics = summary["metrics"]
        metrics["local_base"] = metrics.pop("energy_weighted")
        summary["gate"]["no_extra_misses"] = metrics["local_base"]["missed"] <= metrics["baseline"]["missed"]
        summary["eligible"] = all(summary["gate"].values())
        print(role, metrics, flush=True)
        summaries[role] = summary
    write_new(output / "metrics.json", {"cohorts": summaries, "truth_sha256": truth_sha})
    return all(summary["eligible"] for summary in summaries.values())


def train(output, device):
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    started = perf_counter()
    capacity.encoder_assets()
    cohorts = capacity.original.load_dataset(DATA)
    train_rows = cohorts["train"]
    rows = [row for role in ROLES for row in cohorts[role]]
    codes, grams = capacity.original.load_training_truth(DATA, train_rows)
    people = np.asarray([row["group"] for row in train_rows])
    spec = read(GALLERY.with_name("model.json"))
    require_digest(GALLERY, spec["assets_sha256"]["gallery.npz"])
    with np.load(GALLERY, allow_pickle=False) as gallery:
        if (codes != spec["codes"] or not np.array_equal(people, gallery["people"])
                or not np.array_equal(grams, gallery["grams"])):
            raise ValueError("Small retrieval gallery must match the training set")
    boxes, receipt = capacity.source_boxes(cohorts)
    if read(capacity.CROPS / "protocol.json")["manifest_sha256"] != digest(DATA / "manifest.json"):
        raise ValueError("Plate boxes were derived from a different manifest")
    output.mkdir(parents=True)
    files = [Path(__file__).resolve(), ROOT / "foodcal/local_plate.py", ROOT / "foodcal/dfood_set.py",
             Path(capacity.__file__), DATA / "manifest.json", DATA / "train_truth.json", DATA / "menu.json",
             capacity.CROPS / "receipt.json", GALLERY, GALLERY.with_name("model.json")]
    write_new(output / "protocol.json", {
        "recipe": "Frozen Base crops, equal 3-seed mean, Small whole-image retrieval, no test-set use",
        "seeds": SEEDS, "threshold": THRESHOLD, "device": str(device), "torch": str(torch.__version__),
        "cohorts": {role: len(cohorts[role]) for role in ("train", *ROLES)},
        "train_people": len(set(people)), "train_portions": int((grams > 0).sum()), "codes": codes,
        "base_upstream": capacity.BASE_SOURCE, "crop_protocol": receipt["protocol_sha256"],
        "sha256": {f.relative_to(ROOT).as_posix(): digest(f) for f in files}})
    print(f"Preparing {len(train_rows)} train and {len(rows)} validation crops on {device}", flush=True)
    encoder = AutoModel.from_pretrained(capacity.DINO_BASE, local_files_only=True,
                                        use_safetensors=True).to(device).eval().requires_grad_(False)
    blocks = []
    combined = train_rows + rows
    for i in range(0, len(combined), 16):
        crops, _ = capacity.prepare_views(combined[i:i+16], boxes)
        blocks.append(encode_crops(encoder, crops.to(device)))
        if len(blocks) % 4 == 0:
            print(f"Encoded {min(i + 16, len(combined))}/{len(combined)} crops", flush=True)
    tokens = torch.cat(blocks).to(device)
    heads = nn.ModuleList()
    for seed in SEEDS:
        pair, history = fit_pair(tokens[:len(grams)], grams, people, seed)
        heads.append(pair)
        write_new(output / f"loss-{seed}.json", history)
    save_file({key: value.detach().cpu() for key, value in heads.state_dict().items()},
              str(output / "heads.safetensors"))
    forecasts = scores(heads, tokens[len(grams):])
    passed = validate(output, rows, codes, forecasts)
    write_new(output / "selection.json", {
        "selected": "base_ensemble_recall" if passed else None,
        "seconds": perf_counter() - started,
        "parameters": sum(p.numel() for p in heads.parameters()),
        "sha256": {name: digest(output / name) for name in ("protocol.json", "heads.safetensors", "metrics.json",
                                                              "prediction_lock.json")}})
    print(f"Completed in {perf_counter() - started:.1f}s, both validation groups passed: {passed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    train(args.output.resolve(), resolve_device(args.device))
