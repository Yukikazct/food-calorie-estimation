"""Re-score published Mensa portion estimates and test photographer-disjoint calibration."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from unicodedata import normalize

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.chinese_portions import DINO_SHA
from foodcal.context_mass import letterbox_tensor
from foodcal.fpb import sha256_file
from prepare_fpb_instance_mass import atomic_json

SOURCE = ROOT / "data/processed/mensa_vlm_2025_v1"
PUBLISHED = ROOT / "data/raw/mensa_vlm_2025_v1/published_tables"
GIT = ROOT / "runs/mensa_vlm_source_20261125.git"
REVISION = "d715df0c0debe65da805618431e67f6d0fa01c71"
DINO = ROOT / "models/dinov2-small"
OUTPUT = ROOT / "runs/mensa_vlm_calibration_v2"
CONFIGS = {
    "qwen3.5:9b": ("v2", 0., "r1"),
    "qwen2.5vl:7b": ("greedy", 0., None),
    "gpt-4o": ("greedy", .2, None),
    "gpt-5.5": ("v2", 1., "r1"),
}
BLENDS = (0., .25, .5, .75, 1.)
MASS_SCALES = (.3, .6)
VISION_SCALES = (.12, .30)
BASELINE_ARMS = ("raw", "author_loio_affine", "photographer_affine")
ARMS = (*BASELINE_ARMS, "name_only", "name_and_weight", "name_weight_and_photo", "oracle_exact_name")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def name(value):
    return normalize("NFKC", value).strip().casefold()


def frozen_sources():
    local = [SOURCE / value for value in ("photos.json", "answer_key.json", "audit.json")]
    files = ("per_item_greedy.parquet", "per_item_v2.parquet",
             "per_image_greedy.parquet", "per_image_v2.parquet", "calibration_primary.csv")
    for value in files:
        asset = PUBLISHED / value
        raw = asset.read_bytes()
        oid = subprocess.check_output(
            ["git", "--git-dir", str(GIT), "rev-parse", f"{REVISION}:analysis/outputs/{value}"], text=True
        ).strip()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != oid:
            raise ValueError(f"Published Mensa artifact does not match fixed Git object: {value}")
        local.append(asset)
    if sha256_file(DINO / "model.safetensors") != DINO_SHA:
        raise ValueError("DINO weights differ from the project provenance")
    hashes = {str(path.relative_to(ROOT)): sha256_file(path)
              for path in (*local, Path(__file__), DINO / "model.safetensors", DINO / "config.json")}
    for value in ("photos.json", "answer_key.json"):
        if hashes[str((SOURCE / value).relative_to(ROOT))] != read(SOURCE / "audit.json")["hashes"][value]:
            raise ValueError(f"Audited Mensa source changed: {value}")
    return hashes


def plan():
    return {
        "source_revision": REVISION, "files": frozen_sources(), "models": {
            model: list(config) for model, config in CONFIGS.items()
        },
        "primary_model": "qwen3.5:9b", "epsilon": .5,
        "scope": "Retrospective evaluation of published source-matched predictions on 200 Italian canteen RGB "
                 "images from six photographers. No current frame labels are features; merely compare on the shared "
                 "published semantic matches with numeric positive grams. Models keep operating on the same images.",
        "calibration": "Compare raw, source-style leave-one-image-out OLS, photographer-disjoint OLS, "
                       "and a participant-balanced retrieval median. Prior fit items use only their model-generated "
                       "names. Text kernel combines unique word and character-trigram cosine then powers it to favor "
                       "strong matches. Optionally multiply by a kernel on log raw grams and RGB CLS cosine. "
                       "Shrink predictions toward the raw model estimate by an inner-group-selected coefficient. "
                       "The name-only median and oracle true name median are distinct controls; "
                       "the latter is only a labeled evaluation diagnostic.",
        "features": "Full image in 224x224 aspect-preserving neutral letterbox, ImageNet normalization, frozen "
                    "DINOv2-S CLS vector. No true name, match score, portion, photographer or image identity enters "
                    "feature computation. Photographer is used for fold assignment and fitting weights.",
        "model_selection": "Outer leave-one-photographer-out. On the remaining five photographers, use inner "
                           "leave-one-photographer-out, ranking hyperparameters by equal-photographer MAE, "
                           "then ordinary MAE, then ordered candidates. No final independent evaluation role.",
        "cross_model": "Join on one unique upstream weighed (image, name, grams) target per model. "
                       "Exclude source identical-label repeats from common intersections only. Do not use "
                       "this intersection for fitting, thresholding or detection comparisons.",
        "gate": "For the primary model, visual must improve both paired MAE and photographer macro MAE by 5% "
                "versus raw and both deployable retrieval controls, with a below-zero upper bound on clustered "
                "error difference versus the name+weight control. No conclusions about Chinese food or deployment.",
        "hyperparameters": {"blends": list(BLENDS), "mass_scales": list(MASS_SCALES),
                            "vision_scales": list(VISION_SCALES)},
    }


def photos_with_hash():
    entries = read(SOURCE / "photos.json")
    pixels, small_hash = {}, {}
    for key, row in entries.items():
        path = ROOT / row["image_path"]
        if sha256_file(path) != row["image_sha256"]:
            raise ValueError(f"Changed image: {key}")
        with Image.open(path) as im:
            if im.size != (row["width"], row["height"]) or im.getexif().get(274, 1) != 1:
                raise ValueError(f"Unexpected source geometry: {key}")
            image = im.convert("RGB")
        pixels[key] = sha256(repr(image.size).encode() + image.tobytes()).hexdigest()
        gray = np.asarray(ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS))
        small_hash[key] = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
    excluded = set()
    repeats = []
    ids = sorted(entries)
    for index, a in enumerate(ids):
        for b in ids[index + 1:]:
            if entries[a]["participant_group"] == entries[b]["participant_group"]:
                continue
            distance = (small_hash[a] ^ small_hash[b]).bit_count()
            if pixels[a] == pixels[b] or distance <= 5:
                repeats.append({"a": a, "b": b, "dhash_distance": distance, "same_pixels": pixels[a] == pixels[b]})
                excluded.update((a, b))
    return entries, excluded, repeats


def prepare(output, device):
    import torch
    from torch.nn.functional import normalize as l2_normalize
    from transformers import Dinov2Model

    output.mkdir(parents=True, exist_ok=False)
    protocol = plan()
    atomic_json(output / "protocol.json", protocol | {"device": device})
    entries, excluded, repeats = photos_with_hash()
    encoder = Dinov2Model.from_pretrained(DINO, local_files_only=True).eval().to(device)
    ids = sorted(entries.keys() - excluded)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(ids), 16):
            images = []
            for key in ids[start:start + 16]:
                with Image.open(ROOT / entries[key]["image_path"]) as photo:
                    images.append(letterbox_tensor(photo))
            tokens = encoder(pixel_values=torch.stack(images).to(device)).last_hidden_state
            embeddings.append(l2_normalize(tokens[:, 0].float(), dim=1).cpu().numpy())
    vectors = np.concatenate(embeddings)
    if vectors.shape != (len(ids), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid DINO image features")
    with (output / "visual.npz").open("xb") as stream:
        np.savez_compressed(stream, ids=np.array(ids), vectors=vectors)
    atomic_json(output / "photos.json", {
        "count": len(entries), "used": len(ids), "cross_person_repeats": repeats,
        "excluded": sorted(excluded), "feature_sha256": sha256_file(output / "visual.npz"),
        "protocol_sha256": sha256_file(output / "protocol.json"),
    })
    print("Prepared", len(ids), "independent-role photo vectors", flush=True)


def source_data():
    import pyarrow.parquet as pq

    answer, photos = (read(SOURCE / value) for value in ("answer_key.json", "photos.json"))
    keys = {}
    for picture, expected in answer.items():
        if expected["image_sha256"] != photos[picture]["image_sha256"]:
            raise ValueError("Misaligned source weight and image data")
        keys[picture] = Counter((name(item["name"]), item["weight_g"]) for item in expected["items"])
    published = {}
    for source in {value[0] for value in CONFIGS.values()}:
        published[source] = tuple(pq.read_table(PUBLISHED / f"per_{level}_{source}.parquet").to_pandas()
                                  for level in ("item", "image"))
    with (PUBLISHED / "calibration_primary.csv").open(newline="", encoding="utf-8") as handle:
        official = {row["model"]: row for row in csv.DictReader(handle)}

    all_rows, counts = {}, {}
    for model, (source, temperature, run) in CONFIGS.items():
        item, image = published[source]
        def filter_run(frame):
            eligible = (frame.model == model) & (frame.temperature == temperature) & (frame.epsilon == .5)
            if run is not None:
                eligible &= frame.run == run
            return frame[eligible]
        per_item, per_image = map(filter_run, (item, image))
        rows = []
        observed = defaultdict(Counter)
        summary = {f"{int(row.image):03d}.jpg": row for row in per_image.itertuples()}
        if set(summary) != set(answer) or len(per_image) != len(summary):
            raise ValueError("Source per-image outcomes do not cover each official photo exactly once")
        for row in per_item.itertuples():
            picture = f"{int(row.image):03d}.jpg"
            reference = name(row.gt_food), float(row.gt_weight)
            observed[picture][reference] += 1
            if observed[picture][reference] > keys[picture][reference]:
                raise ValueError("Source matched portions do not agree with independently verified labels")
            if np.isfinite(row.pred_weight) and row.pred_weight > 0:
                rows.append({"image": picture, "group": photos[picture]["participant_group"],
                             "actual_name": reference[0], "actual": reference[1], "model_name": name(row.pred_food),
                             "raw": float(row.pred_weight), "unique_source_item": keys[picture][reference] == 1})
        if (sum(observed[picture].total() != int(row.tp) for picture, row in summary.items())
                or sum(keys[picture].total() != int(row.n_gt) for picture, row in summary.items())
                or sum(photos[picture]["participant_group"] != row.annotator for picture, row in summary.items())):
            raise ValueError("Source item/image outcomes differ in count or photographer")
        if len(rows) != int(per_image.n_matched_with_weight.sum()):
            raise ValueError("Published positive numeric count changed")
        if model != "gpt-5.5":
            target = official[model]
            absolute = np.abs([row["raw"] - row["actual"] for row in rows])
            if len(rows) != int(target["n"]) or not np.isclose(absolute.mean(), float(target["mae_raw"])):
                raise ValueError("Cannot reproduce paper's original raw portion results")
        all_rows[model] = rows
        counts[model] = {"all_photos": len(summary), "gt": int(per_image.n_gt.sum()),
                         "predicted_names": int(per_image.n_pred.sum()), "matched_names": int(per_image.tp.sum()),
                         "false_positive": int(per_image.fp.sum()), "false_negative": int(per_image.fn.sum()),
                         "matched_with_valid_grams": len(rows)}
    return all_rows, counts, keys, official


def affine_predict(x, y, train, query):
    if len(train) < 3 or np.all(x[train] == x[train[0]]):
        return x[query]
    slope, offset = np.polyfit(x[train], y[train], 1)
    return offset + slope * x[query]


def normalized_term_vectors(names, terms):
    term_lists = [set(terms(value)) for value in names]
    vocabulary = {token: index for index, token in enumerate(sorted(set().union(*term_lists)))}
    matrix = np.zeros((len(names), len(vocabulary)), dtype=np.float32)
    for index, values in enumerate(term_lists):
        columns = [vocabulary[token] for token in values]
        matrix[index, columns] = 1. / np.sqrt(max(1, len(columns)))
    return matrix


def text_similarity(names):
    def words(value):
        return re.findall(r"[a-z0-9]+", value)
    def trigrams(value):
        value = "^" + " ".join(words(value)) + "$"
        return (value[index:index + 3] for index in range(len(value) - 2))
    lexical, character = (normalized_term_vectors(names, terms) for terms in (words, trigrams))
    same = .5 * (lexical @ lexical.T + character @ character.T)
    return np.maximum(same, 0.) ** 6


def retrieval(table, values, train, query, weights):
    order = train[np.argsort(values[train], kind="stable")]
    group_counts = Counter(table["group"][order])
    group_weight = np.array([1. / group_counts[g] for g in table["group"][order]])
    supported = weights[np.ix_(query, order)].astype(np.float64) * group_weight
    cumulative = np.cumsum(supported, axis=1)
    positions = np.argmax(cumulative >= cumulative[:, -1:] * .5, axis=1)
    return values[order[positions]]


def errors_for(values, target, group):
    error = np.abs(values - target)
    per_group = {key: float(error[group == key].mean()) for key in sorted(set(group))}
    return {"mae": float(error.mean()), "photographer_macro_mae": float(np.mean(list(per_group.values()))),
            "p90": float(np.quantile(error, .9)), "median_absolute_error": float(np.median(error)),
            "signed_error": float(np.mean(values - target)), "by_photographer": per_group}


def candidate_weights(table):
    lexical = text_similarity(table["model_name"])
    raw_log = np.log(table["raw"])
    mass_difference = abs(raw_log[:, None] - raw_log)
    features = table["features"]
    global_cosine = np.clip(features @ features.T, -1, 1)
    # Small additive contributions keep the prior defined on unseen dish names.
    name_kernel = .02 + lexical
    weights = {"name_only": [((), name_kernel)], "name_and_weight": [], "name_weight_and_photo": []}
    for mass in MASS_SCALES:
        joint = name_kernel * np.exp(-mass_difference / mass)
        weights["name_and_weight"].append(((mass,), joint))
        for vision in VISION_SCALES:
            weights["name_weight_and_photo"].append(((mass, vision), joint * np.exp((global_cosine - 1.) / vision)))
    return weights


def nested_calibration(table):
    groups, x, y = (table[key] for key in ("group", "raw", "actual"))
    outputs = {arm: np.empty(len(y)) for arm in ARMS}
    outputs["raw"][:] = x
    subset = np.arange(len(y))
    for picture in set(table["image"]):
        mask = table["image"] == picture
        outputs["author_loio_affine"][mask] = affine_predict(x, y, subset[~mask], subset[mask])

    weights = candidate_weights(table)
    decisions = {}
    for person in sorted(set(groups)):
        test = subset[groups == person]
        train = subset[groups != person]
        outputs["photographer_affine"][test] = affine_predict(x, y, train, test)
        priors = defaultdict(list)
        for i in train:
            priors[table["actual_name"][i]].append(y[i])
        default = float(np.median(y[train]))
        outputs["oracle_exact_name"][test] = [np.median(priors[table["actual_name"][i]])
                                                if table["actual_name"][i] in priors else default for i in test]
        remaining = sorted(set(groups[train]))
        decisions[person] = {}
        for arm, candidates in weights.items():
            trials = []
            for settings, kernel in candidates:
                inner = np.empty(len(y))
                for other in remaining:
                    fit = train[groups[train] != other]
                    hold = train[groups[train] == other]
                    inner[hold] = retrieval(table, y, fit, hold, kernel)
                blends = (1.,) if arm == "name_only" else BLENDS
                for blend in blends:
                    estimated = (1 - blend) * x[train] + blend * inner[train]
                    result = errors_for(estimated, y[train], groups[train])
                    trials.append((result["photographer_macro_mae"], result["mae"], settings, blend, kernel))
            macro, mae, settings, blend, kernel = min(trials, key=lambda result: result[:4])
            outputs[arm][test] = (1 - blend) * x[test] + blend * retrieval(table, y, train, test, kernel)
            decisions[person][arm] = {"kernel_scales": list(settings), "retrieval_share": blend,
                                      "inner_mae": mae, "inner_photographer_macro_mae": macro}
    return outputs, decisions


def scorer(rows, arms=ARMS):
    groups, truth = (np.array([row[key] for row in rows]) for key in ("group", "actual"))
    return {arm: errors_for(np.asarray([row[arm] for row in rows]), truth, groups) for arm in arms}


def paired_delta(rows, arm, baseline):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(abs(row[arm] - row["actual"]) - abs(row[baseline] - row["actual"]))
    samples = np.random.default_rng(20261125).integers(0, len(grouped), size=(5000, len(grouped)))
    sums = np.array([sum(values) for values in grouped.values()])
    counts = np.array([len(values) for values in grouped.values()])
    return np.quantile(sums[samples].sum(1) / counts[samples].sum(1), [.025, .975]).tolist()


def record_key(row):
    return row["image"], row["actual_name"], row["actual"]


def intersection(predictions, first, second):
    source = {model: {record_key(row): row for row in predictions[model] if row["unique_source_item"]}
              for model in (first, second)}
    shared = sorted(source[first].keys() & source[second].keys())
    combined = []
    for key in shared:
        a, b = (source[model][key] for model in (first, second))
        combined.append({"group": a["group"], "actual": a["actual"],
                         "first_raw": a["raw"], "first_calibrated": a["name_weight_and_photo"],
                         "second_raw": b["raw"], "second_calibrated": b["name_weight_and_photo"]})
    arms = ("first_raw", "first_calibrated", "second_raw", "second_calibrated")
    return {"photos": len({key[0] for key in shared}), "portions": len(shared),
            "first": first, "second": second, "metrics": scorer(combined, arms),
            "first_calibrated_minus_second_raw_bootstrap_95": paired_delta(combined, "first_calibrated", "second_raw")}


def summarize(predictions, metadata):
    results = {}
    for model, rows in predictions.items():
        score = scorer(rows)
        visual = "name_weight_and_photo"
        ref = ("raw", "name_only", "name_and_weight", "photographer_affine")
        advantages = {key: paired_delta(rows, visual, key) for key in ref}
        gate = all(score[visual][metric] <= .95 * score[key][metric] for key in ref
                   for metric in ("mae", "photographer_macro_mae")) and advantages["name_and_weight"][1] < 0.
        results[model] = {"source_coverage": metadata[model], "common_scored": len(rows),
                          "photos_scored": len({row["image"] for row in rows}), "arms": score,
                          "visual_error_difference_bootstrap_95": advantages, "visual_gate": gate}
    first = "qwen3.5:9b"
    cross = {other: intersection(predictions, first, other) for other in CONFIGS if other != first}
    return {"models": results, "same_measured_target_cross_model": cross,
            "primary_model": first, "primary_gate": results[first]["visual_gate"], "deployed": False}


def score(output):
    receipt = read(output / "photos.json")
    protocol = read(output / "protocol.json")
    content = plan()
    if ((output / "result.json").exists() or any(protocol[key] != value for key, value in content.items())
            or receipt["feature_sha256"] != sha256_file(output / "visual.npz")
            or receipt["protocol_sha256"] != sha256_file(output / "protocol.json")):
        raise ValueError("Frozen study assets changed or results already exist")
    with np.load(output / "visual.npz", allow_pickle=False) as cache:
        features = dict(zip(cache["ids"].tolist(), cache["vectors"], strict=True))
    source, metadata, _, original = source_data()
    by_model, decisions = {}, {}
    for model, original_rows in source.items():
        rows = [row for row in original_rows if row["image"] in features]
        table = {key: np.array([row[key] for row in rows])
                 for key in ("image", "group", "model_name", "actual_name", "actual", "raw")}
        table["features"] = np.array([features[row["image"]] for row in rows])
        forecasts, decisions[model] = nested_calibration(table)
        if len(rows) == len(original_rows) and model != "gpt-5.5":
            author_mae = float(np.mean(abs(table["actual"] - forecasts["author_loio_affine"])))
            if not np.isclose(author_mae, float(original[model]["mae_cal_cv"])):
                raise ValueError("Original affine leave-one-image-out result could not be replayed")
        for index, row in enumerate(rows):
            row.update({arm: float(values[index]) for arm, values in forecasts.items()})
        by_model[model] = rows
    atomic_json(output / "predictions.json", by_model)
    atomic_json(output / "inner_folds.json", decisions)
    result = summarize(by_model, metadata)
    atomic_json(output / "result.json", result | {
        "predictions_sha256": sha256_file(output / "predictions.json"),
        "decisions_sha256": sha256_file(output / "inner_folds.json"),
    })
    for model, metrics in result["models"].items():
        print(model, metrics["common_scored"], {key: round(arm["mae"], 2)
                                                for key, arm in metrics["arms"].items()}, flush=True)


def replay(output):
    result = read(output / "result.json")
    if (result.pop("predictions_sha256") != sha256_file(output / "predictions.json")
            or result.pop("decisions_sha256") != sha256_file(output / "inner_folds.json")):
        raise ValueError("Saved Mensa outcome bytes changed")
    metadata = {model: values["source_coverage"] for model, values in result["models"].items()}
    if result != summarize(read(output / "predictions.json"), metadata):
        raise ValueError("Saved metrics did not replay")
    atomic_json(output / "replay.json", {"reproduced": True, "result_sha256": sha256_file(output / "result.json")})
    print("Mensa scores replayed from frozen predictions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "score", "replay"))
    cli.add_argument("--device", choices=("cpu", "mps"), default="mps")
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.output, args.device)
    else:
        {"score": score, "replay": replay}[args.stage](args.output)
