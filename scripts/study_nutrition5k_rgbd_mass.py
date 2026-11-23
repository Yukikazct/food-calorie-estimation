"""Compare measured-depth, RGB and combined models on the same Nutrition5k plates."""

import argparse
import base64
from hashlib import md5
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_dishseg_pilot import ROOT, digest_file, write_json


COHORT = ROOT / "runs/nutrition5k_rgbd_v1/cohort.json"
OUT = ROOT / "runs/nutrition5k_rgbd_v1/analysis"
PLANE_M = .359
PIXEL_AREA_CM2 = .005957
DEPTH_UNITS_PER_M = 10_000
ALPHAS = (.05, .2, 1., 4.)
ARMS = ("rgb", "depth", "combined")


def depth_geometry(raw):
    height, width = raw.shape
    yy, xx = np.ogrid[:height, :width]
    radius = ((xx - (width - 1)/2) / (.47 * width)) ** 2 + ((yy - (height - 1)/2) / (.47 * height)) ** 2
    # The public PNGs contain zeros and out-of-range samples.
    valid = (raw >= 1200) & (raw <= 4000)
    selected = valid & (radius <= 1)
    ring = valid & (radius >= .57) & (radius <= 1.12)
    if selected.sum() < 1000 or ring.sum() < 500:
        return None
    z = raw[selected].astype(np.float64) / DEPTH_UNITS_PER_M
    ring_m = raw[ring].astype(np.float64) / DEPTH_UNITS_PER_M
    reference = float(np.clip(np.quantile(ring_m, .60), .32, .39))
    pixel_area = PIXEL_AREA_CM2 * (z / PLANE_M) ** 2

    def volume(plane):
        height_cm = np.maximum(0, (plane - z - .003) * 100)
        return float(np.sum(height_cm * pixel_area)), float(np.sum(pixel_area[height_cm > 0]))

    fixed_v, fixed_a = volume(PLANE_M)
    local_v, local_a = volume(reference)
    q10, q50, q90 = np.quantile(z, [.1, .5, .9])
    features = np.array([np.log1p(fixed_v), np.log1p(local_v), np.log1p(fixed_a), np.log1p(local_a),
                         q10, q50, q90, reference, selected.sum() / (radius <= 1).sum()])
    return features, {"fixed_volume_cm3_proxy": fixed_v, "adaptive_volume_cm3_proxy": local_v,
                      "invalid_fraction": float(1 - valid.mean()), "estimated_reference_m": reference}


def load_rows(path):
    records = json.loads(path.read_text())["rows"]
    groups, image_hashes = set(), set()
    for row in records:
        if (row["official_split"] != "train" or row["split"] not in ("train", "val")
                or row["group_id"] in groups or row["rgb_sha256"] in image_hashes):
            raise ValueError("Scope, source capture group or image identity crossed the frozen cohort")
        groups.add(row["group_id"])
        image_hashes.add(row["rgb_sha256"])
    return records


def extract(rows, output):
    import torch
    from transformers import Dinov2Model
    from foodcal.chinese_portions import DINO_SHA, encoder_tokens

    encoder = ROOT / "models/dinov2-small"
    if digest_file(encoder / "model.safetensors") != DINO_SHA:
        raise ValueError("Unexpected visual encoder dataset")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    net = Dinov2Model.from_pretrained(encoder, local_files_only=True).to(device).eval()
    encoded, metadata, rejected = [], [], []
    for start in range(0, len(rows), 8):
        crops, pending = [], []
        for row in rows[start:start+8]:
            photo, raw_path = ROOT / row["rgb_path"], ROOT / row["depth_path"]
            if not raw_path.is_file():
                rejected.append({"id": row["dish_id"], "reason": "depth_unavailable"})
                continue
            raw_bytes = raw_path.read_bytes()
            if (len(raw_bytes) != int(row["depth_bytes"])
                    or base64.b64encode(md5(raw_bytes).digest()).decode() != row["depth_md5_base64"]
                    or digest_file(photo) != row["rgb_sha256"]):
                raise ValueError("Source bytes do not match the frozen cohort")
            with Image.open(raw_path) as image:
                depth = np.asarray(image)
                if depth.ndim != 2 or depth.dtype != np.uint16:
                    raise ValueError("Expected one-channel 16-bit integer depth")
            with Image.open(photo) as image:
                if depth.shape != (image.height, image.width):
                    raise ValueError("RGB and depth dimensions disagree")
                geometry = depth_geometry(depth)
                if geometry is None:
                    rejected.append({"id": row["dish_id"], "reason": "insufficient_usable_depth"})
                    continue
                crop = image.convert("RGB")
                crop.thumbnail((224, 224), Image.Resampling.BICUBIC)
                normalized = Image.new("RGB", (224, 224), (124, 116, 104))
                normalized.paste(crop, ((224-crop.width)//2, (224-crop.height)//2))
                crops.append(normalized)
                pending.append((row, geometry))
        if crops:
            with torch.inference_mode():
                visual = encoder_tokens(net, crops, "dino")[:, 0].float().cpu().numpy()
            for (row, (depth_features, details)), vector in zip(pending, visual, strict=True):
                norm = np.linalg.norm(vector)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid RGB embedding")
                metadata.append({"id": row["dish_id"], "split": row["split"], "group": row["group_id"], **details})
                encoded.append((depth_features, vector / norm))
        if start % 32 == 0:
            print(f"{start} of {len(rows)} input pairs scanned", flush=True)
    write_json(output / "coverage.json", {"cohort": len(rows), "matched": metadata, "excluded": rejected})
    if not encoded:
        raise ValueError("No files passed the recorded depth and input checks")
    geometry, visual = zip(*encoded, strict=True)
    with (output / "features.npz").open("xb") as fp:
        np.savez_compressed(fp, ids=[x["id"] for x in metadata], geometry=geometry, visual=visual)


def kernels(train, targets):
    geo, rgb = train
    query_geo, query_rgb = targets
    spread = np.maximum(1e-4, np.std(geo, axis=0))

    def radial(left, right):
        difference = (left[:, None, :] - right[None, :, :]) / spread
        return np.exp(-.5 * np.mean(difference ** 2, axis=2))

    def visual(left, right):
        return ((1 + left @ right.T) * .5) ** 2

    g = (radial(geo, geo), radial(query_geo, geo))
    r = (visual(rgb, rgb), visual(query_rgb, rgb))
    return {"depth": g, "rgb": r, "combined": tuple((a + b) * .5 for a, b in zip(g, r, strict=True))}


def predictions(train, targets, labels, settings):
    result = {}
    log_grams = np.log(labels)
    prior = np.median(log_grams)
    window = (float(labels.min()) * .4, float(labels.max()) * 1.5)
    for name, (fit, cross) in kernels(train, targets).items():
        result[name] = {}
        for alpha in settings[name]:
            weights = np.linalg.solve(fit + alpha * np.eye(len(fit)), log_grams - prior)
            result[name][alpha] = np.clip(np.exp(prior + cross @ weights), *window)
    return result


def score(rows, output):
    with np.load(output / "features.npz", allow_pickle=False) as f:
        table = {str(key): (g, x) for key, g, x in zip(f["ids"], f["geometry"], f["visual"], strict=True)}
    selected = {split: [r for r in rows if r["split"] == split and r["dish_id"] in table] for split in ("train", "val")}
    train, target = selected["train"], selected["val"]
    if len(train) < 25 or len(target) < 15:
        raise ValueError(f"Too few independent matched groups: {len(train)} train, {len(target)} validation")

    def arrays(records):
        pairs = [table[row["dish_id"]] for row in records]
        return tuple(np.array(a) for a in zip(*pairs, strict=True))

    train_arrays = arrays(train)
    train_grams = np.array([float(r["total_mass_grams"]) for r in train])
    all_train = np.arange(len(train))
    rng = np.random.default_rng(42)
    dev_folds = np.array_split(rng.permutation(all_train), 5)
    cv = {arm: {alpha: [] for alpha in ALPHAS} for arm in ARMS}
    for subset in dev_folds:
        kept = np.setdiff1d(all_train, subset)
        result = predictions(tuple(x[kept] for x in train_arrays), tuple(x[subset] for x in train_arrays),
                             train_grams[kept], {arm: ALPHAS for arm in ARMS})
        for arm in ARMS:
            for alpha in ALPHAS:
                cv[arm][alpha].extend(np.abs(result[arm][alpha] - train_grams[subset]).tolist())
    cv_mae = {arm: {alpha: float(np.mean(errors)) for alpha, errors in candidate.items()} for arm, candidate in cv.items()}
    settings = {arm: min(ALPHAS, key=lambda alpha: cv_mae[arm][alpha]) for arm in ARMS}
    chosen = {arm: [alpha] for arm, alpha in settings.items()}
    write_json(output / "selection.json", {"training": len(train), "cv_mae": cv_mae, "alpha_by_arm": settings,
                                           "features_sha256": digest_file(output / "features.npz")})
    predicted = predictions(train_arrays, arrays(target), train_grams, chosen)
    methods = {arm: predicted[arm][settings[arm]] for arm in ARMS}
    methods["training_median"] = np.repeat(np.median(train_grams), len(target))
    truth = np.array([float(r["total_mass_grams"]) for r in target])
    errors = {arm: np.abs(grams - truth) for arm, grams in methods.items()}
    summary = {arm: {"mae": float(e.mean()), "median_ae": float(np.median(e)),
                     "p90_ae": float(np.quantile(e, .9))} for arm, e in errors.items()}
    paired = [{"id": row["dish_id"], "actual": truth[i],
               **{arm: float(grams[i]) for arm, grams in methods.items()}} for i, row in enumerate(target)]
    result = {"validation": len(target), "planned_validation": sum(r["split"] == "val" for r in rows),
              "errors_grams": summary, "criterion": "combined improves on both RGB and depth by at least 5%",
              "passes_descriptive_gate": summary["combined"]["mae"] <= .95 * min(summary["rgb"]["mae"], summary["depth"]["mae"])}
    write_json(output / "predictions.json", paired)
    write_json(output / "validation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "score"))
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    rows = load_rows(args.cohort)
    settings = {"cohort_sha256": digest_file(args.cohort), "script_sha256": digest_file(Path(__file__)),
                "source": "https://github.com/google-research-datasets/Nutrition5k",
                "official_test_used": False, "depth_scale_per_m": DEPTH_UNITS_PER_M, "fixed_plane_m": PLANE_M,
                "pixel_area_at_plane_cm2": PIXEL_AREA_CM2,
                "notes": "One archived overhead capture per group and a common RGB-D availability denominator. "
                         "Plane and per-pixel area constants apply to the original fixed rig. "
                         "Five train-only group folds choose ridge strengths; development does not tune models."}
    protocol = args.output / "protocol.json"
    if args.stage == "extract":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(protocol, settings)
        extract(rows, args.output)
    else:
        if json.loads(protocol.read_text()) != settings:
            raise ValueError("The cohort or protocol changed after feature extraction")
        score(rows, args.output)


if __name__ == "__main__":
    main()
