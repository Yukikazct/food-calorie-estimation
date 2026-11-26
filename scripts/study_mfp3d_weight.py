"""Independent gram regression on the published MFP3D single-RGB depth split."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.chinese_portions import DINO_SHA
from foodcal.data import file_hash


DATA = ROOT / "data/raw/mfp3d_depth_v1"
SOURCE_SPLIT = ROOT / "runs/mfp3d_source_check_20261125/split_protocol.json"
DINO = ROOT / "models/dinov2-small"
WHEEL_SHA = "b51469890e58e85d5242e43aab29f5e9c7e526b951caab354f3ded4ac88e7b76"
OFFICIAL_TEST_ID = "1X6dCrYvsnmut7b8tQMwkVij60JaDhfOG"
OFFICIAL_TEST_BYTES = 65_781_077
MODALITIES = ("rgb", "cloud", "fusion")
ALPHAS = (.03, .15, .6, 2.4)
TARGETS = ("grams", "log_grams")
SEED = 42
RGB_MEAN = (.485, .456, .406)
RGB_STD = (.229, .224, .225)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_arrays(path, arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def import_h5py(package):
    if package is not None:
        if (package / "wheel.sha256").read_text().strip() != WHEEL_SHA:
            raise ValueError("Temporary h5py package does not identify the pinned arm64 wheel")
        sys.path.insert(0, str(package))
    return importlib.import_module("h5py")


def identities(source, expected):
    for name, shape in {"data": (expected, 1024, 3), "image": (expected, 3, 224, 224),
                        "weight": (expected,), "path": (expected,), "image_path": (expected,)}.items():
        if source[name].shape != shape:
            raise ValueError(f"Unexpected H5 {name} shape")
    rows = []
    for index, (point_path, image_path) in enumerate(zip(source["path"][:], source["image_path"][:], strict=True)):
        point = PurePosixPath(point_path.decode().replace("\\", "/"))
        image = PurePosixPath(image_path.decode().replace("\\", "/"))
        identity = point.parts[-3:-1]
        if len(identity) != 2 or identity != image.parts[-4:-2] or image.parts[-2] != "rgb":
            raise ValueError(f"Image and cloud identify different objects at row {index}")
        category, slug = identity
        rows.append({"row": index, "category": category, "object_id": slug,
                     "image_key": "/".join(image.parts[-4:]), "cloud_key": "/".join(point.parts[-4:])})
    if len({(row["category"], row["object_id"]) for row in rows}) != expected:
        raise ValueError("Duplicate class/object keys within H5")
    return rows


def training_roles(plan, rows):
    fit, val = (list(plan[key]) for key in ("fit", "val"))
    excluded = plan["excluded_train_rows"]
    if (len(fit) != 413 or len(val) != 103 or excluded != [218]
            or sorted(fit + val + excluded) != list(range(517))
            or (rows[218]["category"], rows[218]["object_id"]) != ("Crab", "new_crab_1")):
        raise ValueError("Frozen fit, validation or leakage exclusion changed")
    groups = [{rows[index]["object_id"] for index in role} for role in (fit, val)]
    if groups[0] & groups[1] or [len(group) for group in groups] != [412, 103]:
        raise ValueError("Object groups are shared across internal splits")
    return fit, val


def cloud_features(cloud):
    quantiles = np.quantile(cloud, [.02, .10, .25, .50, .75, .90, .98], axis=1).transpose(1, 0, 2)
    span = quantiles[:, -1] - quantiles[:, 0]
    centered = cloud - cloud.mean(axis=1, keepdims=True)
    covariance = centered.transpose(0, 2, 1) @ centered / cloud.shape[1]
    spread = np.sqrt(np.maximum(0, np.diagonal(covariance, axis1=1, axis2=2)))
    scale = np.maximum(spread, 1e-6)
    correlation = covariance / (scale[:, :, None] * scale[:, None, :])
    eigenvalues = np.sqrt(np.maximum(0, np.linalg.eigvalsh(covariance)))
    radial = np.quantile(np.linalg.norm(centered, axis=2), [.25, .50, .90, .98], axis=1).T
    products = np.column_stack((span[:, 0] * span[:, 1], span.prod(axis=1)))
    return np.column_stack((quantiles.reshape(len(cloud), -1), span, spread, eigenvalues, radial,
                            correlation[:, 0, 1], correlation[:, 0, 2], correlation[:, 1, 2], products)).astype(np.float32)


def check_encoder():
    weight_sha = file_hash(DINO / "model.safetensors")
    if weight_sha != DINO_SHA:
        raise ValueError("Frozen DINOv2 encoder SHA-256 does not match the project copy")
    return {"weight_sha256": weight_sha, "config_sha256": file_hash(DINO / "config.json")}


def extract_inputs(source, rows, indices, device):
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(DINO, local_files_only=True).to(device).eval()
    mean = torch.tensor(RGB_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).view(1, 3, 1, 1)
    vectors, clouds, image_digests, cloud_digests = [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(indices), 8):
            selected = indices[start:start + 8]
            rgb = source["image"][selected]
            cloud = source["data"][selected]
            if (not np.isfinite(rgb).all() or float(rgb.min()) < 0 or float(rgb.max()) > 1
                    or not np.isfinite(cloud).all()):
                raise ValueError("Expected finite float32 images in [0, 1] and finite point clouds")
            pixels = (torch.from_numpy(rgb).to(device) - mean) / std
            vector = model(pixel_values=pixels).last_hidden_state[:, 0]
            vectors.append(F.normalize(vector.float(), dim=1).cpu().numpy())
            clouds.append(cloud)
            for image, points in zip(rgb, cloud, strict=True):
                image_digests.append(sha256(np.ascontiguousarray(image, dtype="<f4").tobytes()).hexdigest())
                cloud_digests.append(sha256(np.ascontiguousarray(points, dtype="<f4").tobytes()).hexdigest())
            if start % 128 == 0:
                print(f"Encoded {max(0, start)}/{len(indices)} images", flush=True)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    cloud = np.concatenate(clouds)
    return {"row": np.asarray(indices), "rgb": np.concatenate(vectors), "cloud": cloud,
            "geometry": cloud_features(cloud), "image_sha256": np.asarray(image_digests),
            "cloud_sha256": np.asarray(cloud_digests),
            "category": np.asarray([rows[i]["category"] for i in indices]),
            "group": np.asarray([rows[i]["object_id"] for i in indices])}


def check_weights(weights):
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Expected strictly positive, finite source weights in grams")


def gram_metrics(prediction, grams, group):
    if not np.isfinite(prediction).all() or not (prediction > 0).all():
        raise ValueError("Model produced invalid grams")
    residual = prediction - grams
    absolute = np.abs(residual)
    group_errors = [absolute[group == key].mean() for key in np.unique(group)]
    return {"count": len(grams), "groups": len(group_errors), "mae_grams": float(absolute.mean()),
            "group_balanced_mae_grams": float(np.mean(group_errors)), "rmse_grams": float(np.sqrt(np.mean(residual**2))),
            "median_absolute_error_grams": float(np.median(absolute)), "p90_absolute_error_grams": float(np.quantile(absolute, .9)),
            "mean_error_grams": float(residual.mean()), "mape_percent": float(100 * np.mean(absolute / grams)),
            "wape_percent": float(100 * absolute.sum() / grams.sum())}


def better(metrics):
    return metrics["group_balanced_mae_grams"]


def baseline_weights(data, fit):
    classes = defaultdict(list)
    for index in fit:
        classes[str(data["category"][index])].append(index)
    return {"overall_median": float(np.median(data["grams"][fit])),
            "known_category_medians": {category: float(np.median(data["grams"][indices]))
                                       for category, indices in sorted(classes.items())
                                       if len(set(data["group"][indices])) >= 3}}


def predict_baselines(baselines, data):
    median = baselines["overall_median"]
    table = baselines["known_category_medians"]
    return {"fit_median": np.full(len(data["category"]), median),
            "known_category_median": np.asarray([table.get(category, median) for category in data["category"]])}


def standardizer(values, axes):
    mean = values.mean(axis=axes, dtype=np.float64).astype(np.float32)
    scale = np.maximum(values.std(axis=axes, dtype=np.float64), 1e-5).astype(np.float32)
    return mean, scale


def transform_parameters(data, fit):
    geometry_mean, geometry_scale = standardizer(data["geometry"][fit], 0)
    cloud_mean, cloud_scale = standardizer(data["cloud"][fit], (0, 1))
    log_mean, log_scale = standardizer(np.log(data["grams"][fit]), 0)
    grams = data["grams"][fit]
    return {"geometry_mean": geometry_mean, "geometry_scale": geometry_scale, "cloud_mean": cloud_mean,
            "cloud_scale": cloud_scale, "log_mean": log_mean, "log_scale": log_scale,
            "lower": float(grams.min() * .5), "upper": float(grams.max() * 2)}


def standardized(values, mean, scale):
    return np.clip((values - mean) / scale, -8, 8)


def kernel_parts(left, right, params):
    left_geom = standardized(left["geometry"], params["geometry_mean"], params["geometry_scale"])
    right_geom = standardized(right["geometry"], params["geometry_mean"], params["geometry_scale"])
    distance = ((left_geom**2).sum(axis=1, keepdims=True) + (right_geom**2).sum(axis=1)[None]
                - 2 * left_geom @ right_geom.T)
    cloud = np.exp(-.5 * np.maximum(0, distance) / left_geom.shape[1]).astype(np.float64)
    rgb = ((1 + np.clip(left["rgb"] @ right["rgb"].T, -1, 1)) / 2).astype(np.float64)**2
    return {"cloud": cloud, "rgb": rgb, "fusion": .5 * (rgb + cloud)}


def take_rows(arrays, indices):
    return {key: value[indices] for key, value in arrays.items()}


def estimate_kernel(kernel, weights, params):
    raw = kernel @ weights["coefficient"] + weights["center"]
    lower, upper = params["lower"], params["upper"]
    if weights["target"].item() == "log_grams":
        return np.exp(np.clip(raw, np.log(lower), np.log(upper)))
    return np.clip(raw, lower, upper)


def fit_kernels(data, fit, val, params, output):
    training, validation = take_rows(data, fit), take_rows(data, val)
    train_k = kernel_parts(training, training, params)
    test_k = kernel_parts(validation, training, params)
    candidates, winners = {}, {}
    for arm in MODALITIES:
        trials, best = [], None
        for target in TARGETS:
            labels = training["grams"] if target == "grams" else np.log(training["grams"])
            center = np.median(labels)
            for alpha in ALPHAS:
                weights = {"coefficient": np.linalg.solve(train_k[arm] + alpha * np.eye(len(labels)), labels - center),
                           "center": np.asarray(center), "target": np.asarray(target)}
                prediction = estimate_kernel(test_k[arm], weights, params)
                score = gram_metrics(prediction, validation["grams"], validation["group"])
                trial = {"family": "kernel", "target": target, "alpha": alpha, "validation": score}
                trials.append(trial)
                if best is None or better(score) < better(best[0]["validation"]):
                    best = trial, weights, prediction
        record, weights, prediction = best
        checkpoint = output / f"{arm}_kernel.npz"
        save_arrays(checkpoint, weights)
        candidates[arm] = trials
        winners[arm] = {**record, "checkpoint": checkpoint.name, "sha256": file_hash(checkpoint)}, prediction
    return candidates, winners


class LearnedHead(nn.Module):
    """Small point-set encoder and late fusion inspired by the paper's modality branches."""

    def __init__(self, arm, rgb_width, geometry_width):
        super().__init__()
        self.arm = arm
        if arm != "cloud":
            self.rgb = nn.Sequential(nn.LayerNorm(rgb_width), nn.Linear(rgb_width, 96), nn.SiLU(), nn.Dropout(.15))
        if arm != "rgb":
            self.points = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 64), nn.SiLU())
            self.geometry = nn.Sequential(nn.Linear(geometry_width, 32), nn.SiLU())
            self.cloud = nn.Sequential(nn.Linear(160, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(.15))
        self.regression = nn.Sequential(nn.Linear(192 if arm == "fusion" else 96, 48), nn.SiLU(),
                                        nn.Dropout(.15), nn.Linear(48, 1))

    def forward(self, rgb, cloud, geometry):
        features = []
        if self.arm != "cloud":
            features.append(self.rgb(rgb))
        if self.arm != "rgb":
            points = self.points(cloud)
            features.append(self.cloud(torch.cat((points.amax(dim=1), points.mean(dim=1), self.geometry(geometry)), dim=1)))
        return self.regression(torch.cat(features, dim=1)).squeeze(-1)


def head_inputs(data, params, device):
    cloud = standardized(data["cloud"], params["cloud_mean"], params["cloud_scale"])
    geometry = standardized(data["geometry"], params["geometry_mean"], params["geometry_scale"])
    return tuple(torch.from_numpy(values).to(device) for values in (data["rgb"], cloud, geometry))


def forecast_head(model, tensors, indices, params):
    model.eval()
    with torch.inference_mode():
        normalized = torch.cat([model(*(value[batch] for value in tensors)) for batch in indices.split(64)])
    log_grams = normalized.cpu().numpy().astype(np.float64) * params["log_scale"] + params["log_mean"]
    return np.exp(np.clip(log_grams, np.log(params["lower"]), np.log(params["upper"])))


def train_heads(data, fit, val, params, output, device, epochs):
    tensors = head_inputs(data, params, device)
    labels = (np.log(data["grams"]) - params["log_mean"]) / params["log_scale"]
    labels = torch.from_numpy(labels.astype(np.float32)).to(device)
    validation = torch.from_numpy(val).to(device)
    learned = {}
    for arm in MODALITIES:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = LearnedHead(arm, data["rgb"].shape[1], data["geometry"].shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.03)
        best, history = None, []
        for epoch in range(1, epochs + 1):
            model.train()
            shuffled = torch.from_numpy(rng.permutation(fit)).to(device)
            losses = []
            for batch in shuffled.split(32):
                prediction = model(*(value[batch] for value in tensors))
                loss = F.smooth_l1_loss(prediction, labels[batch], beta=.35)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            prediction = forecast_head(model, tensors, validation, params)
            score = gram_metrics(prediction, data["grams"][val], data["group"][val])
            history.append({"epoch": epoch, "fit_huber": float(torch.stack(losses).mean().cpu()), "validation": score})
            if best is None or better(score) < better(best[0]["validation"]):
                checkpoint_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best = history[-1], prediction, checkpoint_state
            if epoch - best[0]["epoch"] >= 16:
                break
        checkpoint = output / f"{arm}_neural.pt"
        result, prediction, state = best
        with checkpoint.open("xb") as stream:
            torch.save(state, stream)
        record = {"family": "learned", "target": "log_grams", "epoch": result["epoch"],
                  "validation": result["validation"], "checkpoint": checkpoint.name, "sha256": file_hash(checkpoint)}
        write_json(output / f"{arm}_history.json", history)
        learned[arm] = record, prediction
        print(f"{arm}: learned validation MAE {record['validation']['mae_grams']:.2f} g at epoch {record['epoch']}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
    return learned


def write_predictions(path, data, predictions):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["h5_row", "category", "object_id", "measured_grams", *predictions])
        for i, row in enumerate(data["row"]):
            writer.writerow([row, data["category"][i], data["group"][i], float(data["grams"][i]),
                             *(float(values[i]) for values in predictions.values())])


def snapshot(input_file, output, device, epochs, source_split):
    return {"scope": "Independent fixed single-RGB DINO and RGB-derived point-cloud adaptation of MFP3D's late fusion."
                     " Development uses only the downloaded train.h5. Test data is unused throughout fitting and selection.",
            "sources": {"mfp3d": "https://github.com/jingema99/MFP3D/tree/b6df6214f6f90c246084cff5fe452371b7fd22fd",
                        "paper": "https://arxiv.org/html/2411.10492", "metafood3d": "https://arxiv.org/html/2409.01966",
                        "train_file": str(input_file), "train_sha256": file_hash(input_file),
                        "source_split_path": str(source_split), "source_split_sha256": file_hash(source_split)},
            "artifact_directory": str(output), "implementation_sha256": file_hash(Path(__file__)),
            "device": device, "seed": SEED, "encoder": check_encoder(),
            "inputs": {"rgb": "DINOv2 Small CLS on [0,1] official H5 prepared RGB, ImageNet normalized; no added cropping or mask.",
                       "cloud": "H5 normalized RGB-derived relative XYZ. Handcrafted quantiles, moments, shape and span products are proxies, not metric volume.",
                       "supervision": "Official H5 weight in grams; no categories, reference weights, test mass, nutrition or volume supplied to learned arms."},
            "models": {"fit_median": "Median measured grams in fit.",
                       "known_category_median": "True source category as an oracle reference; require three fit groups, else global median.",
                       "kernel": {"targets": list(TARGETS), "alphas": list(ALPHAS),
                                  "rgb": "quadratic cosine", "cloud": "Gaussian on standardized geometry",
                                  "fusion": "mean of RGB and cloud kernels"},
                       "learned": {"epochs_max": epochs, "patience": 16, "batch_size": 32, "target": "standardized log grams",
                                   "architecture": "DINO projection, point-set mean/max-pool plus geometry, independent late-fusion head",
                                   "optimizer": "AdamW", "lr": .001, "weight_decay": .03, "huber_beta": .35}},
            "output_range": "Limit every learned prediction to half the smallest and twice the largest fit weight.",
            "selection_key": "Minimum validation group-balanced MAE per modality across predeclared families; ties keep first (kernel first).",
            "test_policy": "After selection, evaluate only fixed winners and baselines once on the original 107 test rows."
                           " Check overlap by exact prepared RGB/cloud and conservative object slug before reading test grams."
                           " If new exact duplicates exist, report all official rows and the disjoint subset separately."}


def develop(h5py, input_file, output, device, epochs, source_split):
    plan = read_json(source_split)
    protocol = snapshot(input_file, output, device, epochs, source_split)
    if protocol["sources"]["train_sha256"] != plan["source_train_sha256"]:
        raise ValueError("Official train.h5 does not match frozen source SHA")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    with h5py.File(input_file, "r") as source:
        rows = identities(source, 517)
        fit_rows, val_rows = training_roles(plan, rows)
        indices = sorted(fit_rows + val_rows)
        data = extract_inputs(source, rows, indices, device)
        data["grams"] = source["weight"][indices]
    check_weights(data["grams"])
    fit = np.flatnonzero(np.isin(data["row"], fit_rows))
    val = np.flatnonzero(np.isin(data["row"], val_rows))
    for fingerprint in ("image_sha256", "cloud_sha256"):
        if np.intersect1d(data[fingerprint][fit], data[fingerprint][val]).size:
            raise ValueError(f"Duplicate {fingerprint} crosses fixed fit/validation split")
    data["split"] = np.where(np.isin(data["row"], fit_rows), "fit", "val")
    save_arrays(output / "development_features.npz", data)
    write_json(output / "sample_ids.json", [{**rows[i], "split": str(data["split"][j]),
                                            "image_sha256": str(data["image_sha256"][j]),
                                            "cloud_sha256": str(data["cloud_sha256"][j])}
                                           for j, i in enumerate(indices)])
    params = transform_parameters(data, fit)
    save_arrays(output / "fit_preprocessing.npz", params)
    baselines = baseline_weights(data, fit)
    validation = take_rows(data, val)
    predictions = predict_baselines(baselines, validation)
    kernels, kernel_winners = fit_kernels(data, fit, val, params, output)
    for arm in MODALITIES:
        print(f"{arm}: kernel validation MAE {kernel_winners[arm][0]['validation']['mae_grams']:.2f} g", flush=True)
    learned_winners = train_heads(data, fit, val, params, output, device, epochs)
    selected = {}
    for arm in MODALITIES:
        result, forecast = min((kernel_winners[arm], learned_winners[arm]), key=lambda entry: better(entry[0]["validation"]))
        selected[arm], predictions[arm] = result, forecast
    primary = min(MODALITIES, key=lambda arm: better(selected[arm]["validation"]))
    metrics = {name: gram_metrics(forecast, validation["grams"], validation["group"])
               for name, forecast in predictions.items()}
    write_predictions(output / "validation_predictions.csv", validation, predictions)
    write_json(output / "validation_metrics.json",
               {"fit_records": len(fit), "fit_groups": len(np.unique(data["group"][fit])),
                "validation_records": len(val), "official_test_read": False, "predictions": metrics,
                "kernel_candidates": kernels, "learned_candidates": {name: record[0] for name, record in learned_winners.items()}})
    files_to_lock = ("development_features.npz", "fit_preprocessing.npz", "sample_ids.json",
                     "validation_metrics.json", "validation_predictions.csv")
    write_json(output / "selection.json", {"protocol_sha256": file_hash(output / "protocol.json"),
                                           "artifacts": {name: file_hash(output / name) for name in files_to_lock},
                                           "selected": selected, "primary": primary, "baselines": baselines,
                                           "selection_source": "Locked internal validation of official training file",
                                           "official_test_read": False})
    print(json.dumps({name: record["mae_grams"] for name, record in metrics.items()}, indent=2), flush=True)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive.items())


def verify_selection(output):
    lock = read_json(output / "selection.json")
    protocol = read_json(output / "protocol.json")
    if (lock.get("official_test_read") is not False or set(lock["selected"]) != set(MODALITIES)
            or lock["primary"] not in MODALITIES or file_hash(output / "protocol.json") != lock["protocol_sha256"]
            or protocol["implementation_sha256"] != file_hash(Path(__file__)) or protocol["encoder"] != check_encoder()):
        raise ValueError("Development selection or model implementation does not match the frozen candidate set")
    for name, digest in lock["artifacts"].items():
        if file_hash(output / name) != digest:
            raise ValueError(f"Changed selection evidence: {name}")
    for record in lock["selected"].values():
        if file_hash(output / record["checkpoint"]) != record["sha256"]:
            raise ValueError("Selected weight changed")
    return lock, protocol


def verify_test_file(path):
    with path.open("rb") as stream:
        magic = stream.read(8)
    if path.stat().st_size != OFFICIAL_TEST_BYTES or magic != b"\x89HDF\r\n\x1a\n":
        raise ValueError("Test H5 does not match the published file size and HDF5 signature")
    return {"file": str(path), "official_file_id": OFFICIAL_TEST_ID,
            "source": f"https://drive.google.com/file/d/{OFFICIAL_TEST_ID}/view",
            "bytes": OFFICIAL_TEST_BYTES, "sha256": file_hash(path), "hdf5_signature_verified": True}


def download_test(path, output):
    verify_selection(output)
    if not path.is_file():
        if path.parent != DATA or path.name != "test.h5":
            raise ValueError("New official test downloads must stay in the project's raw-data subdirectory")
        part = path.with_suffix(".h5.part")
        url = f"https://drive.usercontent.google.com/download?id={OFFICIAL_TEST_ID}&export=download&confirm=t"
        subprocess.run(["curl", "--fail", "--location", "--show-error", "--silent", "--retry", "3", "--retry-all-errors",
                        "--connect-timeout", "10", "--max-time", "240", "--max-filesize", str(OFFICIAL_TEST_BYTES),
                        "--output", str(part), url], check=True)
        verify_test_file(part)
        part.rename(path)
    result = verify_test_file(path)
    write_json(output / "official_test_download.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def locked_predictions(output, lock, training, testing, params, device):
    reference = take_rows(training, np.flatnonzero(training["split"] == "fit"))
    kernels = kernel_parts(testing, reference, params)
    tensors = head_inputs(testing, params, device)
    indices = torch.arange(len(testing["row"]), device=device)
    predictions = predict_baselines(lock["baselines"], testing)
    for arm, record in lock["selected"].items():
        checkpoint = output / record["checkpoint"]
        if record["family"] == "kernel":
            predictions[arm] = estimate_kernel(kernels[arm], load_arrays(checkpoint), params)
        elif record["family"] == "learned":
            model = LearnedHead(arm, testing["rgb"].shape[1], testing["geometry"].shape[1]).to(device)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            predictions[arm] = forecast_head(model, tensors, indices, params)
        else:
            raise ValueError("Unknown family in sealed selection")
    return predictions


def paired_delta(left, right, grams, groups):
    errors = np.abs(left - grams) - np.abs(right - grams)
    values = np.asarray([errors[groups == group].mean() for group in np.unique(groups)])
    rng = np.random.default_rng(SEED)
    resampled = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
    return {"groups": len(values), "mean_grams": float(values.mean()),
            "group_bootstrap_95_percentile_grams": list(map(float, np.quantile(resampled, [.025, .975])))}


def final_test(h5py, test_file, output, device):
    lock, protocol = verify_selection(output)
    download = read_json(output / "official_test_download.json")
    if verify_test_file(test_file) != download or (output / "official_test_metrics.json").exists():
        raise ValueError("Test file changed, or final evaluation already exists")
    training = load_arrays(output / "development_features.npz")
    params = load_arrays(output / "fit_preprocessing.npz")
    with h5py.File(test_file, "r") as source:
        rows = identities(source, 107)
        if (rows[38]["category"], rows[38]["object_id"]) != ("Crab", "new_crab_1"):
            raise ValueError("Recorded identity at the protected original test row changed")
        testing = extract_inputs(source, rows, list(range(107)), device)
        duplicate_checks = {key: np.flatnonzero(np.isin(testing[key], training[key])).tolist()
                            for key in ("group", "image_sha256", "cloud_sha256")}
        flagged = sorted({i for indices in duplicate_checks.values() for i in indices})
        predictions = locked_predictions(output, lock, training, testing, params, device)
        start_path = output / "official_test_opened.json"
        write_json(start_path, {"selection_sha256": file_hash(output / "selection.json"), "test_sha256": download["sha256"],
                                "scope": "Fixed forecasts have been computed. This run opens test weights once."})
        testing["grams"] = source["weight"][:]
    check_weights(testing["grams"])
    metrics = {arm: gram_metrics(pred, testing["grams"], testing["group"]) for arm, pred in predictions.items()}
    disjoint = np.setdiff1d(np.arange(len(rows)), flagged)
    summary = {"source": download, "selection_sha256": file_hash(output / "selection.json"), "primary": lock["primary"],
               "excluded_for_overlap_from_fit": [218], "original_test_rows": len(rows),
               "exact_overlap_checks": duplicate_checks, "device": device,
               "sample_count": len(rows), "metric_scope": "Official test, source weights opened once after fixed forecasts.",
               "by_arm": metrics, "known_category_prior_covered": sum(c in lock["baselines"]["known_category_medians"]
                                                                         for c in testing["category"]),
               "fusion_minus_rgb_mae": paired_delta(predictions["fusion"], predictions["rgb"], testing["grams"], testing["group"]),
               "frozen_development_protocol_sha256": lock["protocol_sha256"]}
    if flagged:
        summary["additional_exactly_disjoint_subset"] = {
            arm: gram_metrics(pred[disjoint], testing["grams"][disjoint], testing["group"][disjoint])
            for arm, pred in predictions.items()} if len(disjoint) else None
    write_json(output / "official_test_sample_ids.json", rows)
    write_predictions(output / "official_test_predictions.csv", testing, predictions)
    write_json(output / "official_test_metrics.json", summary)
    print(json.dumps({name: result["mae_grams"] for name, result in metrics.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "fetch-test", "final"))
    parser.add_argument("--output", type=Path, required=True, help="Development run directory")
    parser.add_argument("--training-file", type=Path, default=DATA / "train.h5")
    parser.add_argument("--test-file", type=Path, default=DATA / "test.h5")
    parser.add_argument("--split-protocol", type=Path, default=SOURCE_SPLIT)
    parser.add_argument("--h5py-package", type=Path, help="Temporary directory with the verified wheel extracted")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=64)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("epochs must be positive")
    torch.set_num_threads(2)
    output = args.output.resolve()
    started = monotonic()
    if args.stage == "fetch-test":
        download_test(args.test_file.resolve(), output)
    else:
        h5py = import_h5py(args.h5py_package)
        if args.stage == "develop":
            develop(h5py, args.training_file.resolve(), output, args.device, args.epochs, args.split_protocol.resolve())
        else:
            final_test(h5py, args.test_file.resolve(), output, args.device)
    print(f"Elapsed {monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
