"""Synthetic mixed-plate benchmark for multi-label food recognition.

This module composes 1-3 Food-101 dishes into a single plate.  It is a
software/benchmark construction, not evidence that the model solves real
canteen occlusion: source photographs are single dishes and the composites
have no real overlap annotations.

The design deliberately differs from the reference canteen project in its
layout probabilities, boundary treatment, threshold search and checkpoint
format; only the general research idea (synthetic plates + sigmoid multi-label
+ per-class thresholds) is shared.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .model import NORMALIZATION, _prepare_image


PLATE_FORMAT = "foodcal-multilabel-plate"
PLATE_VERSION = 1
DEFAULT_SIZE = 256
SPLIT_CODES = {"train": 1, "val": 2, "test": 3}
DEFAULT_MIX = ((1, .2), (2, .5), (3, .3))
EVAL_MIX = ((2, .5), (3, .5))


def _normalise_mix(sizes: Sequence[int], probabilities: Sequence[float]):
    if len(sizes) != len(probabilities) or not sizes:
        raise ValueError("sizes and probabilities must have the same nonzero length")
    pairs = []
    for size, probability in zip(sizes, probabilities):
        if type(size) is not int or size not in (1, 2, 3):
            raise ValueError("plate size must be 1, 2 or 3")
        if not isinstance(probability, (int, float)) or not math.isfinite(float(probability)) or probability < 0:
            raise ValueError("plate probabilities must be finite and nonnegative")
        pairs.append((size, float(probability)))
    if not any(probability > 0 for _, probability in pairs):
        raise ValueError("at least one plate size must have nonzero probability")
    if not math.isclose(sum(probability for _, probability in pairs), 1.0, abs_tol=1e-6):
        raise ValueError("plate probabilities must sum to one")
    return tuple(pairs)


def _plate_rng(seed: int, split: str, index: int):
    if split not in SPLIT_CODES:
        raise ValueError("unknown plate split")
    return np.random.default_rng([int(seed), SPLIT_CODES[split], int(index)])


def _cover(image: Image.Image, size: int, rng) -> Image.Image:
    image = _prepare_image(image)
    width, height = image.size
    scale = max(size / width, size / height)
    resized = image.resize((max(size, math.ceil(width * scale)), max(size, math.ceil(height * scale))),
                           Image.Resampling.BICUBIC)
    width, height = resized.size
    left = int(rng.integers(0, max(1, width - size + 1)))
    top = int(rng.integers(0, max(1, height - size + 1)))
    return resized.crop((left, top, left + size, top + size))


def _blur_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0:
        return mask.astype(np.float32)
    image = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    image = image.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(image, dtype=np.float32) / 255.0


def _blend_layers(images: Sequence[Image.Image], masks: Sequence[np.ndarray]) -> Image.Image:
    total = np.maximum(sum(masks), 1e-6)[..., None]
    canvas = np.zeros((masks[0].shape[0], masks[0].shape[1], 3), dtype=np.float32)
    for image, mask in zip(images, masks):
        canvas += np.asarray(image, dtype=np.float32) * mask[..., None]
    return Image.fromarray(np.clip(canvas / total, 0, 255).astype(np.uint8), mode="RGB")


def _split_masks(count: int, size: int, rng) -> list[np.ndarray]:
    if count == 2:
        angle = float(rng.uniform(0, math.pi))
        normal = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        distance = (xx - (size - 1) / 2) * normal[0] + (yy - (size - 1) / 2) * normal[1]
        first = (distance >= 0).astype(np.float32)
        masks = [first, 1.0 - first]
    else:
        # Three sectors with no tiny wedge: every sector gets at least 55 degrees.
        start = float(rng.uniform(0, 360))
        first = start + float(rng.uniform(75, 145))
        second = first + float(rng.uniform(75, 145))
        if second - start >= 300:
            second = start + 290
        boundaries = [start, first, second, start + 360]
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        angles = (np.degrees(np.arctan2(yy - (size - 1) / 2, xx - (size - 1) / 2)) - start) % 360
        masks = []
        for index in range(3):
            low = boundaries[index] - start
            high = boundaries[index + 1] - start
            masks.append(((angles >= low) & (angles < high)).astype(np.float32))
    radius = size * 0.025
    masks = [_blur_mask(mask, radius) for mask in masks]
    normalizer = np.maximum(sum(masks), 1e-6)
    return [mask / normalizer for mask in masks]


def _blob_mask(size: int, rng) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center_x = float(rng.uniform(.25, .75)) * size
    center_y = float(rng.uniform(.22, .78)) * size
    radius_x = float(rng.uniform(.14, .34)) * size
    radius_y = float(rng.uniform(.14, .34)) * size
    inside = (((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2 <= 1).astype(np.float32)
    return _blur_mask(inside, size * 0.035)


def compose_plate(images: Sequence[Image.Image], rng, size: int = DEFAULT_SIZE, layout: str | None = None) -> Image.Image:
    """Compose one to three already-opened images into a square plate."""
    if type(size) is not int or size < 64:
        raise ValueError("plate size must be an integer of at least 64")
    if not 1 <= len(images) <= 3:
        raise ValueError("a plate must contain one, two or three dishes")
    covers = [_cover(image, size, rng) for image in images]
    if len(covers) == 1:
        return covers[0]
    if layout is None:
        layout = "split" if rng.random() < .5 else "blobs"
    if layout not in ("split", "blobs"):
        raise ValueError("layout must be split or blobs")
    if layout == "split":
        return _blend_layers(covers, _split_masks(len(covers), size, rng))
    canvas = covers[0]
    for image in covers[1:]:
        mask = _blob_mask(size, rng)
        alpha = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8), mode="L")
        canvas = Image.composite(image, canvas, alpha)
    return canvas


def make_specs(rows: Sequence[dict], count: int, *, seed: int, split: str,
               sizes: Sequence[int] = (1, 2, 3), probabilities: Sequence[float] = (.2, .5, .3)) -> list[dict]:
    """Create deterministic plate recipes without reading any image bytes."""
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    if split not in SPLIT_CODES:
        raise ValueError("unknown plate split")
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError("no rows for plate split")
    by_label: dict[int, list[dict]] = {}
    for row in selected:
        by_label.setdefault(int(row["_label"]), []).append(row)
    labels = sorted(by_label)
    if len(labels) < 2:
        raise ValueError("mixed plates need at least two classes")
    pairs = _normalise_mix(sizes, probabilities)
    rng = np.random.default_rng([int(seed), SPLIT_CODES[split], 0])
    specs = []
    for index in range(count):
        size = int(rng.choice([pair[0] for pair in pairs], p=[pair[1] for pair in pairs]))
        chosen = rng.choice(labels, size=size, replace=False)
        source_ids = []
        for label in chosen:
            row = by_label[int(label)][int(rng.integers(0, len(by_label[int(label)])))]
            source_ids.append(row["sample_id"])
        plate_seed = int(rng.integers(0, 2 ** 32 - 1))
        layout = "single" if size == 1 else ("split" if rng.random() < .5 else "blobs")
        specs.append({"plate_id": f"{split}_{index:06d}", "split": split,
                      "labels": [int(label) for label in chosen], "sample_ids": source_ids,
                      "seed": plate_seed, "layout": layout})
    return specs


def validate_specs(specs: Sequence[dict], rows: Sequence[dict], class_names: Sequence[str]) -> None:
    by_id = {row["sample_id"]: row for row in rows}
    ids = set()
    for spec in specs:
        if spec.get("plate_id") in ids:
            raise ValueError("duplicate plate_id")
        ids.add(spec.get("plate_id"))
        labels, sources = spec.get("labels"), spec.get("sample_ids")
        if (not isinstance(labels, list) or not isinstance(sources, list)
                or not 1 <= len(labels) <= 3 or len(labels) != len(sources)
                or len(set(labels)) != len(labels)):
            raise ValueError("plate recipe has invalid labels or sources")
        if any(type(label) is not int or not 0 <= label < len(class_names) for label in labels):
            raise ValueError("plate label outside the configured vocabulary")
        seen = set()
        for label, sample_id in zip(labels, sources):
            row = by_id.get(sample_id)
            if row is None or row["split"] != spec["split"] or int(row["_label"]) != label:
                raise ValueError("plate source does not belong to its declared split and class")
            if sample_id in seen:
                raise ValueError("a plate cannot use one source image twice")
            seen.add(sample_id)
        if spec.get("layout") not in ("single", "split", "blobs"):
            raise ValueError("unknown plate layout")


def render_spec(spec: dict, rows_by_id: dict[str, dict], size: int = DEFAULT_SIZE) -> Image.Image:
    rng = np.random.default_rng(int(spec["seed"]))
    with Image.open(rows_by_id[spec["sample_ids"][0]]["_path"]) as first:
        images = [_prepare_image(first)]
    for sample_id in spec["sample_ids"][1:]:
        with Image.open(rows_by_id[sample_id]["_path"]) as image:
            images.append(_prepare_image(image))
    return compose_plate(images, rng, size=size, layout=None if spec["layout"] == "single" else spec["layout"])


def write_specs(path, specs: Sequence[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["plate_id", "split", "labels", "sample_ids", "seed", "layout"])
        writer.writeheader()
        for spec in specs:
            writer.writerow({**spec, "labels": ";".join(str(value) for value in spec["labels"]),
                             "sample_ids": ";".join(spec["sample_ids"])})


def read_specs(path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"plate_id", "split", "labels", "sample_ids", "seed", "layout"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError("plate recipe table has missing columns")
        specs = []
        for row in reader:
            try:
                labels = [int(value) for value in row["labels"].split(";") if value]
                sources = [value for value in row["sample_ids"].split(";") if value]
                seed = int(row["seed"])
            except (TypeError, ValueError) as exc:
                raise ValueError("plate recipe table has malformed values") from exc
            specs.append({"plate_id": row["plate_id"], "split": row["split"], "labels": labels,
                          "sample_ids": sources, "seed": seed, "layout": row["layout"]})
    return specs


def plate_transform(input_size: int = 224, augment: bool = False):
    if type(input_size) is not int or input_size < 32:
        raise ValueError("input_size must be an integer of at least 32")
    steps = [transforms.Lambda(_prepare_image),
             transforms.Resize(round(input_size * 256 / 224), interpolation=transforms.InterpolationMode.BILINEAR),
             transforms.CenterCrop(input_size)]
    if augment:
        steps.extend([transforms.RandomHorizontalFlip(),
                      transforms.ColorJitter(brightness=.18, contrast=.18, saturation=.18, hue=.02)])
    steps.extend([transforms.ToTensor(), transforms.Normalize(**NORMALIZATION)])
    return transforms.Compose(steps)


class PlateDataset(Dataset):
    """Render recipes on demand; deterministic for a given recipe seed."""

    def __init__(self, specs: Sequence[dict], rows_by_id: dict[str, dict], num_classes: int, *,
                 input_size: int = 224, augment: bool = False, size: int = DEFAULT_SIZE):
        self.specs = list(specs)
        self.rows_by_id = rows_by_id
        self.num_classes = int(num_classes)
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.size = size
        self.transform = plate_transform(input_size, augment)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        spec = self.specs[index]
        image = render_spec(spec, self.rows_by_id, self.size)
        return self.transform(image), multi_hot(spec["labels"], self.num_classes)


class RenderedPlateDataset(Dataset):
    def __init__(self, specs: Sequence[dict], image_dir, num_classes: int, *,
                 input_size: int = 224, augment: bool = False):
        self.specs = list(specs)
        self.image_dir = Path(image_dir)
        self.num_classes = int(num_classes)
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.transform = plate_transform(input_size, augment)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        spec = self.specs[index]
        path = self.image_dir / spec["split"] / (spec["plate_id"] + ".jpg")
        if not path.is_file():
            raise FileNotFoundError("Missing rendered plate: " + str(path))
        with Image.open(path) as image:
            tensor = self.transform(image)
        return tensor, multi_hot(spec["labels"], self.num_classes)


def multi_hot(labels: Iterable[int], width: int) -> torch.Tensor:
    target = torch.zeros(int(width), dtype=torch.float32)
    for label in labels:
        if type(label) is not int or not 0 <= label < width:
            raise ValueError("plate label outside the configured vocabulary")
        target[label] = 1.0
    return target


def predict_parts(probabilities: Sequence[float], threshold: float = .5, *,
                  class_thresholds: Sequence[float] | None = None, min_prob: float = .10,
                  max_parts: int = 3) -> list[int]:
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("probabilities must be a finite one-dimensional vector")
    if class_thresholds is not None and len(class_thresholds) != len(scores):
        raise ValueError("class thresholds must match the number of classes")
    selected = []
    for index in np.argsort(-scores):
        cutoff = float(class_thresholds[index]) if class_thresholds is not None else float(threshold)
        if scores[index] >= cutoff and scores[index] >= min_prob:
            selected.append(int(index))
            if len(selected) >= max_parts:
                break
    return selected


def component_metrics(truth: Sequence[Iterable[int]], probabilities: np.ndarray, threshold: float = .5, *,
                      class_thresholds: Sequence[float] | None = None, min_prob: float = .10,
                      max_parts: int = 3, class_names: Sequence[str] | None = None) -> dict:
    truth_sets = [set(int(value) for value in labels) for labels in truth]
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(truth_sets):
        raise ValueError("probabilities must have one row per plate")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values in [0, 1]")
    predictions = [predict_parts(row, threshold, class_thresholds=class_thresholds,
                                 min_prob=min_prob, max_parts=max_parts) for row in probabilities]
    tp = sum(len(true & set(pred)) for true, pred in zip(truth_sets, predictions))
    fp = sum(len(set(pred) - true) for true, pred in zip(truth_sets, predictions))
    fn = sum(len(true - set(pred)) for true, pred in zip(truth_sets, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {
        "sample_count": len(truth_sets), "threshold": float(threshold),
        "min_prob": float(min_prob), "max_parts": int(max_parts),
        "component_true_positive": int(tp), "component_false_positive": int(fp),
        "component_false_negative": int(fn), "component_precision": precision,
        "component_recall": recall, "component_f1": f1,
        "exact_match": float(np.mean([set(pred) == true for true, pred in zip(truth_sets, predictions)])),
        "mean_predicted_parts": float(np.mean([len(pred) for pred in predictions])),
        "empty_plate_rate": float(np.mean([len(pred) == 0 for pred in predictions])),
    }
    if class_names is not None:
        if len(class_names) != probabilities.shape[1]:
            raise ValueError("class names must match probability width")
        per_class = []
        for index, name in enumerate(class_names):
            class_tp = sum(index in true and index in set(pred) for true, pred in zip(truth_sets, predictions))
            class_fp = sum(index not in true and index in set(pred) for true, pred in zip(truth_sets, predictions))
            class_fn = sum(index in true and index not in set(pred) for true, pred in zip(truth_sets, predictions))
            p = class_tp / (class_tp + class_fp) if class_tp + class_fp else 0.0
            r = class_tp / (class_tp + class_fn) if class_tp + class_fn else 0.0
            per_class.append({"class_name": name, "support": int(class_tp + class_fn),
                              "precision": p, "recall": r,
                              "f1": 2 * p * r / (p + r) if p + r else 0.0})
        result["per_class"] = per_class
    return result


def fit_global_threshold(truth: Sequence[Iterable[int]], probabilities: np.ndarray, *,
                         low: float = .05, high: float = .90, step: float = .05) -> float:
    best, best_score = .5, -1.0
    for threshold in np.arange(low, high + step / 2, step):
        score = component_metrics(truth, probabilities, float(threshold))["component_f1"]
        if score > best_score + 1e-12:
            best, best_score = float(threshold), score
    return best


def fit_class_thresholds(truth: Sequence[Iterable[int]], probabilities: np.ndarray, *,
                         low: float = .10, high: float = .85, step: float = .01) -> list[float]:
    truth_sets = [set(int(value) for value in labels) for labels in truth]
    probabilities = np.asarray(probabilities, dtype=np.float64)
    thresholds = []
    for index in range(probabilities.shape[1]):
        best, best_score = .5, -1.0
        for threshold in np.arange(low, high + step / 2, step):
            tp = sum(index in true and scores[index] >= threshold for true, scores in zip(truth_sets, probabilities))
            fp = sum(index not in true and scores[index] >= threshold for true, scores in zip(truth_sets, probabilities))
            fn = sum(index in true and scores[index] < threshold for true, scores in zip(truth_sets, probabilities))
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            if f1 > best_score + 1e-12:
                best, best_score = float(threshold), f1
        thresholds.append(best)
    return thresholds


def single_label_metrics(truth: Sequence[Iterable[int]], probabilities: np.ndarray) -> dict:
    truth_sets = [set(int(value) for value in labels) for labels in truth]
    top1 = np.asarray(probabilities).argmax(axis=1)
    top3 = np.argsort(-np.asarray(probabilities), axis=1)[:, :3]
    return {
        "sample_count": len(truth_sets),
        "top1_in_plate": float(np.mean([int(pred) in true for pred, true in zip(top1, truth_sets)])),
        "top1_exact_plate": float(np.mean([{int(pred)} == true for pred, true in zip(top1, truth_sets)])),
        "top3_covers_all": float(np.mean([true <= set(int(value) for value in row) for true, row in zip(truth_sets, top3)])),
        "mean_predicted_parts": 1.0,
    }


def save_checkpoint(path, model, *, class_names, class_names_zh, input_size, metadata: dict) -> None:
    payload = {"format": PLATE_FORMAT, "version": PLATE_VERSION, "trained": True,
               "architecture": "mobilenet_v3_small", "state_dict": model.state_dict(),
               "class_names": list(class_names), "class_names_zh": list(class_names_zh),
               "input_size": input_size, "normalization": NORMALIZATION, **metadata}
    torch.save(payload, Path(path))


def load_checkpoint(path, device="cpu"):
    from .model import build_model, resolve_device
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != PLATE_FORMAT
            or payload.get("version") != PLATE_VERSION or payload.get("trained") is not True):
        raise ValueError("Expected a trained multi-label plate checkpoint")
    class_names = list(payload["class_names"])
    model = build_model(len(class_names))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(resolve_device(device)).eval()
    return model, payload


def json_dump(path, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
