"""Run the frozen course ensemble on the original bytes uploaded by the browser."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from functools import lru_cache
from threading import Lock
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs/dfood_gpu_ensemble_20261209_v2"
CLI = ROOT / "scripts/study_dfood_gpu_ensemble.py"
CUDA_RUNTIME = ROOT / "runs/dfood_gpu_cuda126_python312"
GALLERY = ROOT / "runs/dfood_energy_public_676/gallery.npz"
SCOPE_LOCK = Lock()


class _ReferenceGallery(NamedTuple):
    vectors: np.ndarray
    normalized: np.ndarray
    floor: float
    people: np.ndarray
    grams: np.ndarray
    columns: dict


def _reference_support(vectors, people):
    """Calibrate a lower bound on similarity without matching a participant to themselves."""
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T
    same_person = people[:, None] == people[None, :]
    similarity[same_person] = -np.inf
    floor = float(np.quantile(similarity.max(axis=1), .01))
    return vectors, floor


@lru_cache(maxsize=1)
def _scope_assets():
    from transformers import AutoModel
    from .public_dfood_preview import require_digest

    directory = ROOT / "models/dinov2-small"
    spec = json.loads(GALLERY.with_name("model.json").read_text(encoding="utf-8"))
    require_digest(GALLERY, spec["assets_sha256"][GALLERY.name])
    for name, digest in spec["encoder_sha256"].items():
        require_digest(directory / name, digest)
    with np.load(GALLERY, allow_pickle=False) as gallery:
        vectors, people, grams = gallery["vectors"], gallery["people"], gallery["grams"]
        normalized, floor = _reference_support(vectors, people)
        records = _ReferenceGallery(vectors, normalized, floor, people, grams,
                                    {code: i for i, code in enumerate(spec["codes"])})
    encoder = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True).eval()
    return encoder, records


def _supported_references(image):
    import torch
    from .dino_patch_features import encode_single_rgb_batch
    from .public_dfood_preview import redact_scale

    with SCOPE_LOCK, torch.inference_mode():
        encoder, gallery = _scope_assets()
        vector = encode_single_rgb_batch([redact_scale(image)], encoder, "cpu")[0, 0].astype(np.float32)
    best_similarity = np.max(gallery.normalized @ (vector / np.linalg.norm(vector)))
    if not best_similarity >= gallery.floor:
        return None
    # Match the frozen mass estimator's stable ranking of the original stored vectors.
    order = np.argsort(-(vector[None] @ gallery.vectors.T)[0], kind="stable")
    return gallery, order


def _with_reference_ranges(candidates, gallery, order):
    """Attach the observed span of two to nine distinct participants' same-dish portions."""
    enriched = []
    for item in candidates:
        column = gallery.columns.get(item["food_id"])
        if column is None:
            enriched.append(item)
            continue
        weights = gallery.grams[order, column]
        donors = order[np.isfinite(weights) & (weights > 0)]
        # Keep the nearest positive weighed serving for each participant, then the nearest nine.
        _, first = np.unique(gallery.people[donors], return_index=True)
        nearest = donors[np.sort(first)[:9]]
        candidate = {**item, "reference_people": len(nearest)}
        if len(nearest) >= 2:
            amounts = gallery.grams[nearest, column]
            low, high = float(amounts.min()), float(amounts.max())
            density = item["kcal_per_100g_reference"]
            if np.isfinite([low, high, density]).all() and 0 < low <= item["estimated_g"] <= high and density >= 0:
                k_low, k_high = low * density / 100, high * density / 100
                if k_low <= item["estimated_kcal"] <= k_high:
                    candidate.update(reference_range_g=[low, high], kcal_low=k_low, kcal_high=k_high)
        enriched.append(candidate)
    return enriched


def _withhold(sha, status, message):
    return {"status": status, "scope_message": message, "image_sha256": sha,
            "candidates": [], "candidate_sum_kcal": None, "confirmation_required": True}


def predict_upload(image_bytes):
    from .public_dfood_preview import MAX_PHOTO_BYTES, read_photo

    if not 0 < len(image_bytes) <= MAX_PHOTO_BYTES:
        raise ValueError("请选择 8 MB 以内的餐盘照片。")
    if not (STUDY / "selection.json").is_file() or not CLI.is_file():
        raise RuntimeError("本机尚未安装课程混盘模型。")
    env = os.environ.copy()
    paths = [str(CUDA_RUNTIME)] if CUDA_RUNTIME.is_dir() else []
    paths.append(str(ROOT))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    with TemporaryDirectory(prefix="foodcal-mixed-plate-") as temp:
        upload = Path(temp) / "plate"
        output = Path(temp) / "prediction.json"
        upload.write_bytes(image_bytes)
        image, sha = read_photo(upload)
        reference = _supported_references(image)
        if reference is None:
            return _withhold(sha, "out_of_scope", "这张照片与实称餐盘参考图库差异较大，无法可靠估重。如果照片中只有一道菜，可切换到单菜识别。")
        try:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(CLI), "predict", "--run", str(STUDY),
                 "--output", str(output), str(upload)],
                cwd=ROOT, env=env, check=True, capture_output=True, timeout=240,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("混盘估算超时，请稍后重试。") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("本机未能运行混盘模型，请检查 CUDA 环境和课程模型文件。") from exc
        prediction = json.loads(output.read_text(encoding="utf-8"))
    row = prediction["rows"][0]
    if row.get("image_sha256") != sha:
        raise RuntimeError("模型未能读取当前照片。")
    if row.get("plate_box") is None:
        return _withhold(sha, "needs_review", "未能定位到单个清晰的餐盘，无法估算盘中各菜份量。")
    selected = row["predictions"]["selected"]
    if len(selected["candidates"]) < 2:
        return _withhold(sha, "needs_review", "未识别出多道可核对的菜品，无法给出混盘估算。")
    return {**selected, "candidates": _with_reference_ranges(selected["candidates"], *reference),
            "range_kind": "observed_min_max_distinct_reference_participants",
            "status": "estimated", "image_sha256": sha,
            "nutrition_source": prediction["nutrition_source"],
            "confirmation_required": prediction["confirmation_required"]}
