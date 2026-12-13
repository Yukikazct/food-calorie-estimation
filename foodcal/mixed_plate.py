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
LOCAL_RUN = ROOT / "runs/dfood_local_base_v1"
MENU = ROOT / "data/processed/dfood_energy_public_676/menu.json"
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


def _nearest_portions(gallery, order, column):
    weights = gallery.grams[order, column]
    donors = order[np.isfinite(weights) & (weights > 0)]
    _, first = np.unique(gallery.people[donors], return_index=True)
    return gallery.grams[donors[np.sort(first)[:9]], column]


def _with_reference_ranges(candidates, gallery, order):
    """Attach the observed span of two to nine distinct participants' same-dish portions."""
    enriched = []
    for item in candidates:
        column = gallery.columns.get(item["food_id"])
        if column is None:
            enriched.append(item)
            continue
        amounts = _nearest_portions(gallery, order, column)
        candidate = {**item, "reference_people": len(amounts)}
        if len(amounts) >= 2:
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


def mixed_backend():
    """Prefer the original release where installed, otherwise use the local refit."""
    if not GALLERY.is_file() or not GALLERY.with_name("model.json").is_file():
        return None
    if (STUDY / "selection.json").is_file() and CLI.is_file() and sys.platform != "darwin":
        return "course_cuda"
    if (all((LOCAL_RUN / filename).is_file() for filename in
            ("selection.json", "protocol.json", "heads.safetensors", "metrics.json", "prediction_lock.json"))
            and MENU.is_file() and all((ROOT / "models" / name / "model.safetensors").is_file()
                                      for name in ("dinov2-small", "dinov2-base", "grounding-dino-tiny"))):
        try:
            selection = json.loads((LOCAL_RUN / "selection.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(selection, dict) and selection.get("selected") == "base_ensemble_recall":
            return "local_base"
    return None


@lru_cache(maxsize=1)
def _local_assets(device):
    from safetensors.torch import load_file
    from torch import nn
    from transformers import AutoModel
    from .chinese_portions import PlateLocator
    from .local_plate import SEEDS, THRESHOLD, base_head
    from .public_dfood_preview import require_digest
    from .vireo_classifier import CONFIG_SHA256, ENCODER_DIR, ENCODER_SHA256

    selection = json.loads((LOCAL_RUN / "selection.json").read_text(encoding="utf-8"))
    if selection["selected"] != "base_ensemble_recall":
        raise RuntimeError("本机混盘模型未通过开发和校准复核。")
    for name in ("protocol.json", "heads.safetensors", "metrics.json", "prediction_lock.json"):
        require_digest(LOCAL_RUN / name, selection["sha256"][name])
    protocol = json.loads((LOCAL_RUN / "protocol.json").read_text(encoding="utf-8"))
    if (tuple(protocol["seeds"]) != SEEDS or protocol["threshold"] != THRESHOLD
            or protocol["base_upstream"]["weights_sha256"] != ENCODER_SHA256):
        raise ValueError("混盘识别配置与训练记录不符。")
    for path in (MENU, GALLERY, GALLERY.with_name("model.json")):
        require_digest(path, protocol["sha256"][path.relative_to(ROOT).as_posix()])
    require_digest(ENCODER_DIR / "config.json", CONFIG_SHA256)
    require_digest(ENCODER_DIR / "model.safetensors", ENCODER_SHA256)
    codes = protocol["codes"]
    if codes != list(_scope_assets()[1].columns):
        raise ValueError("混盘分类头与参考图库的菜品顺序不符。")
    menu = {item["id"]: item for item in json.loads(MENU.read_text(encoding="utf-8"))}
    heads = nn.ModuleList(nn.ModuleDict({k: base_head(k, len(codes)) for k in ("region", "set")})
                          for _ in SEEDS)
    heads.load_state_dict(load_file(str(LOCAL_RUN / "heads.safetensors")))
    encoder = AutoModel.from_pretrained(ENCODER_DIR, local_files_only=True, use_safetensors=True)
    locator = PlateLocator(model_dir=ROOT / "models/grounding-dino-tiny", device="cpu")
    return locator, encoder.to(device).eval(), heads.to(device).eval(), codes, menu


def _local_prediction(image, sha, reference, device):
    import torch
    from .chinese_portions import plate_box
    from .context_mass import letterbox_tensor
    from .local_plate import THRESHOLD, encode_crops, scores
    from .model import resolve_device
    from .public_dfood_preview import NUTRITION_SOURCE, ellipse_view, redact_scale

    device = resolve_device(device)
    gallery, order = reference
    with SCOPE_LOCK, torch.inference_mode():
        locator, encoder, heads, codes, menu = _local_assets(device)
        box = plate_box(image, locator)
        if box is None:
            return _withhold(sha, "needs_review", "未能定位到单个清晰的餐盘，无法估算盘中各菜份量。")
        pixels = letterbox_tensor(redact_scale(ellipse_view(image, box)))[None].to(device)
        values = scores(heads, encode_crops(encoder, pixels).to(device))[0]
    items = []
    for j in np.argsort(-values, kind="stable"):
        if values[j] < THRESHOLD:
            break
        amounts = _nearest_portions(gallery, order, j)
        if not len(amounts):
            continue
        grams = float(np.median(amounts))
        entry = menu[codes[j]]
        density = entry["kcal_per_100g"]
        items.append({"food_id": codes[j], "name": entry["name"], "name_en": entry["name_en"],
                      "estimated_g": grams, "score": float(values[j]),
                      "kcal_per_100g_reference": density, "estimated_kcal": grams * density / 100})
    selected = {"arm": "base_ensemble_recall", "candidates": items,
                "candidate_sum_kcal": sum(item["estimated_kcal"] for item in items)}
    return _result(sha, selected, reference, NUTRITION_SOURCE, True)


def _result(sha, selected, reference, source, confirmation):
    if len(selected["candidates"]) < 2:
        return _withhold(sha, "needs_review", "未识别出多道可核对的菜品，无法给出混盘估算。")
    return {**selected, "candidates": _with_reference_ranges(selected["candidates"], *reference),
            "range_kind": "observed_min_max_distinct_reference_participants",
            "status": "estimated", "image_sha256": sha,
            "nutrition_source": source, "confirmation_required": confirmation}


def predict_upload(image_bytes, device="auto"):
    from .public_dfood_preview import MAX_PHOTO_BYTES, read_photo

    if not 0 < len(image_bytes) <= MAX_PHOTO_BYTES:
        raise ValueError("请选择 8 MB 以内的餐盘照片。")
    backend = mixed_backend()
    if not backend:
        raise RuntimeError("本机尚未安装混盘模型或称重参考库，请按 README 准备本地资产。")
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
        if backend == "local_base":
            return _local_prediction(image, sha, reference, device)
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
    return _result(sha, row["predictions"]["selected"], reference,
                   prediction["nutrition_source"], prediction["confirmation_required"])
