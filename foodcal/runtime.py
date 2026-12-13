"""Stable local service identities for safe launcher reuse.

The server freezes these values when it starts or successfully loads its first
classifier. Recomputing them from changed files would disguise stale memory.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

IDENTITY_VERSION = 3
IDENTITY_KEYS = ("identity_version", "resolved_checkpoint", "requested_device", "requested_detector_device",
                 "config_sha256", "implementation_sha256", "checkpoint_sha256", "auxiliary_assets")


def file_sha256(path):
    """Return None for an absent checkpoint; hash existing files incrementally."""
    path = Path(path)
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"模型路径不是文件：{path}")
    if path.stat().st_size >= 64 * 1024 * 1024:
        path = path.resolve()
        stat = path.stat()
        fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return _large_file_hash(str(path), fingerprint)
    return _digest(path)


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


@lru_cache(maxsize=32)
def _large_file_hash(path, fingerprint):
    digest = _digest(Path(path))
    stat = Path(path).stat()
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != fingerprint:
        raise ValueError("模型文件在校验过程中变化，请使用稳定文件后重试")
    return digest


def implementation_hash(package_dir=None):
    """Hash backend package source; live-served static HTML/JS is excluded."""
    directory = Path(package_dir) if package_dir is not None else Path(__file__).parent
    files = sorted([*directory.glob("*.py"), *directory.glob("*.m"), *directory.glob("single_dish_gate.json"),
                    *directory.glob("vireo_labels.json")])
    if not files:
        raise ValueError("未找到服务端实现文件，无法确认运行版本")
    result = hashlib.sha256()
    for path in files:
        result.update(path.name.encode("utf-8") + b"\0")
        result.update(bytes.fromhex(file_sha256(path)))
    return result.hexdigest()


def instance_identity(config, checkpoint, requested_device, *, implementation_sha256=None,
                      checkpoint_sha256=None, effective_device=None, requested_detector_device="cpu",
                      effective_detector_device=None, auxiliary_assets=None):
    """Describe configuration and the model actually loaded by the server."""
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if auxiliary_assets is None:
        root = Path(__file__).resolve().parents[1]
        auxiliary_assets = {name: file_sha256(root / path) for name, path in {
            "chinese_portion_menu": "data/chinese_portion_menu.json",
            "meal_allocation_prior": "data/meal_allocation_prior.json",
            "portion_photo_catalog": "foodcal/static/portion-photos/catalog.json",
            "cfs_prepared_foods": "data/cfs_prepared_foods.json",
            "cfs_regional_foods": "data/cfs_regional_foods.json",
            "taiwan_brand_foods": "data/taiwan_brand_foods.json",
            "omnifood_recipe_foods": "data/omnifood_recipe_foods.json",
            "usda_chinese_foods": "data/usda_chinese_foods.json",
            "recipe_ingredients": "data/recipe_ingredients.json",
            "regional_menu": "data/regional_dishes.json",
            "regional_model": "models/regional-menu/config.json",
            "regional_gallery_model": "models/regional-menu-v2/config.json",
            "regional_gallery_weights": "models/regional-menu-v2/gallery.npz",
            "regional_graph": "models/taiwan-food-101/inference.pb",
            "regional_labels": "models/taiwan-food-101/labels.json",
            "chinese_plate_config": "models/chinese-plate/config.json",
            "chinese_plate_external": "models/chinese-plate/external_validation.json",
            "chinese_plate_total": "models/chinese-plate/total.safetensors",
            "chinese_plate_portion": "models/chinese-plate/portion.safetensors",
            "chinese_plate_presence": "models/chinese-plate/presence.safetensors",
            "named_portion_gallery": "models/named-portion-reference/gallery.npz",
            "ingredient_photo_config": "models/ingredient-photo-portion/config.json",
            "ingredient_photo_head": "models/ingredient-photo-portion/head.pt",
            "ingredient_retrieval_model": "models/ingredient-retrieval-portion/estimator.npz",
            "region_bag_preview": "runs/dfood_region_bag_cli_v1/model.json",
            "set_prediction_model": "runs/dfood_set_prediction_v1/model.json",
            "set_prediction_weights": "runs/dfood_set_prediction_v1/head.safetensors",
            "set_prediction_adapter": "scripts/predict_dfood_web_preview.py",
            "chinese_plate_total_correction": "models/chinese-plate/total_correction.json",
            "chinese_plate_portion_correction": "models/chinese-plate/portion_correction.json",
            "chinese_weights": "models/chinese-food-resnet50/model.safetensors",
            "vireo_weights": "models/vireofood172/head.safetensors",
            "vireo_encoder_weights": "models/dinov2-base/model.safetensors",
            "vireo_encoder_config": "models/dinov2-base/config.json",
            "unified_dish_head": "models/unified-dishes/head.safetensors",
            "unified_dish_labels": "models/unified-dishes/class_ids.json",
            "local_unified_selection": "models/unified-dishes-local/selection.json",
            "local_unified_head": "models/unified-dishes-local/head.safetensors",
            "local_unified_labels": "models/unified-dishes-local/class_ids.json",
            "local_unified_protocol": "models/unified-dishes-local/protocol.json",
            "local_unified_validation": "models/unified-dishes-local/validation.json",
            "mixed_local_selection": "runs/dfood_local_base_v1/selection.json",
            "mixed_local_heads": "runs/dfood_local_base_v1/heads.safetensors",
            "mixed_local_protocol": "runs/dfood_local_base_v1/protocol.json",
            "mixed_menu": "data/processed/dfood_energy_public_676/menu.json",
            "mixed_gallery": "runs/dfood_energy_public_676/gallery.npz",
            "mixed_gallery_spec": "runs/dfood_energy_public_676/model.json",
            "chinese_config": "models/chinese-food-resnet50/config.json",
            "mass_weights": "models/food_mass/best.pt",
            "dpf_graph": "models/dpf-nutrition/dpf_nutrition.py",
            "dpf_weights": "models/dpf-nutrition/dpf_nutrition_food2k.pt",
            "dpf_depth_weights": "models/depth-anything-v2-small/model.safetensors",
            "dpf_depth_config": "models/depth-anything-v2-small/config.json",
            "dpf_depth_preprocessing": "models/depth-anything-v2-small/preprocessor_config.json",
            "component_weights": "models/food_components/best.pt",
            "open_food_weights": "models/chinese-vlm-qwen3-2b/model.safetensors",
            "open_food_provenance": "models/chinese-vlm-qwen3-2b/provenance.json",
            "fpb_weights": "models/fpb-food-weight/model.safetensors",
            "fpb_context_mass": "runs/context_mass_v2/best.pt",
            "fpb_config": "models/fpb-food-weight/config.json",
            "fpb_provenance": "models/fpb-food-weight/provenance.json"}.items()}
        from .open_food import ASSETS
        if auxiliary_assets["chinese_plate_config"] is not None:
            auxiliary_assets.update({name:file_sha256(root / path) for name,path in {
                "chinese_plate_dino":"models/dinov2-small/model.safetensors",
                "chinese_plate_clip":"models/chinese-clip-vit-base-patch16/pytorch_model.bin",
                "chinese_plate_depth":"models/depth-anything-v2-small/model.safetensors",
                "chinese_plate_locator":"models/grounding-dino-tiny/model.safetensors"}.items()})
        auxiliary_assets.update({"open_food_" + name: file_sha256(root / "models/chinese-vlm-qwen3-2b" / name)
                                 for name in ASSETS if name != "model.safetensors"})
    return {"identity_version": IDENTITY_VERSION,
            "resolved_checkpoint": str(Path(checkpoint).resolve()),
            "requested_device": str(requested_device),
            "requested_detector_device": str(requested_detector_device),
            "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "implementation_sha256": implementation_sha256 or implementation_hash(),
            "checkpoint_sha256": checkpoint_sha256,
            "auxiliary_assets": auxiliary_assets,
            "effective_device": str(effective_device) if effective_device is not None else None,
            "effective_detector_device": str(effective_detector_device) if effective_detector_device is not None else None}


def identity_differences(expected, actual):
    """Treat absent legacy identities as unknown, rather than safe to reuse."""
    if not isinstance(actual, dict) or any(key not in actual for key in IDENTITY_KEYS):
        return ["missing_identity"]
    return [key for key in IDENTITY_KEYS
            if type(expected[key]) is not type(actual[key]) or expected[key] != actual[key]]
