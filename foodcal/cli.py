"""Command-line entrypoints for the food-calorie course project."""
import argparse
import json
from pathlib import Path
import platform
import sys

from .data import load_config, make_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--config", default="configs/default.json")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--config", default="configs/clean_v2.json")
    prepare.add_argument("--images", default="data/raw/food-101")
    prepare.add_argument("--output")
    prepare.add_argument("--reviewed-duplicates", type=Path,
                         help="Hash-bound CSV of confirmed same-source pairs to isolate across splits")
    train = sub.add_parser("train")
    train.add_argument("--config", default="configs/clean_v2.json")
    train.add_argument("--manifest")
    train.add_argument("--output", required=True)
    train.add_argument("--mode", choices=["frozen", "last_block"], default="frozen")
    train.add_argument("--augment", action="store_true")
    train.add_argument("--device", default="auto")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--manifest", default="data/processed/food101_10_clean_v2/manifest.csv")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split", choices=["val", "test"], default="test")
    evaluate.add_argument("--device", default="auto")
    dpf = sub.add_parser("estimate-dpf", help="用已安装的 DPF-Nutrition 估计整餐可食重量")
    dpf.add_argument("--image", type=Path, required=True, help="本地餐盘照片")
    dpf.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.command == "check":
        import torch
        import torchvision
        from importlib.metadata import PackageNotFoundError, version
        from .detection import FoodDetector
        from .vireo_classifier import VireoFoodClassifier
        from .unified_classifier import UnifiedDishClassifier
        from .chinese_plate import ChinesePlateEstimator
        from .mixed_plate import mixed_backend
        from .named_portion import NamedPortionReference
        from .ingredient_photo_portion import IngredientPhotoPortion
        from .ingredient_retrieval_portion import IngredientRetrievalPortion
        from .nutrition import RECIPE_INGREDIENTS_PATH, chinese_menu_entries, load_nutrition
        from .regional_lookup import RegionalLookup
        from .open_food import OpenFoodRecognizer
        from .fpb import FPBFoodWeightEstimator
        from .dpf_mass import DpfMealEstimator
        try:
            transformers_version = version("transformers")
        except PackageNotFoundError:
            transformers_version = None
        config = load_config(args.config)
        chinese = VireoFoodClassifier()
        unified = UnifiedDishClassifier.for_web(config)
        pretrained = Path(config["model"]["pretrained_weights"])
        menu = chinese_menu_entries()
        plate = ChinesePlateEstimator()
        similar_portions = NamedPortionReference().info()
        ingredient_portions = IngredientPhotoPortion().info()
        ingredient_retrieval = IngredientRetrievalPortion().info()
        result = {"project": "food-calorie", "python": platform.python_version(), "python_executable": sys.executable,
                  "torch": torch.__version__, "torchvision": torchvision.__version__,
                  "mps_available": torch.backends.mps.is_available(), "cuda_available": torch.cuda.is_available(),
                  "classes": config["classes"], "pretrained_weights_exist": pretrained.is_file(),
                  "food_checkpoint_exists": Path("models/food10/best.pt").is_file(),
                  "detector_assets_exist": FoodDetector().available, "transformers": transformers_version,
                  "chinese_model_assets_exist": chinese.available,
                  "chinese_dish_class_count": len(chinese.classes),
                  "unified_dish_class_count": UnifiedDishClassifier.output_count,
                  "unified_dish_assets_exist": bool(unified and unified.available),
                  "unified_dish_model": unified.model_id if unified and unified.available else None,
                  "chinese_nutrition_references": len(menu),
                  "recipe_ingredient_references": len(load_nutrition(RECIPE_INGREDIENTS_PATH)["entries"]),
                  "published_serving_weights": sum("serving" in entry and not entry["serving"].get("method") for entry in menu.values()),
                  "derived_piece_weights": sum(entry.get("serving", {}).get("method") == "energy_ratio" for entry in menu.values()),
                  "regional_lookup_vocabulary": RegionalLookup().info()["names"],
                  "named_portion_reference_ready": similar_portions["ready"],
                  "named_portion_reference_food_count": len(similar_portions["foods"]),
                  "ingredient_photo_portion_ready": ingredient_portions["ready"],
                  "ingredient_photo_portion_food_count": len(ingredient_portions["foods"]),
                  "ingredient_retrieval_portion_ready": ingredient_retrieval["ready"],
                  "ingredient_retrieval_portion_food_count": len(ingredient_retrieval["foods"]),
                  "chinese_plate_tasks": plate.info()["tasks"],
                  "mixed_plate_backend": mixed_backend(),
                  "chinese_plate_named_mass_count": len((plate.config or {}).get("portion_radii", {})),
                  "open_food_assets_exist": OpenFoodRecognizer().available,
                  "open_food_vocabulary": "open_food_names",
                  "instance_mass_assets_exist": FPBFoodWeightEstimator().available,
                  "instance_mass_target_scope": "food_instance",
                  "mass_checkpoint_exists": Path("models/food_mass/best.pt").is_file(),
                  "mass_target_scope": "meal_total",
                  "dpf_meal_assets_exist": DpfMealEstimator().available,
                  "component_mass_checkpoint_exists": Path("models/food_components/best.pt").is_file(),
                  "component_mass_target_scope": "ingredient_group_totals",
                  "manifest_exists": Path(config["data"]["manifest"]).is_file(),
                  "note": "Environment check only; asset presence is not inference validation or food detection accuracy"}
    elif args.command == "prepare":
        config = load_config(args.config)
        result = make_manifest(args.images, args.output or Path(config["data"]["manifest"]).parent, config,
                               reviewed_duplicates=args.reviewed_duplicates)
    elif args.command == "train":
        from .training import train as run_train
        config = load_config(args.config)
        result = run_train(args.manifest or config["data"]["manifest"], config, args.output,
                           mode=args.mode, augment=args.augment, device=args.device)
    elif args.command == "estimate-dpf":
        from PIL import Image
        from .dpf_mass import DpfMealEstimator
        try:
            with Image.open(args.image) as image:
                result = DpfMealEstimator(device=args.device).estimate(image)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
            parser.exit(2, f"无法估计整餐重量。{exc}\n")
    else:
        from .training import evaluate as run_evaluate
        result = run_evaluate(args.manifest, args.checkpoint, args.output, split=args.split, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
