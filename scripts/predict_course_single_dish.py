"""Predict from photo pixels and estimate kcal under a stated USDA household portion."""

import argparse
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch

from foodcal.model import image_transform, load_classifier, resolve_device
from foodcal.nutrition import estimate_calories, load_nutrition, usda_reference_entries
from foodcal.training import ROOT, _sha, _write_json
from foodcal.dino_classifier import pooled_features
from study_food10_dino_probe import CONFIG, ENCODER_SHA, INCUMBENT, load_encoder, predict_head, read


# Each class has one documented household measure. The measurement assumptions are
# fixed independently of any test photo, and the serving is never read from an answer.
PORTIONS = {
    "pizza": (2708615, 303670),                # one slice of a medium thin-crust pizza
    "hamburger": (2706920, 296499),            # one unspecified hamburger
    "french_fries": (170698, 87096),           # one medium serving of fast-food fries
    "hot_dog": (2707060, 297017),              # one hot dog with bun
    "fried_rice": (2708953, 305369),           # one cup of chicken fried rice
    "gyoza": (2708705, 304630),                # one cup of pan-fried dumplings
    "sushi": (2708961, 305388),                # one cup of California rolls
    "ice_cream": (167575, 81667),              # half a cup of vanilla ice cream
    "waffles": (175039, 95483),                # one 7-inch round plain waffle
    "spaghetti_bolognese": (2708825, 304983),  # one cup of spaghetti with tomato/meat sauce
}


def get_portions(nutrition):
    variants = usda_reference_entries(nutrition["entries"])
    portions = {}
    for name, (record, portion_id) in PORTIONS.items():
        entry = variants[f"fdc_{record}"]
        if entry["base_class_name"] != name:
            raise ValueError(f"Reference belongs to a different category: {record}")
        serving, = [s for s in entry["servings"] if s["id"] == str(portion_id)]
        portions[name] = serving
    return portions


@torch.inference_mode()
def predict(images, run, device, *, use_incumbent=False):
    lock = read(run / "selection.json")
    study = read(run / "protocol.json")
    config = read(CONFIG)
    classes = config["classes"]
    if study["classes"] != classes:
        raise ValueError("Selected classifier has different labels")
    model_name = "mobilenet" if use_incumbent else lock["selected"]
    if model_name == "dino_base":
        path = run / "head.safetensors"
        if _sha(path) != lock["head_sha256"] or study["encoder_sha256"] != ENCODER_SHA:
            raise ValueError("Selected model weights have changed")
        encoder = load_encoder(device)
        head = {key: val.to(device) for key, val in load_file(str(path)).items()}
        def classify(x):
            return predict_head(pooled_features(encoder, x), head)
    elif model_name == "mobilenet":
        path = INCUMBENT / "checkpoint.pt"
        if _sha(path) != study["incumbent_sha256"]:
            raise ValueError("MobileNet checkpoint has changed")
        model, metadata = load_classifier(path, device)
        if metadata["class_names"] != classes:
            raise ValueError("Unexpected labels")
        def classify(x):
            return model(x).softmax(dim=-1)
    else:
        raise ValueError("Unknown selection")
    nutrition = load_nutrition(ROOT / "data/nutrition.json")
    portions = get_portions(nutrition)
    transform = image_transform(224)
    rows = []
    for photo in images:
        with Image.open(photo) as image:
            probs = classify(transform(image).unsqueeze(0).to(device))[0].cpu()
        top = [{"class_name": classes[i], "name_zh": config["class_names_zh"][i],
                "score": probs[i].item()} for i in probs.argsort(descending=True)[:3].tolist()]
        name = top[0]["class_name"]
        serving = portions[name]
        estimate = estimate_calories(nutrition, name, serving["grams"])
        low, high = estimate["kcal_low"], estimate["kcal_high"]
        rows.append({
            "file": photo.name, "image_sha256": _sha(photo), "top3": top,
            "reference_serving_g": serving["grams"], "reference_serving_label": serving["label"],
            "reference_serving_url": serving["source"], "reference_density_urls": estimate["sources"],
            "estimated_kcal": (low + high) / 2, "recipe_interval_kcal": [low, high],
        })
    return {
        "model": model_name, "selection_sha256": _sha(run / "selection.json"),
        "food10_weights_sha256": _sha(path), "recipe_range_source_sha256": _sha(ROOT / "data/nutrition.json"),
        "servings_source_sha256": _sha(ROOT / "data/nutrition_sources/usda_portions.json"),
        "method": "Image top-1 class; fixed USDA household serving for that class; midpoint of kcal range for that mass.",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--model-run", type=Path, default=ROOT / "runs/course_food10_dino_20261209")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--incumbent", action="store_true", help="Use the recorded Windows MobileNet comparison")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    result = predict(args.images, args.model_run, resolve_device(args.device), use_incumbent=args.incumbent)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    _write_json(args.output, result)
    _write_json(args.output.with_suffix(".lock.json"), {"predictions_sha256": _sha(args.output)})


if __name__ == "__main__":
    main()
