"""Replay the locked beverage prompt on all weighed Singapore food-atlas photos."""

import argparse
from collections import Counter
import json
from pathlib import Path

from foodcal.open_food import OpenFoodRecognizer
from study_dfood_beverage_vlm import IMAGE_SIZE, MAX_TOKENS, MODEL, OUT, PROMPT, ROOT, SEED, digest, parsed_scene, read, write_new


ATLAS = ROOT / "data/processed/singapore_food_atlas_series_v1"
BOWL_NAMES = {"Soup, clear", "Soup, cream", "Congee", "Porridge"}


def predict(out):
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image, ImageOps

    previous = read(OUT / "protocol.json")
    if previous["prompt"] != PROMPT or previous["max_tokens"] != MAX_TOKENS or previous["image_processor_size"] != IMAGE_SIZE:
        raise ValueError("The primary beverage protocol changed")
    atlas = read(ATLAS / "audit.json")
    for name, h in atlas["output_sha256"].items():
        if digest(ATLAS / name) != h:
            raise ValueError(f"Singapore atlas manifest changed: {name}")
    source = read(ATLAS / "photos.json")
    if len(source) != 210 or len({r["series_group"] for r in source.values()}) != 67:
        raise ValueError("Frozen atlas size changed")
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "protocol.json", {
        "primary_prompt_protocol_sha256": digest(OUT / "protocol.json"),
        "script_sha256": digest(Path(__file__)),
        "source_sha256": atlas["output_sha256"],
        "rule": "Same fixed prompt, model, resize and no examples, threshold or tuning. "
                "Only drink_only outputs count as suppressions. Score all 210 atlas images, use source-defined 67 series. "
                "Report soup, congee and porridge separately without changing the full denominator.",
        "bowl_names": sorted(BOWL_NAMES),
    })
    OpenFoodRecognizer(MODEL)._verify_assets()
    model, processor = load(str(MODEL), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = IMAGE_SIZE.copy()
    prompt = apply_chat_template(processor, model.config, PROMPT, num_images=1)
    path = out / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as journal:
        for n, (photo, row) in enumerate(sorted(source.items()), start=1):
            path_rgb = ROOT / row["image_path"]
            if digest(path_rgb) != row["image_sha256"]:
                raise ValueError(f"Atlas image differs: {photo}")
            with Image.open(path_rgb) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            mx.random.seed(SEED)
            response = generate(model, processor, prompt, image=[image], temperature=0., max_tokens=MAX_TOKENS, verbose=False)
            print(json.dumps({"photo": photo, "series": row["series_group"], "sha256": row["image_sha256"],
                              "scene": parsed_scene(response.text), "raw": response.text}, ensure_ascii=False), file=journal, flush=True)
            if n % 20 == 0 or n == len(source):
                print(f"Singapore Food Atlas {n}/{len(source)}", flush=True)
    write_new(out / "prediction_lock.json", {"journal_sha256": digest(path), "protocol_sha256": digest(out / "protocol.json")})


def score(out):
    lock = read(out / "prediction_lock.json")
    protocol = read(out / "protocol.json")
    path = out / "predictions.jsonl"
    if digest(path) != lock["journal_sha256"] or digest(out / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("Atlas prediction journal must be locked")
    source = ATLAS / "answer_key.json"
    if digest(source) != protocol["source_sha256"][source.name]:
        raise ValueError("Atlas labels changed")
    answers = read(source)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len(rows) != 210 or {r["photo"] for r in rows} != answers.keys():
        raise ValueError("Missing atlas predictions")
    for r in rows:
        span = answers[r["photo"]]
        if r["sha256"] != span["image_sha256"]:
            raise ValueError("Source food label does not match the submitted RGB")
        r["food_name"] = span["food_name"]
    report = {}
    for name, sample in (("all_edible_foods", rows), ("soup_congee_porridge", [r for r in rows if r["food_name"] in BOWL_NAMES])):
        fired = [r for r in sample if r["scene"] == "drink_only"]
        report[name] = {
            "photos": len(sample), "series": len({r["series"] for r in sample}),
            "scenes": dict(Counter(r["scene"] or "invalid" for r in sample)),
            "would_suppress_photos": len(fired), "would_suppress_series": len({r["series"] for r in fired}),
            "suppressed_foods": [{"photo": r["photo"], "name": r["food_name"]} for r in fired],
        }
    write_new(out / "metrics.json", report)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("predict", "score"))
    cli.add_argument("--output", type=Path, default=OUT / "singapore_plate_sensitivity")
    args = cli.parse_args()
    (predict if args.phase == "predict" else score)(args.output)
