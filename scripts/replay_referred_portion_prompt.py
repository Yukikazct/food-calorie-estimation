"""Replay the public Food-R1 referred-ingredient prompt with a verified local VLM."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
from statistics import mean, median

from PIL import Image, ImageOps

from study_dfood_reference_photo_delta import ROOT, load_cohorts, read, write_new

SOURCE = ROOT / "runs/food_r1_referred_ingredients_v1"
OUTPUT = ROOT / "runs/food_r1_prompt_qwen2b_v1"
BASE = ROOT / "models/chinese-vlm-qwen3-2b"
RELEASE = ROOT / "models/food-r1"
MODEL_RECEIPT = ROOT / "runs/food_r1_local_v1/official_weights.json"
NUMBER = r"(\d+(?:\.\d+)?)"
MASS = re.compile(r"\bIt\s+weighs\s+" + NUMBER + r"\s*g\b", re.IGNORECASE)
ANSWER = re.compile(r"\s*<answer>(.*?)</answer>\s*", re.IGNORECASE | re.DOTALL)
DATASETS = ("dfood", "nutrition5k")
IMAGE_SIZE = {"shortest_edge": 65536, "longest_edge": 262144}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_inputs():
    source = read(SOURCE / "protocol.json")
    groups = {}
    for kind in DATASETS:
        name = f"{kind}_inputs.json"
        if digest(SOURCE / name) != source["outputs_sha256"][name]:
            raise ValueError("Changed image job list")
        groups[kind] = read(SOURCE / name)
        if len({job["query_id"] for job in groups[kind]}) != len(groups[kind]):
            raise ValueError("Repeated target query")
    return source, groups


def parse(text):
    block = ANSWER.fullmatch(text)
    if block is None:
        return None
    weights = MASS.findall(block[1])
    if len(weights) != 1:
        return None
    grams = float(weights[0])
    return grams if 0. <= grams <= 5000. else None


def generate(output, use_release):
    import mlx.core as mx
    from mlx_vlm import generate as mlx_generate, load

    from foodcal.open_food import ASSETS, MODEL_ID, REVISION

    _, groups = frozen_inputs()
    if use_release:
        assets = read(MODEL_RECEIPT)
        directory, label, revision = RELEASE, "zy12123/Food-R1", assets["revision"]
        files = {row["file"]: row["sha256"] for row in assets["files"]}
    else:
        directory, label, revision, files = BASE, MODEL_ID, REVISION, ASSETS
    for name, check in files.items():
        if digest(directory / name) != check:
            raise ValueError(f"Changed checkpoint file: {name}")
    frozen = {"source_sha256": digest(SOURCE / "protocol.json"), "script_sha256": digest(Path(__file__)),
              "model": label, "revision": revision, "files": files, "max_tokens": 180, "temperature": 0., "seed": 20261125,
              "image_processor_size": IMAGE_SIZE,
              "image_policy": "Nutrition5k original RGB; DFood previously frozen plate crop and ellipse. "
                              "Each request contains only RGB and one supplied name. No other labels or prior."}
    path = output / "protocol.json"
    if not path.exists():
        output.mkdir(parents=True, exist_ok=True)
        write_new(path, frozen)
    elif read(path) != frozen:
        raise ValueError("The individual ingredient prompt or model changed")
    jobs = [(role, job) for role, group in groups.items() for job in group]
    journal = output / "predictions.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [(r["role"], r["query_id"]) for r in previous] != [(role, r["query_id"]) for role, r in jobs[:len(previous)]]:
        raise ValueError("Changed output journal order")
    if len(previous) == len(jobs):
        return
    model, processor = load(str(directory), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = IMAGE_SIZE.copy()
    with journal.open("a") as stream:
        for index, (role, job) in enumerate(jobs[len(previous):], len(previous) + 1):
            image_path = ROOT / job["path"]
            if digest(image_path) != job["image_sha256"]:
                raise ValueError(f"Changed source image: {job['query_id']}")
            with Image.open(image_path) as file:
                photo = ImageOps.exif_transpose(file).convert("RGB")
            messages = [
                {"role": "system", "content": [{"type": "text", "text": job["system"]}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": job["prompt"]}]},
            ]
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            mx.random.seed(frozen["seed"])
            raw = mlx_generate(model, processor, prompt, image=[photo], verbose=False,
                               temperature=frozen["temperature"], max_tokens=frozen["max_tokens"]).text
            observation = {"role": role, "query_id": job["query_id"], "raw": raw, "grams": parse(raw)}
            stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if index == 1 or index % 20 == 0 or index == len(jobs):
                print(f"Known-name portions {index}/{len(jobs)}", flush=True)


def score(output):
    source, groups = frozen_inputs()
    predictions = output / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    lookup = {row["query_id"]: row for row in rows}
    if len(lookup) != len(rows) or set(lookup) != {r["query_id"] for group in groups.values() for r in group}:
        raise ValueError("Score only the complete frozen prediction list")
    foods = {f["id"]: f["name"] for f in read(ROOT / "data/chinese_portion_menu.json")["foods"]}
    weights = defaultdict(list)
    for row in load_cohorts()["train"]:
        weights[foods[row["food_id"]]].append(row["grams"])
    report = {"predictions_sha256": digest(predictions), "model": read(output / "protocol.json")["model"], "results": {}}
    for kind, jobs in groups.items():
        name = f"{kind}_answers.json"
        if digest(SOURCE / name) != source["outputs_sha256"][name]:
            raise ValueError("The independent answers changed")
        answers = read(SOURCE / name)
        tiers = (1, 2, 3) if kind == "nutrition5k" else ("all",)
        for tier in tiers:
            targets = [job for job in jobs if tier == "all" or answers[job["query_id"]]["truth_mass_rank"] == tier]
            covered = [(job, lookup[job["query_id"]]["grams"], answers[job["query_id"]]["grams"]) for job in targets
                       if lookup[job["query_id"]]["grams"] is not None]
            observed = [abs(value - exact) for _, value, exact in covered]
            row = {"coverage": len(covered), "targets": len(targets), "mae_g": mean(observed) if observed else None}
            if kind == "dfood":
                paired = [(abs(value - exact), abs(median(weights[job["target_name"]]) - exact))
                          for job, value, exact in covered if len(weights[job["target_name"]]) >= 8]
                row["same_dish_comparison"] = {"portions": len(paired), "model_mae_g": mean(e[0] for e in paired),
                                               "train_median_mae_g": mean(e[1] for e in paired)} if paired else None
            report["results"][f"{kind}/{tier}"] = row
    write_new(output / "result.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--official", action="store_true")
    args = parser.parse_args()
    if args.phase == "generate":
        generate(args.output, args.official)
    else:
        score(args.output)


if __name__ == "__main__":
    main()
