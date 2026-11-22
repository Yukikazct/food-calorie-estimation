"""Probe a local crop teacher on real matched detections before training a student."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.open_food import OpenFoodRecognizer
from scripts.evaluate_dishseg_pilot import counts, match_boxes
from scripts.prepare_dishseg_pilot import digest_file, stable_key, write_json


DATA = ROOT / "data/processed/dishseg_overlap_v1"
PREDICTIONS = ROOT / "runs/dishseg_overlap_v1/predictions_prior.jsonl"
NAMES = {
    "Staple-Rice": "熟米饭（可见饭粒）",
    "Vegetarian-Tofu": "豆腐菜（普通豆腐块或豆腐片，不含豆芽）",
    "Vegetarian-BeanSprouts": "炒豆芽",
    "Vegetarian-YardlongBean": "豇豆/长豆角菜",
    "MeatOnly-DuckLeg": "鸭腿",
    "Staple-SteamedBun": "中式蒸面点（馒头或包子）",
    "Vegetarian-Eggplant": "茄子菜",
    "Vegetarian-Corn": "玉米（玉米粒或玉米段）",
    "other_dish": "其他菜品、不属于以上分类或看不清",
}
MIN_MASS = .50
MIN_SCORE = .65


def select_cases(rows, labels):
    alternatives = []
    for row in rows:
        matches = match_boxes(row["predictions"], row["objects"])
        for target_id, prediction_id in matches.items():
            target = row["objects"][target_id]
            prediction = row["predictions"][prediction_id]
            alternatives.append({"id": f"{row['id']}/{target_id}", "photo_id": row["id"], "group": row["group"],
                                 "path": row["path"], "sha256": row["sha256"], "target_box": target["bbox"],
                                 "box": prediction["bbox"], "target_label": target["class_id"],
                                 "source_label": target["source_label"], "detector_label": prediction["class_id"]})
    used, per_label = Counter(), Counter()
    selected = []
    order = lambda row: (row["target_label"] == len(labels) - 1, stable_key("crop-review/" + row["id"]))
    for case in sorted(alternatives, key=order):
        label = case["target_label"]
        limit = 60 if label == len(labels) - 1 else 24
        if used[case["photo_id"]] >= 2 or per_label[label] >= limit:
            continue
        used[case["photo_id"]] += 1
        per_label[label] += 1
        selected.append(case)
    return selected


def dish_crop(path, box):
    with Image.open(path) as image:
        width, height = image.size
        left, top, right, bottom = box
        pad_x, pad_y = .04 * (right - left), .04 * (bottom - top)
        crop = image.crop((max(0, math.floor((left - pad_x) * width)), max(0, math.floor((top - pad_y) * height)),
                           min(width, math.ceil((right + pad_x) * width)), min(height, math.ceil((bottom + pad_y) * height))))
        return crop.convert("RGB")


class TeacherRanker:
    def __init__(self, labels):
        if set(labels) != set(NAMES) or labels[-1] != "other_dish":
            raise ValueError("Teacher taxonomy differs from the frozen student classes")
        runtime = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
        runtime._load()
        self.runtime = runtime
        self.labels = labels
        tokenizer = runtime.processor.tokenizer
        self.letters = "ABCDEFGHI"
        self.token_ids = []
        for letter in self.letters:
            tokens = [tokenizer.encode(form, add_special_tokens=False) for form in (letter, " " + letter)]
            self.token_ids.append(sorted({ids[0] for ids in tokens if len(ids) == 1}))
        if not all(self.token_ids) or sum(map(len, self.token_ids)) != len({token for ids in self.token_ids for token in ids}):
            raise ValueError("Invalid answer-token mapping")

    def rank(self, image, key):
        import mlx.core as mx
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        order = sorted(range(len(self.labels)), key=lambda index: stable_key(f"options/{key}/{index}"))
        text = ("这是一张中式食堂餐盘照片的局部。只辨认局部中主要的那一道可见菜。"
                "不能确认落在具体选项时选其他。不推测重量或配方。只回答选项的一个英文字母。\n" +
                "\n".join(f"{letter} {NAMES[self.labels[index]]}" for letter, index in zip(self.letters, order, strict=True)))
        runtime = self.runtime
        prompt = apply_chat_template(runtime.processor, runtime.model.config, text, num_images=1)
        result = generate(runtime.model, runtime.processor, prompt, image=[image], max_tokens=1, temperature=0., verbose=False)
        probabilities = mx.softmax(result.logprobs.reshape(-1).astype(mx.float32))
        options = [mx.sum(probabilities[mx.array(ids)]).item() for ids in self.token_ids]
        mass = sum(options)
        if not math.isfinite(mass) or mass <= 0 or mass > 1.001:
            raise ValueError("Invalid teacher option mass")
        scores = [0.] * len(self.labels)
        for index, value in zip(order, options, strict=True):
            scores[index] = value / mass
        return {"scores": scores, "option_mass": mass, "label": max(range(len(scores)), key=scores.__getitem__)}


def accepted(output):
    return output["option_mass"] >= MIN_MASS and output["scores"][output["label"]] >= MIN_SCORE


def report(rows, field, labels):
    other = len(labels) - 1
    targets = [row["target_label"] for row in rows]
    predictions = [row[field] for row in rows]
    named = counts(sum(target == candidate != other for target, candidate in zip(targets, predictions, strict=True)),
                   sum(label != other for label in predictions), sum(label != other for label in targets))
    return {"named": named, "top1": sum(left == right for left, right in zip(targets, predictions, strict=True)) / len(rows),
            "per_label": {label: counts(sum(target == predicted == index for target, predicted in zip(targets, predictions, strict=True)),
                                       predictions.count(index), targets.count(index)) for index, label in enumerate(labels)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/dish_teacher_probe_v2")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    data = json.loads((DATA / "protocol.json").read_text())
    if digest_file(DATA / "validation.json") != data["validation_sha256"]:
        raise ValueError("Real validation manifest changed")
    originals = json.loads((DATA / "validation.json").read_text())
    predictions = [json.loads(line) for line in PREDICTIONS.read_text().splitlines()]
    if any(reference != {key: value for key, value in row.items() if key != "predictions"}
           for reference, row in zip(originals, predictions, strict=True)):
        raise ValueError("Detector boxes do not match the frozen real validation data")
    labels = data["labels"]
    cases = select_cases(predictions, labels)
    if len(cases) < 120:
        raise ValueError("Insufficient real matched crops")
    for case in cases:
        if digest_file(DATA / case["path"]) != case["sha256"]:
            raise ValueError("Crop image changed")
    output.mkdir()
    teacher = TeacherRanker(labels)
    write_json(output / "protocol.json", {"cases": cases, "labels": labels, "model": teacher.runtime.metadata,
               "predictions_sha256": digest_file(PREDICTIONS), "script_sha256": digest_file(Path(__file__)),
               "min_option_mass": MIN_MASS, "min_conditional_score": MIN_SCORE,
               "scope": "balanced error analysis on already-localized, real dev boxes; not whole-image accuracy",
               "gate": "hybrid named micro-F1 gain >= .05 and named precision decline <= .03 vs detector; no official test"})
    results = []
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, case in enumerate(cases, 1):
            detected = teacher.rank(dish_crop(DATA / case["path"], case["box"]), case["id"])
            oracle = teacher.rank(dish_crop(DATA / case["path"], case["target_box"]), case["id"])
            result = {**case, "teacher": detected, "oracle": oracle, "teacher_label": detected["label"],
                      "oracle_label": oracle["label"],
                      "hybrid_label": detected["label"] if accepted(detected) else case["detector_label"]}
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            if index % 20 == 0 or index == len(cases):
                print(f"{index}/{len(cases)} real paired crops", flush=True)
    scores = {field: report(results, field, labels) for field in ("detector_label", "teacher_label", "hybrid_label", "oracle_label")}
    baseline, hybrid = scores["detector_label"]["named"], scores["hybrid_label"]["named"]
    passed = hybrid["f1"] - baseline["f1"] >= .05 and hybrid["precision"] >= baseline["precision"] - .03
    write_json(output / "metrics.json", {"scores": scores, "rows": len(results), "photos": len({row["photo_id"] for row in results}),
               "accepted": sum(accepted(row["teacher"]) for row in results),
               "changed": sum(row["hybrid_label"] != row["detector_label"] for row in results),
               "teacher_gate_passed": passed, "deployed": False})


if __name__ == "__main__":
    main()
