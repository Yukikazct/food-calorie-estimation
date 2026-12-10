"""Join frozen per-image forecasts to the ten-photo answers by file hash."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def locked(directory, filename):
    path = directory / filename
    if sha(path) != read(path.with_suffix(".lock.json"))["predictions_sha256"]:
        raise ValueError(f"Prediction file differs from its lock: {filename}")
    rows = read(path)["rows"]
    keyed = {row["image_sha256"]: row for row in rows}
    if len(keyed) != 5 or len(rows) != 5:
        raise ValueError("Expected five distinct images per mode")
    return keyed


def summarize(rows):
    usable = [r for r in rows if r["estimated_kcal"] is not None]
    paired = [r for r in usable if r["incumbent_kcal"] is not None]
    return {
        "photos": len(rows), "coverage": len(usable),
        "mae_kcal": mean(r["abs_error_kcal"] for r in usable) if usable else None,
        "paired_outputs": len(paired),
        "paired_mae_kcal": mean(r["abs_error_kcal"] for r in paired) if paired else None,
        "incumbent_paired_mae_kcal": mean(abs(r["reference_kcal"] - r["incumbent_kcal"]) for r in paired) if paired else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Where to write the CSV and JSON (default: the input directory)")
    args = parser.parse_args()
    root = args.directory
    chinese = locked(root, "中餐盲测预测.json")
    western = locked(root, "西餐盲测预测.json")
    old_western = locked(root, "西餐对照预测.json")
    inputs = read(root / "inference_inputs.json")
    answers = read(root / "references.json")
    if isinstance(inputs, dict):
        inputs = inputs["rows"]
    if isinstance(answers, dict):
        answers = answers["rows"]
    by_id = {a["id"]: a for a in answers}
    if len(by_id) != len(answers) or len(inputs) != 10 or len({r["id"] for r in inputs}) != 10:
        raise ValueError("Expected ten unique photo IDs")
    seen, rows = set(), []
    for image in inputs:
        answer = by_id[image["id"]]
        digest = sha(root / image["path"])
        if digest in seen or digest != answer["image_sha256"] or image["cuisine"] != answer["cuisine"]:
            raise ValueError(f"Duplicated or mismatched photo: {image['id']}")
        seen.add(digest)
        row = {"id": image["id"], "cuisine": image["cuisine"], "path": image["path"],
               "name_zh": answer["name_zh"], "image_sha256": digest, "source_url": answer["source_url"],
               "reference_kcal": answer["reference_kcal"], "reference_scope": answer["reference_kcal_scope"]}
        if image["cuisine"] == "中餐":
            preds = chinese[digest]["predictions"]
            items = preds["selected"]["candidates"]
            actual = {p["source_food_id"]: p["grams"] for p in answer["portions"]}
            guess = {p["food_id"]: p["estimated_g"] for p in items}
            row.update(
                estimated_kcal=preds["selected"]["candidate_sum_kcal"],
                incumbent_kcal=preds["incumbent_small"]["candidate_sum_kcal"],
                previous_base_kcal=preds["base_single"]["candidate_sum_kcal"],
                menu="、".join(p["name"] for p in items), mass_basis="按预测菜名在实称图库估重",
                grams=sum(guess.values()) if guess else None, true_portions=len(actual),
                missed=len(actual.keys() - guess.keys()), extra=len(guess.keys() - actual.keys()),
                inclusive_abs_g=sum(abs(actual.get(k, 0) - guess.get(k, 0)) for k in actual.keys() | guess.keys()),
            )
        elif image["cuisine"] == "西餐":
            pred = western[digest]
            candidates = pred["top3"]
            row.update(estimated_kcal=pred["estimated_kcal"], incumbent_kcal=old_western[digest]["estimated_kcal"],
                       menu=candidates[0]["name_zh"], top3=[c["name_zh"] for c in candidates],
                       grams=pred["reference_serving_g"], mass_basis=pred["reference_serving_label"],
                       recipe_range=pred["recipe_interval_kcal"], course_class=answer["course_class"],
                       top1_correct=candidates[0]["class_name"] == answer["course_class"],
                       top3_correct=any(c["class_name"] == answer["course_class"] for c in candidates))
        else:
            raise ValueError(f"Unknown mode: {image['cuisine']}")
        row["abs_error_kcal"] = None if row["estimated_kcal"] is None else abs(row["estimated_kcal"] - row["reference_kcal"])
        rows.append(row)
    if seen != chinese.keys() | western.keys() or western.keys() != old_western.keys():
        raise ValueError("Reference and blind forecast sets differ")
    groups = {k: summarize([r for r in rows if r["cuisine"] == k]) for k in ("中餐", "西餐")}
    cn = [r for r in rows if r["cuisine"] == "中餐"]
    groups["中餐"]["inclusive_g_per_true_portion"] = sum(r["inclusive_abs_g"] for r in cn) / sum(r["true_portions"] for r in cn)
    base_pairs = [r for r in cn if r["estimated_kcal"] is not None and r["previous_base_kcal"] is not None]
    groups["中餐"]["paired_previous_base_count"] = len(base_pairs)
    groups["中餐"]["previous_base_mae_kcal"] = mean(abs(r["reference_kcal"] - r["previous_base_kcal"]) for r in base_pairs) if base_pairs else None
    groups["西餐"]["correct_top1"] = sum(r.get("top1_correct", False) for r in rows)
    groups["西餐"]["correct_top3"] = sum(r.get("top3_correct", False) for r in rows)
    result = {"groups": groups, "all": summarize(rows), "rows": rows}
    output = args.output_dir or root
    output.mkdir(parents=True, exist_ok=True)
    (output / "十图实测结果.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with (output / "十图实测结果.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("编号", "菜系", "图片", "来源菜名", "模型菜名", "份量依据", "采用克数 g", "参考千卡",
                         "预测千卡", "绝对误差 kcal", "旧模型千卡", "参考值口径", "资料来源"))
        for r in rows:
            values = [r[k] for k in ("id", "cuisine", "path", "name_zh", "menu", "mass_basis", "grams", "reference_kcal",
                                      "estimated_kcal", "abs_error_kcal", "incumbent_kcal", "reference_scope", "source_url")]
            writer.writerow([round(v, 3) if isinstance(v, float) else v for v in values])
    print(json.dumps({"groups": groups, "all": result["all"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
