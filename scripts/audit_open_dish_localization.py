"""Blind geometry comparison for the existing web recognizer and grounded suggestions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

from compare_dish_localizers import GATE, compare, geometry
from evaluate_dishseg_pilot import match_boxes
from foodcal.detection import intersection_over_union
from foodcal.open_food import OpenFoodRecognizer
from foodcal.regions import MAX_REGIONS
from prepare_dish_localizer_expansion import OUTPUT
from prepare_dishseg_pilot import ROOT, digest_file, stable_key, write_json
from run_dish_localizer_expansion import AUDIT_NAMES, load_frozen


REPLACE_IOU = .50
NEW_IOU = .30
NEW_SCORE = .45


def reconcile(named, proposals, add_suggestions):
    edges = sorted(((intersection_over_union(food["bbox"], location["bbox"]), named_id, proposal_id)
                    for named_id, food in enumerate(named) for proposal_id, location in enumerate(proposals)),
                   key=lambda item: (-item[0], item[1], item[2]))
    bindings, used = {}, set()
    for iou, named_id, proposal_id in edges:
        if iou < REPLACE_IOU:
            break
        if named_id not in bindings and proposal_id not in used:
            bindings[named_id] = proposal_id
            used.add(proposal_id)
    refined = [dict(food, bbox=proposals[bindings[index]]["bbox"]) if index in bindings else food.copy()
               for index, food in enumerate(named)]
    if not add_suggestions:
        return refined
    for index, region in sorted(enumerate(proposals), key=lambda item: -item[1]["score"]):
        if len(refined) >= MAX_REGIONS:
            break
        if (index in used or region["score"] < NEW_SCORE
                or any(intersection_over_union(region["bbox"], food["bbox"]) >= NEW_IOU for food in [*named, *refined])):
            continue
        refined.append(dict(region, name=None, score=min(region["score"], .999)))
    return refined


def name_bindings(rows, original, changed):
    matching_before = matching_after = added = lost = changed_target = 0
    for row, old, new in zip(rows, original, changed, strict=True):
        if any(before["name"] != after["name"] for before, after in zip(old, new[:len(old)], strict=True)):
            raise ValueError("Existing food names must not be altered")
        added += len(new) - len(old)
        before = {index: target for target, index in match_boxes(old, row["objects"]).items()}
        after = {index: target for target, index in match_boxes(new[:len(old)], row["objects"]).items()}
        matching_before += len(before)
        matching_after += len(after)
        lost += len(before.keys() - after.keys())
        changed_target += sum(before[index] != after[index] for index in before.keys() & after.keys())
    return {"original_named_boxes_matched": matching_before, "refined_named_boxes_matched": matching_after,
            "lost_named_binding": lost, "changed_named_target": changed_target, "added_unnamed_boxes": added}


def read_cached_open(cache, protocol):
    previous = json.loads((cache / "protocol.json").read_text())
    if any(previous[key] != protocol[key] for key in ("dataset_sha256", "recognizer_sha256", "metadata", "ids")):
        raise ValueError("Cached open-model predictions do not match the frozen sample")
    predictions = cache / "open_predictions.jsonl"
    records = [json.loads(line) for line in predictions.read_text().splitlines()]
    expected = [(name, photo_id) for name, ids in protocol["ids"].items() for photo_id in ids]
    if [(row["stratum"], row["id"]) for row in records] != expected:
        raise ValueError("Cached open-model predictions are incomplete or out of order")
    return predictions, records


def generate_open(output, dataset, subsets, recognizer):
    records = []
    with (output / "open_predictions.jsonl").open("x") as stream:
        for name, rows in subsets.items():
            for index, row in enumerate(rows, 1):
                start = perf_counter()
                error = None
                try:
                    with Image.open(dataset / row["path"]) as photo:
                        answer = recognizer.predict(photo)
                    proposals = [{"bbox": item["bbox"], "name": item["name_zh"], "score": 1.} for item in answer["foods"]]
                except RuntimeError:
                    if recognizer.model is None:
                        raise
                    error, proposals = "invalid_or_failed_generation", []
                seconds = perf_counter() - start
                record = {"id": row["id"], "stratum": name, "predictions": proposals, "seconds": seconds, "error": error}
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                if index % 8 == 0:
                    print(f"Open model {name} {index}/{len(rows)}, last {seconds:.2f}s", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--grounding-results", type=Path, default=ROOT / "runs/dish_crop_transfer_v1")
    parser.add_argument("--open-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, output = args.data.resolve(), args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new directory under runs")
    parts = load_frozen(dataset)
    subsets = {name: sorted(parts[name], key=lambda row: stable_key(row["source_name"]))[:48] for name in AUDIT_NAMES}
    ground_index = json.loads((args.grounding_results / "protocol.json").read_text())
    if ground_index["dataset_sha256"] != digest_file(dataset / "protocol.json") or ground_index["prompt"] != "food":
        raise ValueError("Grounding cache does not match this experiment")
    recognizer = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    protocol = {"dataset_sha256": digest_file(dataset / "protocol.json"), "script_sha256": digest_file(Path(__file__)),
                "recognizer_sha256": digest_file(ROOT / "foodcal/open_food.py"), "metadata": recognizer.metadata,
                "ids": {name: [row["id"] for row in rows] for name, rows in subsets.items()},
                "selection": "48 per stratum by seeded filename hash; names not scored as correct",
                "replace_iou": REPLACE_IOU, "new_iou_limit": NEW_IOU, "added_score_floor": NEW_SCORE, "gate": GATE}
    output.mkdir()
    if args.open_cache is not None:
        predictions, records = read_cached_open(args.open_cache, protocol)
        (output / "open_predictions.jsonl").hardlink_to(predictions.resolve())
        protocol["cached_open_predictions_sha256"] = digest_file(predictions)
    write_json(output / "protocol.json", protocol)
    if args.open_cache is None:
        records = generate_open(output, dataset, subsets, recognizer)
    results = {}
    for name, rows in subsets.items():
        grounding_path = args.grounding_results / f"{name}_boxes.json"
        cache = json.loads(grounding_path.read_text())
        grounding = dict(zip(cache["ids"], cache["grounding"], strict=True))
        if cache["ids"] != [row["id"] for row in parts[name]]:
            raise ValueError("Grounding prediction order changed")
        ground = [grounding[row["id"]] for row in rows]
        source_rows = [row for row in records if row["stratum"] == name]
        original = [row["predictions"] for row in source_rows]
        methods = {"open": original, "grounding": ground}
        methods["refine"] = [reconcile(food, proposal, False) for food, proposal in zip(original, ground, strict=True)]
        methods["refine_and_suggest"] = [reconcile(food, proposal, True) for food, proposal in zip(original, ground, strict=True)]
        reports = {method: geometry(rows, proposals) for method, proposals in methods.items()}
        results[name] = {"geometry": reports, "bindings": name_bindings(rows, original, methods["refine_and_suggest"]),
                         "errors": [row["id"] for row in source_rows if row["error"]],
                         "open_seconds": sum(row["seconds"] for row in source_rows), "grounding_file_sha256": digest_file(grounding_path)}
        write_json(output / f"{name}_predictions.json", {"ids": [row["id"] for row in rows], "predictions": methods})
    baseline = {name: item["geometry"]["open"] for name, item in results.items()}
    changes = {method: compare(baseline, {name: item["geometry"][method] for name, item in results.items()})
               for method in ("grounding", "refine", "refine_and_suggest")}
    write_json(output / "metrics.json", {"strata": results, "comparisons": changes})
    print(json.dumps(changes), flush=True)


if __name__ == "__main__":
    main()
