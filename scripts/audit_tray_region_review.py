"""Test whether a second region proposer improves a fixed, region-wise dish review on new trays."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_external_dfood_localization import dishseg_history
from audit_final_dish_localization import BLIND_BYTES, OFFSETS
from audit_open_dish_localization import generate_open
from compare_dish_localizers import geometry
from evaluate_dishseg_pilot import counts, match_boxes
from foodcal.detection import intersection_over_union
from foodcal.regions import MAX_REGIONS
from prepare_dfood_box_distillation import DATASET
from prepare_dish_localizer_expansion import UniquePhotos, select, verified_ranges
from prepare_dishseg_pilot import ANNOTATIONS_SHA, ROOT, SOURCE, digest_file, stable_key, write_json
from probe_dish_teacher import TeacherRanker, accepted, dish_crop
from run_dfood_box_distillation import paired_f1_delta, per_photo
from run_dfood_review_distillation import PARENT, read, verify
from run_dish_localizer_expansion import predict
from train_dish_localizers import validate_data


SAMPLE = 72
STRATA = ("prefixed", "numeric")
WEIGHT = PARENT / "real_boxes/weights/last.pt"


def freeze(dataset, *, previous_manifests=()):
    pilot, _ = validate_data()
    history = dishseg_history()
    index = read(DATASET / "protocol.json")
    for role, expected in index["manifests"].items():
        path = DATASET / f"{role}.json"
        verify(path, expected)
        history.extend(read(path))
    for path, expected in previous_manifests:
        verify(path, expected)
        history.extend(read(path))
    annotations = SOURCE / "instances_train.json"
    verify(annotations, ANNOTATIONS_SHA)
    data = read(annotations)
    train = set((SOURCE / "split_train.txt").read_text().splitlines())
    test = set((SOURCE / "split_test.txt").read_text().splitlines())
    if train & test or {r["file_name"] for r in data["images"]} != train:
        raise ValueError("Official partitions changed")
    grouped = defaultdict(list)
    for item in data["annotations"]:
        grouped[item["image_id"]].append(item)
    names = {row["id"]: row["name"] for row in data["categories"]}
    for name in STRATA:
        (dataset / name).mkdir(parents=True)
    archives = list(verified_ranges(OFFSETS, BLIND_BYTES))
    pool = select(dataset, pilot, data["images"], grouped, names, UniquePhotos(history), archives, STRATA)
    hashes = {}
    for name in STRATA:
        rows = sorted(pool[name], key=lambda row: stable_key("region-review/" + row["source_name"]))[:SAMPLE]
        if len(rows) != SAMPLE:
            raise ValueError(f"Only {len(rows)} new photos for {name}")
        path = dataset / f"{name}.json"
        write_json(path, rows)
        hashes[name] = digest_file(path)
    write_json(dataset / "protocol.json", {"manifests": hashes,
               "additional_exclusions": {str(p.relative_to(ROOT)): h for p, h in previous_manifests}, "labels": pilot["labels"], "annotations_sha256": ANNOTATIONS_SHA,
               "source_ranges": [record for _, record in archives], "selection": "Previously unused photos within cached official train ranges, excluding historical source name, hash and dHash distance <=5. Hash order independent of predictions."})


def append_novel(original, detector):
    boxes = [dict(box, origin="open") for box in original]
    for box in sorted(detector, key=lambda b: -b["score"]):
        if len(boxes) >= MAX_REGIONS:
            break
        if box["score"] >= .4 and all(intersection_over_union(box["bbox"], known["bbox"]) < .30 for known in boxes):
            boxes.append(dict(box, origin="detector"))
    return boxes


def named_report(rows, outputs, labels):
    other = len(labels) - 1
    totals = Counter()
    by_class = {name: Counter() for name in labels[:-1]}
    for row, proposals in zip(rows, outputs, strict=True):
        matches = match_boxes(proposals, row["objects"])
        truth = {target: labels.index(item["source_label"]) for target, item in enumerate(row["objects"]) if item["source_label"] in by_class}
        for label in truth.values():
            by_class[labels[label]]["truth"] += 1
        for p in proposals:
            if p["label"] != other:
                by_class[labels[p["label"]]]["predicted"] += 1
        for target, index in matches.items():
            if target in truth and proposals[index]["label"] == truth[target]:
                by_class[labels[truth[target]]]["correct"] += 1
            if target in truth and truth[target] in proposals[index]["shortlist"]:
                totals["top2"] += 1
            if target not in truth and proposals[index]["shortlist"]:
                totals["other_with_suggestion"] += 1
        totals["other"] += len(row["objects"]) - len(truth)
        totals["suggestions"] += sum(len(p["shortlist"]) for p in proposals)
        totals["unmatched_with_suggestion"] += sum(i not in matches.values() and bool(p["shortlist"]) for i,p in enumerate(proposals))
    total = sum(by_class.values(), Counter())
    return {"micro": counts(total["correct"], total["predicted"], total["truth"]),
            "per_class": {name: counts(c["correct"], c["predicted"], c["truth"]) for name, c in by_class.items()},
            "top2_hits": totals["top2"], "other_targets": totals["other"], "other_targets_with_suggestion": totals["other_with_suggestion"],
            "unmatched_with_suggestion": totals["unmatched_with_suggestion"], "total_suggestions": totals["suggestions"]}


def run(dataset, output):
    protocol = read(dataset / "protocol.json")
    labels = protocol["labels"]
    verify(WEIGHT, read(PARENT / "checkpoints.json")["real_boxes"])
    output.mkdir()
    write_json(output / "protocol.json", {"dataset_sha256": digest_file(dataset / "protocol.json"), "detector_sha256": digest_file(WEIGHT),
               "script_sha256": digest_file(Path(__file__)), "ranker_sha256": digest_file(ROOT / "scripts/probe_dish_teacher.py"),
               "profile_sha256": digest_file(ROOT / "foodcal/open_food.py"), "append_score": .4, "exclude_iou": .3,
               "primary": "Paired end-to-end named micro-F1 on eight DishSeg classes. Both arms use the same fixed crop ranker and original boxes are unchanged. Top-2 is candidate coverage only.",
               "gate": "At least +5pp named F1 on numeric, no more than 3pp named precision loss on either source, at most 2pp F1 loss on prefixed. Geometry and strong overlap separately."})
    ranker = TeacherRanker(labels)
    results = {}
    for name, expected in protocol["manifests"].items():
        manifest = dataset / f"{name}.json"
        verify(manifest, expected)
        rows = read(manifest)
        for row in rows:
            verify(dataset / row["path"], row["sha256"])
        stage = output / name
        stage.mkdir()
        exports = generate_open(stage, dataset, {name: rows}, ranker.runtime)
        detector = predict(rows, dataset, "mps", WEIGHT, 384)
        original, joined = [], []
        with (stage / "regions.jsonl").open("x") as stream:
            for row, item, proposals in zip(rows, exports, detector, strict=True):
                boxes = append_novel(item["predictions"], proposals)
                for i, box in enumerate(boxes):
                    rank = ranker.rank(dish_crop(dataset / row["path"], box["bbox"]), f"{row['id']}/{i}")
                    box["rank"] = rank
                    box["label"] = rank["label"] if accepted(rank) else len(labels) - 1
                    best = sorted(range(len(labels)), key=lambda j: -rank["scores"][j])[:2]
                    box["shortlist"] = [j for j in best if j < len(labels)-1 and rank["option_mass"] >= .5 and rank["scores"][j] >= .10]
                joined.append(boxes)
                original.append(boxes[:len(item["predictions"])])
                stream.write(json.dumps({"id": row["id"], "boxes": boxes}, ensure_ascii=False) + "\n")
                stream.flush()
        results[name] = {method: {"geometry": geometry(rows, boxes), "names": named_report(rows, boxes, labels)}
                         for method, boxes in (("original_regions", original), ("extra_regions", joined))}
        results[name]["paired_geometry_f1"] = paired_f1_delta(per_photo(rows, original, 0.), per_photo(rows, joined, 0.))
        results[name]["generation_errors"] = [r["id"] for r in exports if r["error"]]
        write_json(stage / "metrics.json", results[name])
    write_json(output / "metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tray_region_review_v1")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("Supply a new experiment directory name")
    dataset, output = ROOT / "data/processed" / args.name, ROOT / "runs" / args.name
    if dataset.exists() or output.exists():
        parser.error("Experiment directory already exists")
    freeze(dataset)
    run(dataset, output)
