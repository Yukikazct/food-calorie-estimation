"""Replay the held-out DFood students against the actual web recognizer on the same photos."""
import argparse
import json
from pathlib import Path

from audit_open_dish_localization import generate_open
from compare_dish_localizers import geometry
from foodcal.open_food import OpenFoodRecognizer
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from run_dfood_box_distillation import paired_f1_delta, per_photo
from run_dfood_review_distillation import read, verify


def compare(run, dataset, output, cache):
    manifest = dataset / "held_out.json"
    verify(manifest, read(dataset / "audit_source.json")["manifest_sha256"])
    rows = read(manifest)
    for row in rows:
        verify(dataset / row["path"], row["sha256"])
    model = OpenFoodRecognizer(ROOT / "models/chinese-vlm-qwen3-2b")
    identity = {"held_out": digest_file(manifest), "model": model.metadata,
                "prompt_implementation": digest_file(ROOT / "foodcal/open_food.py")}
    students = read(run / "predictions.json")
    ids = [row["id"] for row in rows]
    if students["ids"] != ids:
        raise ValueError("Student result is not aligned to the image manifest")
    output.mkdir()
    write_json(output / "protocol.json", {**identity, "student_predictions": digest_file(run / "predictions.json"),
               "script_sha256": digest_file(Path(__file__)), "cache": str(cache) if cache else None})
    if cache:
        source = read(cache / "protocol.json")
        if any(source[key] != value for key, value in identity.items()):
            raise ValueError("Web predictions were generated with different data or model settings")
        raw = cache / "open_predictions.jsonl"
        records = [json.loads(line) for line in raw.read_text().splitlines()]
    else:
        records = generate_open(output, dataset, {"held_out": rows}, model)
        raw = output / "open_predictions.jsonl"
    if [(r["stratum"], r["id"]) for r in records] != [("held_out", photo_id) for photo_id in ids]:
        raise ValueError("Web result is not aligned to the image manifest")
    threshold = read(run / "protocol.json")["threshold"]
    report = {}
    for group in ("all", "single", "multiple"):
        indices = [i for i,row in enumerate(rows) if group == "all" or (len(row["objects"]) == 1) == (group == "single")]
        if not indices:
            continue
        subset = [rows[i] for i in indices]
        web = [records[i]["predictions"] for i in indices]
        baseline = per_photo(subset, web, 0.)
        report[group] = {"web": geometry(subset, web), "students": {}}
        for name, predictions in students["methods"].items():
            proposals = [predictions[i] for i in indices]
            report[group]["students"][name] = {"geometry": geometry(subset, proposals, threshold),
                    "paired_f1_delta_vs_web": paired_f1_delta(baseline, per_photo(subset, proposals, threshold))}
    write_json(output / "metrics.json", {"reports": report, "web_predictions_sha256": digest_file(raw),
               "web_errors": [r["id"] for r in records if r["error"]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/dfood_box_review_v1")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed/dfood_box_review_v1")
    parser.add_argument("--web-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Choose a new directory under runs")
    compare(args.run.resolve(), args.dataset.resolve(), output, args.web_cache)
