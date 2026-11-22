"""Replay detector-first candidate suggestions without changing a dish or entering grams."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_dishseg_pilot import write_json
from scripts.probe_dish_teacher import NAMES, accepted


def make_shortlist(row, other):
    base = row["detector_label"]
    options = [base]
    teacher = row["teacher"]
    if teacher["label"] not in (base, other) and accepted(teacher):
        options.append(teacher["label"])
    return options


def summarize(rows, other):
    named, candidates = [], []
    for row in rows:
        (candidates if row["target_label"] == other else named).append(row)
    return {"named_targets": len(named), "detector_named_hits": sum(row["detector_label"] == row["target_label"] for row in named),
            "shortlist_named_hits": sum(row["target_label"] in make_shortlist(row, other) for row in named),
            "other_targets": len(candidates), "detector_spurious_name_on_other": sum(row["detector_label"] != other for row in candidates),
            "shortlist_spurious_name_on_other": sum(any(index != other for index in make_shortlist(row, other)) for row in candidates),
            "teacher_alternatives": sum(len(make_shortlist(row, other)) > 1 for row in rows),
            "alternative_is_correct": sum(row["target_label"] in make_shortlist(row, other)[1:] for row in named),
            "semantics": "Retrospective candidate coverage, not confirmed labels or a usability test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", default="runs/dish_teacher_probe_v2")
    parser.add_argument("--output", default="runs/dish_review_shortlist_v1")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    source = (ROOT / args.probe).resolve()
    if output.exists() or not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new output directory under runs")
    protocol = json.loads((source / "protocol.json").read_text())
    frozen = protocol["cases"]
    labels = protocol["labels"]
    rows = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
    if (set(labels) != set(NAMES) or labels[-1] != "other_dish" or not rows or any(
            case != {key: row[key] for key in case} for case, row in zip(frozen, rows, strict=True))):
        raise ValueError("Teacher predictions do not agree with frozen development cases")
    other = len(labels) - 1
    output.mkdir()
    with (output / "review_queue.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            options = make_shortlist(row, other)
            record = {"region_id": row["id"], "image": row["path"], "bbox": row["box"],
                      "options": [{"id": labels[index], "label": NAMES[labels[index]], "source": "detector" if rank == 0 else "local_teacher"}
                                  for rank, index in enumerate(options)],
                      "requires_confirmation": True, "confirmed_label": None}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "metrics.json", summarize(rows, other))


if __name__ == "__main__":
    main()
