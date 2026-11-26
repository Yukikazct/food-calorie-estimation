"""Freeze and score the development-selected area-only FLIC leftover calibration."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from study_flic_leftover_depth import (
    ROOT, OUT as PREVIOUS, atomic_json, checked, matched_day_median, metrics, predict, read, read_role, sha256_file,
)

OUT = ROOT / "runs/flic_leftover_area_test_v1"


def setup(output):
    source = checked(PREVIOUS)
    lock = read(PREVIOUS / "selection.json")
    dev = read(PREVIOUS / "development.json")
    protocol_path = PREVIOUS / "protocol.json"
    if (lock["protocol_sha256"] != sha256_file(protocol_path)
            or lock["development_sha256"] != sha256_file(PREVIOUS / "development.json")
            or dev["predictions_sha256"] != sha256_file(PREVIOUS / "development_predictions.json")
            or lock["held_out_used_for_selection"] is not False
            or (PREVIOUS / "final.json").exists()):
        raise ValueError("Development evidence changed or held-out role already scored")
    averages = dev["metrics"]
    for field in ("mae", "date_macro_mae"):
        if averages["own_calibrated_area"][field] > .95 * averages["own_area"][field]:
            raise ValueError("Area-only candidate missed its development gate")
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "protocol.json", {
        "source": str(PREVIOUS.relative_to(ROOT)), "area_power": lock["area"][0],
        "dates": source["roles"]["final"], "development_role": source["roles"]["development"],
        "frozen": {str(path.relative_to(ROOT)): sha256_file(path)
                   for path in (Path(__file__), protocol_path, PREVIOUS / "development.json",
                                PREVIOUS / "selection.json", PREVIOUS / "development_predictions.json")},
        "scope": "Area-only follow-up selected after observing development results and frozen before "
                 "any held-out predictions or outcome scoring. The depth arm remains unopened. "
                 "Uses two source ground-truth course masks from the same meal and the measured "
                 "serving weight before eating. Report comparisons on every valid labeled course.",
        "gate": "Both item MAE and date macro MAE at least 5% lower than the same-meal linear area ratio.",
        "uncertainty": "Fixed seed 20261125, 5000 date-stratified paired bootstrap replicates.",
    })


def check_frame(entry):
    file = ROOT / entry["mask_path"]
    if (sha256_file(file) != entry["mask_sha256"]
            or sha256_file(ROOT / entry["image_path"]) != entry["image_sha256"]):
        raise ValueError("Photo or mask changed")
    with Image.open(file) as im:
        colors = np.asarray(im.convert("RGB"))
    if colors.shape != (entry["height"], entry["width"], 3):
        raise ValueError("Wrong mask geometry")
    return colors


def eligible_rows(plan):
    source = checked(PREVIOUS)
    inputs, weights = (read_role(PREVIOUS, source, "final", key) for key in ("inputs", "weights"))
    excluded = set()
    for value in read_role(PREVIOUS, source, "development", "inputs").values():
        for stage in ("before", "after"):
            excluded.add(value[stage]["image_sha256"])
    seen = set()
    for image, row in sorted(inputs.items()):
        if row["capture_day"] not in plan["dates"]:
            raise ValueError("Tray date belongs to another role")
        identity = {row[stage]["image_sha256"] for stage in ("before", "after")}
        if len(identity) != 2 or identity & seen or identity & excluded:
            raise ValueError("Duplicate photo bytes cross roles or meal pairs")
        seen |= identity
        frames = [check_frame(row[stage]) for stage in ("before", "after")]
        for target in row["items"]:
            full, left = (target[f"{stage}_pixels"] for stage in ("before", "after"))
            if [int(np.all(frame == target["mask_rgb"], axis=2).sum()) for frame in frames] != [full, left]:
                raise ValueError("Expected course areas disagree with the source masks")
            before, after = weights[image][target["course"]]
            if not 0 <= after <= before or before <= 0 or full <= 0:
                raise ValueError("Source measurement or visible region is invalid")
            yield {"photo": image, "date": row["capture_day"], "course": target["course"],
                   "name": target["name"], "full_g": before, "left_g": after,
                   "full_pixels": full, "left_pixels": left, "height_ratio": None}


def paired_interval(rows, base, fitted):
    by_date = defaultdict(list)
    for row, a, b in zip(rows, base, fitted, strict=True):
        by_date[row["date"]].append(abs(b - row["left_g"]) - abs(a - row["left_g"]))
    total = np.array([sum(values) for values in by_date.values()])
    count = np.array([len(values) for values in by_date.values()])
    sample = np.random.default_rng(20261125).integers(0, len(count), size=(5000, len(count)))
    return np.quantile(total[sample].sum(axis=1) / count[sample].sum(axis=1), [.025, .975]).tolist()


def evaluate(output):
    plan = read(output / "protocol.json")
    if ((output / "predictions.json").exists() or (PREVIOUS / "final.json").exists()
            or any(sha256_file(ROOT / path) != value for path, value in plan["frozen"].items())):
        raise ValueError("Study already scored or prerequisites changed")
    rows = list(eligible_rows(plan))
    train = read(PREVIOUS / "development_predictions.json")
    base = predict(rows, 1., 0.)
    fitted = predict(rows, plan["area_power"], 0.)
    scores = {"other_day_density": matched_day_median(rows, train), "own_area": base, "calibrated_area": fitted}
    saved = [row | {key: float(values[i]) for key, values in scores.items()} for i, row in enumerate(rows)]
    atomic_json(output / "predictions.json", saved)
    result = {key: metrics(values, rows) for key, values in scores.items()}
    paired = paired_interval(rows, base, fitted)
    passed = all(result["calibrated_area"][key] <= .95 * result["own_area"][key]
                 for key in ("mae", "date_macro_mae"))
    atomic_json(output / "result.json", {
        "photos": len({row["photo"] for row in rows}), "courses": len(rows), "metrics": result,
        "delta_mae_95": paired, "passed": passed, "no_visible_region_positive_grams":
        sum(row["left_g"] > 0 and row["left_pixels"] == 0 for row in rows),
        "predictions_sha256": sha256_file(output / "predictions.json"),
        "protocol_sha256": sha256_file(output / "protocol.json"),
    })
    print({key: round(value["mae"], 3) for key, value in result.items()}, "delta CI", paired, "gate", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    {"freeze": setup, "evaluate": evaluate}[args.phase](args.output)
