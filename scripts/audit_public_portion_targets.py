"""Rescore frozen FPB detections and known-name Food-R1 estimates, without fitting."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.runtime import file_sha256
from study_fpb_detected_mass import match


def frozen_json(path, expected_sha256):
    path = ROOT / "runs" / path
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"Missing or changed frozen input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(records):
    # A row contains the group, denominator, baseline cost and fused cost in grams.
    groups = defaultdict(lambda: np.zeros(3))
    for group, count, baseline, fused in records:
        groups[group] += [count, baseline, fused]
    sums = np.array(list(groups.values()))
    count, baseline, fused = sums.sum(axis=0)
    rng = np.random.default_rng(20261126)
    sampled = sums[rng.integers(len(sums), size=(10000, len(sums)))].sum(axis=1)
    delta = (sampled[:, 2] - sampled[:, 1]) / sampled[:, 0]
    return {
        "targets": int(count), "groups": len(groups),
        "original_g": baseline / count, "fusion_g": fused / count,
        "fusion_minus_original_g": (fused - baseline) / count,
        "group_bootstrap_95_g": np.quantile(delta, [.025, .975]).tolist(),
    }


def fpb_audit():
    selection = frozen_json("fpb_detected_mass_v2/selection.json",
                            "73768171106783501014063d686ca34461dad3acc1f89f7bbb199943024c26a3")
    rows = frozen_json("fpb_detected_mass_v2/external_predictions.json",
                       "68fa6aa516679a0c3c2a661a3ca0944622d6ba0d23a3e878861300c292d1bd9d")
    share = selection["selected_share"]
    center_matches, strict_matches, complete_photos, center_weights = [], [], [], []
    counts = Counter()
    for row in rows:
        path = ROOT / row["path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"FPB source image does not match receipt: {path}")
        with Image.open(path) as photo:
            size = np.array(photo.size)
        truth, guesses, group = row["truth"], row["guesses"], row["group"]
        centers, estimates = [], []
        for guess in guesses:
            box = np.array(guess["bbox_xyxy"]).reshape(2, 2)
            centers.append(box.mean(axis=0))
            raw = guess["grams_estimate"]
            estimates.append(np.array([raw, (1 - share) * raw + share * guess["context_grams"]]))

        used = set()
        for item in truth:
            grams = item["measured_grams"]
            if grams is None:
                if item["measured_grams_decimal"] != "-1":
                    raise ValueError("Unexpected FPB missing-weight encoding")
                continue
            if not guesses:
                continue
            center = np.array(item["bbox"]).reshape(2, 2).mean(axis=0) * size
            distances = np.linalg.norm(np.array(centers) - center, axis=1)
            closest = int(distances.argmin())
            if distances[closest] < 50:
                center_matches.append((group, 1, *abs(estimates[closest] - grams)))
                center_weights.append(grams)
                counts["author_center_wrong_class"] += guesses[closest]["source_class_id"] != item["source_class_id"]
                counts["author_center_reused_detection"] += closest in used
                used.add(closest)

        pairs = match(truth, guesses)
        if pairs != row["matches"]:
            raise ValueError(f"Same-class IoU matching differs from archive: {row['photo']}")
        photo_cost = np.zeros(2)
        for pair in pairs:
            grams = truth[pair["truth"]]["measured_grams"]
            if grams is not None:
                errors = abs(estimates[pair["guess"]] - grams)
                strict_matches.append((group, 1, *errors))
                photo_cost += errors
        if all(item["measured_grams"] is not None for item in truth):
            matched_truth = {p["truth"] for p in pairs}
            matched_pred = {p["guess"] for p in pairs}
            for i, item in enumerate(truth):
                if i not in matched_truth:
                    photo_cost += item["measured_grams"]
            for i, estimate in enumerate(estimates):
                if i not in matched_pred:
                    photo_cost += estimate
            complete_photos.append((group, len(truth), *photo_cost))
            counts.update(complete_photos=1, complete_true_positive=len(pairs),
                          complete_false_negative=len(truth) - len(pairs),
                          complete_false_positive=len(guesses) - len(pairs))
    center_result = summarize(center_matches)
    weight_range = max(center_weights) - min(center_weights)
    center_result.update(matched_min_g=min(center_weights), matched_max_g=max(center_weights),
                         original_normalized=center_result["original_g"] / weight_range,
                         fusion_normalized=center_result["fusion_g"] / weight_range)
    return {"photos": len(rows), "context_share": share, "counts": dict(counts),
            "author_center_matching": center_result, "same_class_iou": summarize(strict_matches),
            "complete_photos_including_misses_and_extras": summarize(complete_photos)}


def food_r1_audit():
    selection = frozen_json("nutrition5k_named_ensemble_v1/selection.json",
                            "b8ea600d0acd1f10d1a7b6ae14ba59c98e492c3a43c7a709f061a2c83a602671")
    rows = frozen_json("nutrition5k_cafe2_named_ensemble_v1/independent_named_score_rows.json",
                       "9f1ec515edd5a2b12a19d2acbb7b853f9ee2889853b805db1738750225378895")
    share = selection["public_fraction"]
    records, public_only = [], 0
    for row in rows:
        points, grams = row["point"], row["grams"]
        public, local = points["food_r1"], points["local"]
        estimate = public
        if local is None:
            public_only += 1
        else:
            estimate = share * public + (1 - share) * local
        if not np.isclose(estimate, points["ensemble"], rtol=0, atol=1e-6):
            raise ValueError(f"Archived ensemble differs for {row['query_id']}")
        records.append((row["group"], 1, abs(public - grams), abs(estimate - grams)))
    return {"photos": len({r["photo"] for r in rows}), "public_fraction": share,
            "public_only": public_only, **summarize(records)}


if __name__ == "__main__":
    print(json.dumps({"fpb": fpb_audit(), "food_r1": food_r1_audit()}, indent=2, allow_nan=False))
