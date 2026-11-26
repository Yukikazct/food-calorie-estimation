"""Recompute ACETADA development counts and errors and check marker geometry analytically."""
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image

from study_acetada_card_geometry import CARD, DEFAULT_OUTPUT, SOURCE, table_area


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    out = DEFAULT_OUTPUT
    plan = read(SOURCE / "development_rgb_plan.json")
    labels = read(SOURCE / "development_answers.json")
    assert all(row["role"] == "development" for row in plan + labels)
    lookup = {item["item_id"]: (row["participant"], item["grams"]) for row in labels for item in row["items"]}
    sign = {}
    for row in plan:
        with Image.open(row["image_path"]) as image:
            lum = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        sign[row["photo_id"]] = int.from_bytes(np.packbits(lum[:, 1:] > lum[:, :-1]).tobytes(), "big")
    distances = [(one ^ two).bit_count() for one, two in itertools.combinations(sign.values(), 2)]
    quad = np.asarray([[100.,200.],[200.,200.],[200.,300.],[100.,300.]], dtype=np.float32)
    y, x = np.mgrid[220:240, 120:160]
    assert np.isclose(table_area(quad, y, x), .08)
    scaled = quad * 2
    y2, x2 = np.mgrid[440:480, 240:320]
    assert np.isclose(table_area(scaled, y2, x2), .08)
    # The projective Jacobian must agree with the exact area of a warped small rectangle.
    trapezoid = np.asarray([[120.,201.],[200.,200.],[215.,300.],[94.,302.]], dtype=np.float32)
    corners = np.asarray([[[120,220],[160,220],[160,240],[120,240]]], dtype=np.float32)
    exact = cv2.contourArea(cv2.perspectiveTransform(corners, cv2.getPerspectiveTransform(trapezoid,CARD)))
    assert np.isclose(table_area(trapezoid, y+.5, x+.5), exact, rtol=1e-3)

    for fname, prediction_name, summary_name in [
        ("result.json","development_participant_out_predictions.json","all_targets_with_median_fallback"),
        ("auto_fruit_result.json","auto_fruit_predictions.json","all_53_fallback_included"),
    ]:
        report = read(out/fname)
        for path, fingerprint in report["inputs_sha256"].items():
            assert digest(Path(path)) == fingerprint, path
        predictions = read(out/prediction_name)
        assert len({row["participant"] for row in predictions}) == len(predictions) == 53
        for row in predictions:
            assert lookup[row["item_id"]] == (row["participant"], row["grams"])
            assert row["training_median"] == median(
                other["grams"] for other in predictions if row["participant"] != other["participant"])
        for method, stats in report[summary_name].items():
            assert abs(stats["MAE_g"] - mean(abs(r["grams"]-r[method]) for r in predictions)) < 1e-9

    tops = {row["photo_id"]: row["top"] for row in read(out/"auto_fruit_detections.json")["detections"]}
    valid_photos = {row["photo_id"] for row in predictions}
    negatives = [k for k in tops if k not in valid_photos]
    assert len(negatives) == 47
    scores = {key: top["score"] if top else 0. for key, top in tops.items()}
    auc = mean((scores[pos] > scores[neg]) + .5*(scores[pos] == scores[neg])
               for pos in valid_photos for neg in negatives)
    # Exploratory confidence gate calibrated only with other menu-negative people, without grams.
    accepted = {}
    cuts = {}
    for photo in tops:
        cut = float(np.quantile([scores[k] for k in negatives if k != photo], .90, method="higher"))
        cuts[photo] = cut
        accepted[photo] = scores[photo] > cut
    gated = {method: mean(abs(row["grams"] - (row[method] if accepted[row["photo_id"]]
                                        else row["training_median"])) for row in predictions)
             for method in ["raw_px", "ratio", "table_plane_ratio"]}
    receipt = {
        "development_only": True, "unique_participants": len(set(r["participant"] for r in plan)),
        "unique_source_pixel_hashes": len({r["pixel_sha256"] for r in plan}),
        "development_dhash_pairs": len(distances), "min_dhash_distance": min(distances),
        "pairs_distance_le_5": sum(d <= 5 for d in distances), "verified_weighted_items": len(predictions),
        "reports_recomputed": ["result.json", "auto_fruit_result.json"],
        "marker_geometry_tests": ["affine known area", "2x resize invariance", "projective Jacobian"],
        "manual_QA": "All 100 full-picture quadrilateral overlays and all 53 positive reference crops and chroma overlays visually examined. 99 marked boards visibly identified. No board visible in the one rejected image. No broad table region in fruit boxes. A small amount of rim, drink or occlusion appears in some crops. No independent corner ground truth.",
        "exploratory_score_gate": {"rule": "Score must exceed the 90th percentile (higher) of all OTHER negative-menu scores. For rejections, reuse own leave-one-person-out prior. No subset omitted.",
          "score_auroc_menu_presence": auc, "positive_cut": cuts[next(iter(valid_photos))],
          "accepted_positive": sum(accepted[k] for k in valid_photos),
          "accepted_iou_ge_half": sum(accepted[r["photo_id"]] and r["iou"]>=.5 for r in predictions),
          "accepted_negative":sum(accepted[k] for k in negatives), "all_53_MAE_g": gated},
        "reserved_data_accessed": False}
    (out/"verification.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run()
