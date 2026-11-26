"""Develop a fiducial-scaled, known-item portion comparison using ACETADA before images."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares


SOURCE = Path("runs/new_rgb_portion_projects_audit_v1/acetada_before_meals_v1")
DEFAULT_OUTPUT = Path("runs/acetada_card_geometry_v1")
ANNOTATIONS = Path(__file__).with_name("acetada_fruit_rois.json")
CARD = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
WARP_SIZE = 80
# Chromatic centers of the printed marker. Canonical OpenCV hue values are modulo 180.
PATCHES = [(0.15, 0.16, 0), (0.50, 0.16, 57), (0.85, 0.16, 116),
           (0.15, 0.61, 93), (0.50, 0.61, 151), (0.85, 0.61, 26),
           (0.33, 0.83, 32), (0.67, 0.83, 12)]
WHITE = [(0.33, 0.16), (0.67, 0.16), (0.15, 0.39), (0.85, 0.39),
         (0.33, 0.61), (0.67, 0.61)]
X = (np.array([p[0] for p in PATCHES]) * (WARP_SIZE - 1)).round().astype(int)
Y = (np.array([p[1] for p in PATCHES]) * (WARP_SIZE - 1)).round().astype(int)
TARGET = np.array([p[2] for p in PATCHES])
WX, WY = np.round(np.array(WHITE).T * (WARP_SIZE - 1)).astype(int)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout_score(warp):
    hsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
    hue, saturation, _ = hsv[Y, X].astype(float).T
    error = np.abs(hue - TARGET)
    distance = np.minimum(error, 180 - error)
    match = (distance <= 16) & (saturation >= 56)
    white = hsv[WY, WX]
    neutral = (white[:, 1] < 85) & (white[:, 2] >= 85)
    return float(match.sum() + .22 * neutral.sum() - .01 * np.mean(distance))


def locate_card(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    maps = (cv2.Canny(gray, 45, 125), cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8))
    candidates = {}
    for edges in maps:
        contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            area = abs(cv2.contourArea(contour))
            if not 1050 < area < gray.size * .06:
                continue
            quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            points = quad[:, 0, :].astype(np.float32)
            if cv2.contourArea(points, oriented=True) < 0:
                points = points[::-1].copy()
            for start in range(4):
                oriented = np.roll(points, start, axis=0)
                key = tuple(np.round(oriented.ravel() / 2).astype(int))
                if key not in candidates:
                    h = cv2.getPerspectiveTransform(oriented, CARD * (WARP_SIZE - 1))
                    warp = cv2.warpPerspective(bgr, h, (WARP_SIZE, WARP_SIZE))
                    candidates[key] = (layout_score(warp), oriented)
    if not candidates:
        return None, None
    score, quad = max(candidates.values(), key=lambda x: x[0])
    return (quad if score > 7.1 else None), score


def fruit_area(bgr, box):
    """Count high-chroma fruit pixels inside the annotated rectangle at native resolution."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = np.round(np.asarray(box) * [w/320, h/240, w/320, h/240]).astype(int)
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = (sat >= 55) & (val > 38) & ((hue < 84) | (hue >= 160))
    rows, cols = np.where(mask)
    return rows + y0, cols + x0, (x0, y0, x1, y1)


def table_area(quad, rows, cols):
    """Sum local Jacobian areas in the printed card's coordinate system."""
    h = cv2.getPerspectiveTransform(quad, CARD)
    denom = h[2, 0] * cols + h[2, 1] * rows + h[2, 2]
    # Reject rectifications crossing the table's projective horizon.
    center_denom = h[2, :2] @ quad.mean(axis=0) + h[2, 2]
    if np.any(denom * center_denom <= 0):
        return None
    return float(np.sum(abs(np.linalg.det(h)) / (np.abs(denom) ** 3)))


def extract(data, rois, out):
    records, fruit, tiles, crops = [], [], [], []
    for index, meal in enumerate(data):
        path = Path(meal["image_path"])
        assert meal["role"] == "development" and hashfile(path) == meal["sha256"]
        bgr = cv2.imread(str(path))
        quad, score = locate_card(bgr)
        card_area = float(cv2.contourArea(quad)) if quad is not None else None
        records.append({"photo_id": meal["photo_id"], "participant": meal["participant"],
                        "card_quad": quad.tolist() if quad is not None else None,
                        "card_area_px": card_area, "layout_score": score})
        tile = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((200, 150))
        draw = ImageDraw.Draw(tile)
        if quad is not None:
            points = [tuple(p) for p in quad * (200/bgr.shape[1])]
            draw.line(points + points[:1], fill=(5, 240, 55), width=2)
        draw.text((1, 1), str(index), fill="white", stroke_width=1, stroke_fill="black")
        tiles.append(tile)
        for item in meal["known_items"]:
            if item["name"] != "Fruit salad":
                continue
            rows, cols, box = fruit_area(bgr, rois[item["item_id"]])
            planar_area = table_area(quad, rows, cols) if quad is not None else None
            fruit.append({"photo_id": meal["photo_id"], "participant": meal["participant"],
                          "item_id": item["item_id"], "name": item["name"],
                          "raw_px": int(len(rows)), "card_area_px": card_area,
                          "ratio": len(rows) / card_area if card_area else None,
                          "table_plane_ratio": planar_area})
            x0, y0, x1, y1 = box
            crop = bgr[y0:y1, x0:x1].copy()
            overlay = crop.copy()
            overlay[rows-y0, cols-x0] = (220, 40, 60)
            overlay = cv2.addWeighted(overlay, .62, crop, .38, 0)
            vis = Image.new("RGB", (160, 74), "white")
            for i, region in enumerate((crop, overlay)):
                im = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
                im.thumbnail((80, 57))
                vis.paste(im, (i*80, 0))
            ImageDraw.Draw(vis).text((0, 58), str(index), fill="black")
            crops.append(vis)
    assert len(fruit) == len(rois)
    for name, images, width in (("card_detection_qa", tiles, 5), ("fruit_roi_qa", crops, 6)):
        a, b = images[0].size
        for n in range(0, len(images), 25 if name == "card_detection_qa" else 30):
            batch = images[n:n + (25 if name == "card_detection_qa" else 30)]
            sheet = Image.new("RGB", (a * width, b * ((len(batch)+width-1)//width)), "white")
            for i, im in enumerate(batch):
                sheet.paste(im, (i % width * a, i // width * b))
            sheet.save(out/f"{name}_{n}.jpg", quality=90)
    return records, fruit


def robust_prediction(training, target, feature):
    x = np.log(np.array([row[feature] for row in training]))
    y = np.log(np.array([row["grams"] for row in training]))
    center = x.mean()
    fit = least_squares(lambda p: p[0] + p[1] * (x-center) - y,
                        [np.median(y), .7], loss="soft_l1", f_scale=.3)
    return float(np.exp(fit.x[0] + fit.x[1] * (np.log(target[feature]) - center)))


def summarize(rows, model_names):
    result = {}
    for name in model_names:
        err = np.array([r[name] - r["grams"] for r in rows])
        grams = np.array([r["grams"] for r in rows])
        result[name] = {"n": len(rows), "MAE_g": float(np.mean(np.abs(err))),
                        "median_AE_g": float(np.median(np.abs(err))),
                        "WAPE_pct": float(100*np.abs(err).sum()/grams.sum())}
    return result


def paired(rows, model_a, model_b):
    delta = np.array([abs(r[model_a]-r["grams"]) - abs(r[model_b]-r["grams"]) for r in rows])
    rng = np.random.default_rng(20261126)
    means = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    return {"models": [model_a, model_b], "MAE_delta_g": float(delta.mean()),
            "bootstrap_95pct_g": np.quantile(means, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    plan = read(SOURCE / "development_rgb_plan.json")
    assert len({r["participant"] for r in plan}) == len({r["pixel_sha256"] for r in plan}) == 100
    rois = read(ANNOTATIONS)["regions"]
    cards, fruit = extract(plan, rois, out)
    save(out/"development_cards.json", cards)
    save(out/"development_fruit_features.json", fruit)
    # All geometry has been computed before the development weighing table is accessed.
    labels = {item["item_id"]: (r["photo_id"], r["participant"], item["name"], item["grams"])
              for r in read(SOURCE/"development_answers.json") for item in r["items"]}
    assert len(labels) == 352
    features = ("raw_px", "ratio", "table_plane_ratio")
    def eligible(row):
        return all(row[f] is not None and row[f] > 0 for f in features)
    for row in fruit:
        photo_id, person, name, grams = labels[row["item_id"]]
        assert (photo_id, person, name) == (row["photo_id"], row["participant"], row["name"])
        row["grams"] = grams
    models = ("training_median", "same_geometry_training_median", *features)
    predictions = []
    for row in fruit:
        train = [r for r in fruit if r["participant"] != row["participant"]]
        matched = [r for r in train if eligible(r)]
        assert all(r["photo_id"] != row["photo_id"] for r in train)
        median = float(np.median([r["grams"] for r in train]))
        matched_median = float(np.median([r["grams"] for r in matched]))
        pred = {k: row[k] for k in ("photo_id","participant","item_id","grams")}
        pred.update({"training_median": median, "same_geometry_training_median": matched_median,
                     "geometry_available": eligible(row),
                     "n_fit": len(matched)})
        for feature in features:
            pred[feature] = robust_prediction(matched, row, feature) if eligible(row) else median
        predictions.append(pred)
    good = [r for r in predictions if r["geometry_available"]]
    save(out/"development_participant_out_predictions.json", predictions)
    result = {"scope": "development; one before photo per person; leave-one-participant-out",
              "input_photos": len(plan), "known_named_items": len(labels),
              "cards_detected": sum(r["card_quad"] is not None for r in cards),
              "fruit_targets": len(fruit), "geometry_available": len(good),
              "matched": summarize(good, models), "all_targets_with_median_fallback": summarize(predictions, models),
              "paired_on_matched": [paired(good, a, b) for a,b in
                                    [("ratio","raw_px"), ("ratio","training_median"),
                                     ("table_plane_ratio","raw_px"), ("table_plane_ratio","ratio")]],
              "method": "Same eligible training participants per method. Primary scale control: projected visible fruit pixels divided by projected marker area. The table-plane correction is exploratory. No physical size assumed. Only the marker is located automatically; fruit ROI is visually supplied.",
              "reserved_reads": 0, "inputs_sha256": {str(p): hashfile(p) for p in (
                SOURCE/"development_rgb_plan.json", SOURCE/"development_answers.json", ANNOTATIONS,
                Path(__file__))}}
    save(out/"result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
