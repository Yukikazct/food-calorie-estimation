"""Evaluate the ten course photos through the running local food app."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean

import requests

from foodcal.nutrition import load_nutrition
from predict_course_single_dish import get_portions
from score_course_mixed_photos import read


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES = ROOT / "reports/course_submission/test_photos"


def mixed_prediction(post, image, digest):
    result = post("/api/estimate-mixed-plate", {"image": image})
    if result["image_sha256"] != digest:
        raise ValueError("Mixed-plate service returned a different image hash")
    if result["status"] != "estimated":
        return {"status": result["status"], "reason": result.get("scope_message")}
    dishes = result["candidates"]
    if not dishes:
        raise ValueError("Mixed-plate service returned an empty estimate")
    bounds = None
    missing = [d["name"] for d in dishes if d.get("kcal_low") is None or d.get("kcal_high") is None]
    if not missing:
        bounds = [sum(d[key] for d in dishes) for key in ("kcal_low", "kcal_high")]
    return {
        "status": "estimated", "dishes": [d["name"] for d in dishes],
        "grams": sum(d["estimated_g"] for d in dishes),
        "estimated_kcal": sum(d["estimated_kcal"] for d in dishes),
        "reference_range_kcal": bounds, "missing_dish_ranges": missing,
    }


def single_prediction(post, image, portions):
    result = post("/api/predict", {"image": image, "profile": "auto"})
    top = result.get("predictions", [])
    if not top or any(d.get("model_profile") != "unified" for d in top):
        return {"status": "unavailable", "reason": "The unified model did not return predictions."}
    first = top[0]["class_name"]
    output = {"top3_class_ids": [d["class_name"] for d in top],
              "top3_names": [d["name_zh"] for d in top]}
    if first not in portions:
        return {**output, "status": "no_standard_portion", "reason": f"No fixed serving for {first}"}
    serving = portions[first]
    estimate = post("/api/estimate", {"class_name": first, "grams": serving["grams"]})
    bounds = estimate["kcal_reference_range"]
    return {
        **output, "status": "estimated", "grams": serving["grams"], "serving": serving["label"],
        "estimated_kcal": estimate["estimated_kcal"],
        "reference_range_kcal": [bounds["low"], bounds["high"]] if bounds else None,
        "range_basis": bounds["basis"] if bounds else None,
    }


def summarize(rows):
    errors = [r["abs_error_kcal"] for r in rows if r["abs_error_kcal"] is not None]
    ranges = sum(r["reference_in_range"] is not None for r in rows)
    covered = sum(r["reference_in_range"] is True for r in rows)
    return {
        "photos": len(rows), "points_reported": len(errors), "ranges_reported": ranges,
        "references_in_range": covered, "coverage_over_all_photos": covered / len(rows),
        "mae_kcal_on_reported_points": mean(errors) if errors else None,
    }


def evaluate(directory, port):
    inputs = read(directory / "inference_inputs.json")
    if (len(inputs) != 10 or len({r["id"] for r in inputs}) != 10
            or any(set(r) != {"id", "path", "cuisine"} for r in inputs)
            or any(sum(r["cuisine"] == cuisine for r in inputs) != 5 for cuisine in ("中餐", "西餐"))):
        raise ValueError("Expected five blind inputs per mode with a unique ID for each photo")
    url = f"http://127.0.0.1:{port}"
    portions = get_portions(load_nutrition(ROOT / "data/nutrition.json"))
    rows = []
    with requests.Session() as session:
        session.trust_env = False
        info_response = session.get(url + "/api/info", timeout=30)
        info_response.raise_for_status()
        info = info_response.json()
        if info.get("app") != "food-calorie":
            raise ValueError("Expected the local food-calorie app")
        session.headers["X-Food-Token"] = info["token"]
        metadata = info["unified_recognizer"].get("metadata", {})

        def post(route, body):
            response = session.post(url + route, json=body, timeout=(5, 300), allow_redirects=False)
            response.raise_for_status()
            return response.json()

        for item in inputs:
            data = (directory / item["path"]).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            image = base64.b64encode(data).decode("ascii")
            try:
                if item["cuisine"] == "中餐":
                    prediction = mixed_prediction(post, image, digest)
                elif metadata.get("class_count") == 180:
                    prediction = single_prediction(post, image, portions)
                else:
                    prediction = {"status": "unavailable", "reason": "180-class model is unavailable."}
            except requests.RequestException as error:
                # Store the request type/status only. Request headers contain the session token.
                reason = f"HTTP {error.response.status_code}" if error.response is not None else type(error).__name__
                prediction = {"status": "request_error", "reason": reason}
            rows.append({**item, "image_sha256": digest, **prediction})

    # Only read the answer key after predictions for every photo have been collected.
    answers = read(directory / "references.json")
    by_hash = {a["image_sha256"]: a for a in answers}
    if len(answers) != len(rows) or set(by_hash) != {r["image_sha256"] for r in rows} or len(by_hash) != len(rows):
        raise ValueError("The answer key and blind images do not have ten matching, unique hashes")
    for row in rows:
        answer = by_hash[row["image_sha256"]]
        if (answer["id"], answer["cuisine"]) != (row["id"], row["cuisine"]):
            raise ValueError(f"Answer key metadata mismatch for {row['id']}")
        reference = answer["reference_kcal"]
        point = row.setdefault("estimated_kcal", None)
        bounds = row.setdefault("reference_range_kcal", None)
        row.update(reference_kcal=reference, abs_error_kcal=abs(reference - point) if point is not None else None,
                   reference_in_range=bounds[0] <= reference <= bounds[1] if bounds else None)
        if row["cuisine"] == "西餐":
            top = row.get("top3_class_ids", [])
            row["top1_correct"] = bool(top and top[0] == answer["course_class"])
    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "single_model": {k: metadata.get(k) for k in ("model_id", "class_count", "device", "weights_sha256", "encoder_sha256")},
        "server_implementation_sha256": info["instance"]["implementation_sha256"],
        "protocol": "Preassigned mode. Mixed plates include all API candidates. For single dishes the 180-way top-1 class determines the fixed USDA serving. Coverage uses unrounded range endpoints and all photos as denominator. MAE uses reported points only.",
        "groups": {c: summarize([r for r in rows if r["cuisine"] == c]) for c in ("中餐", "西餐")},
        "all": summarize(rows), "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    result = evaluate(args.samples, args.port)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    main()
