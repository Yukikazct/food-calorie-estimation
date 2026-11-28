"""Measure fixed aspect-preserving JPEG reduction on FPB development and validation photos."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import mean, median
import sys
import urllib.request

from PIL import Image, ImageOps, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.fpb import FPBFoodWeightEstimator
from foodcal.fused_portion import FusedPortionEstimator, CONTEXT_SHARE
from foodcal.regions import MIN_REGION_PIXELS
from foodcal.runtime import file_sha256, implementation_hash
from replay_fpb_official_test_web import detect
from score_fpb_all_dishes import checked, comparison, native_arm, save, summary
from study_fpb_detected_mass import AUDIT, DETECTOR, MANIFEST, development_rows, external_rows, match, read
from verify_fpb_web_fusion import DEFAULT as CPU_ARCHIVE

DEFAULT = ROOT / "runs/fpb_large_photo_upload_v1"
MAX_BYTES = 8_000_000
MAX_PIXELS = 20_000_000
LONG_SIDE = 4096
JPEG_QUALITY = 90


def source_inventory():
    audit = read(AUDIT)
    if not audit["passed"] or audit["official_test_images_used"]:
        raise ValueError("Unaudited FPB development manifest")
    manifest_digest = file_sha256(MANIFEST)
    if audit["manifest_sha256"] != manifest_digest:
        raise ValueError("The audited development manifest changed")
    development = {}
    for text in MANIFEST.read_text(encoding="utf-8").splitlines():
        row = json.loads(text)
        if row["split"] != "val":
            continue
        photo = row["image_source"]
        entry = {"photo": photo, "path": row["image_path"], "sha256": row["image_sha256"],
                 "group": row["physical_group_id"]}
        if development.setdefault(photo, entry) != entry:
            raise ValueError("Conflicting source image metadata")
    external_lock = read(CPU_ARCHIVE / "lock.json")
    ext_plan = checked(CPU_ARCHIVE / "plan.json", external_lock["plan_sha256"])
    if (len(development), len(ext_plan["cohort"])) != (269, 85):
        raise ValueError("Development and external source cohorts changed")
    development_groups = {}
    for row in development.values():
        if development_groups.setdefault(row["sha256"], row["group"]) != row["group"]:
            raise ValueError("Equal development photos must share one source group")
    external_hashes = {row["sha256"] for row in ext_plan["cohort"]}
    if len(external_hashes) != 85 or development_groups.keys() & external_hashes:
        raise ValueError("Expected distinct image content across the two cohorts")
    return {"development": sorted(development.values(), key=lambda row: row["photo"]),
            "external_validation": ext_plan["cohort"]}, {
                "manifest_sha256": manifest_digest, "external_plan_sha256": external_lock["plan_sha256"]}


def source_details(row):
    path = ROOT / row["path"]
    with Image.open(path) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1)
    return {**row, "encoded_bytes": path.stat().st_size, "original_dimensions": [width, height],
            "orientation": orientation, "upload_eligible": width * height <= MAX_PIXELS and path.stat().st_size <= MAX_BYTES}


def prepare(output):
    source, digests = source_inventory()
    cohorts = {key: [source_details(row) for row in rows] for key, rows in source.items()}
    selected = {
        "development_rejected": [row for row in cohorts["development"] if not row["upload_eligible"]],
        "external_control": [row for row in cohorts["external_validation"]
                             if row["upload_eligible"] and max(row["original_dimensions"]) > LONG_SIDE],
    }
    if any(not rows for rows in selected.values()):
        raise ValueError("Expected both blocked development photos and high-resolution controls")
    output.mkdir(parents=True, exist_ok=True)
    save(output / "plan.json", {
        "fixed_transform": {"orientation": "Apply EXIF, then remove metadata",
                            "resize": "Fit within a 4096-pixel square without stretching; Lanczos",
                            "jpeg_quality": JPEG_QUALITY, "long_side": LONG_SIDE, "max_bytes": MAX_BYTES,
                            "max_pixels": MAX_PIXELS, "pillow": pillow_version},
        "scope": "Genuine high-resolution FPB development photos exceed the current limits. Compare the original "
                 "HTTP rejection to an explicit client-side shrink using the identical running detector and head. "
                 "For a raw fidelity control run the full-size development images locally with the same CPU FPB "
                 "and context weights without using the upload API. External validation uses the complete set of "
                 "admitted files within its frozen 85-photo population with a side longer than 4096. Their accepted "
                 "original API outputs are a direct control. No official test photos or labels and no threshold or "
                 "transform comparison for selection. This does not change the web app.",
        "evaluation": "Score after locking output. Match one-to-one by same FPB class and normalized IoU >= .5. "
                      "Report all positive measured dishes, including missed truth grams and unmatched estimated "
                      "grams, and list mechanical source-option exposure separately from whether the user confirms.",
        "sources": digests, "source_counts": {key: len(value) for key, value in cohorts.items()},
        "arms": selected, "script_sha256": file_sha256(Path(__file__)), "implementation": implementation_hash(),
    })


def compressed(raw):
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS, reducing_gap=3.0)
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    encoded = stream.getvalue()
    if len(encoded) > MAX_BYTES or image.width * image.height > MAX_PIXELS:
        raise ValueError("Fixed transform did not satisfy deployed upload limits")
    return encoded, image.size


def http_prediction(raw, url, token):
    status, result, retries = detect(raw, url, token)
    if status != 200:
        return {"status": status, "error": result["error"], "regions": [], "retries": retries}
    if (result["detector"]["method"] != "fpb_portions"
            or len(result["regions"]) != result["selection"]["returned_count"]):
        raise ValueError("Unexpected service response")
    regions = []
    for box in result["regions"]:
        mass = box["mass_estimate"]
        if mass and (mass["confirmed"] or mass["mass_source"] != "fpb_context_fusion"
                     or mass["estimated_g"] != (1 - CONTEXT_SHARE) * box["upstream_g"] + CONTEXT_SHARE * mass["context_g"]):
            raise ValueError("Unexpected weight or confirmation state")
        regions.append({key: box[key] for key in ("bbox", "source_class_id", "source_class", "upstream_g")}
                       | {"fused_g": mass["estimated_g"] if mass else None,
                          "source_option": mass.get("preparation_reference_id") if mass else None})
    return {"status": status, "regions": regions, "selection": result["selection"], "retries": retries}


def raw_regions(raw, detector, fusion):
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    regions = []
    for guess in detector.predict(image)["regions"]:
        left, top, right, bottom = guess["bbox"]
        width, height = (right - left) * image.width, (bottom - top) * image.height
        if min(width, height) < 4 or width * height < MIN_REGION_PIXELS:
            continue
        original = guess["grams_estimate"]
        try:
            mass = fusion.compare_region(image, guess["bbox"], original) if original is not None else None
        except ValueError:
            mass = None
        regions.append({key: guess[key] for key in ("bbox", "source_class_id", "source_class")}
                       | {"fused_g": mass["estimated_g"] if mass else None})
    return regions


def predict(output, port):
    import torch

    plan = read(output / "plan.json")
    if plan["script_sha256"] != file_sha256(Path(__file__)) or plan["implementation"] != implementation_hash():
        raise ValueError("The protocol was frozen under a different implementation")
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=20) as response:
        info = json.load(response)
    instance = info["instance"]
    if (instance["implementation_sha256"] != plan["implementation"]
            or not info["instance_mass_model"]["fused_portion_available"]
            or info["instance_mass_model"]["metadata"]["device"] != "cpu"):
        raise ValueError("Start the matching CPU-serving FPB instance with its frozen weights")
    torch.set_num_threads(2)
    detector = FPBFoodWeightEstimator(device="cpu")
    fusion = FusedPortionEstimator()
    photos = output / "transformed"
    photos.mkdir(exist_ok=True)
    rows = []
    for cohort, images in plan["arms"].items():
        for photo in images:
            path = ROOT / photo["path"]
            if file_sha256(path) != photo["sha256"]:
                raise ValueError("The source photo changed since planning")
            raw = path.read_bytes()
            baseline = http_prediction(raw, url, info["token"])
            expected_status = 200 if photo["upload_eligible"] else 400
            if baseline["status"] != expected_status:
                raise ValueError(f"Unexpected source acceptance for {photo['photo']}: {baseline['status']}")
            encoded, dimensions = compressed(raw)
            transformed = photos / (photo["sha256"][:20] + ".jpg")
            if not transformed.exists():
                transformed.write_bytes(encoded)
            if transformed.read_bytes() != encoded:
                raise ValueError("The fixed transform is no longer reproducible")
            prediction = http_prediction(encoded, url, info["token"])
            if prediction["status"] != 200:
                raise ValueError(f"The running app rejected the reduced photo {photo['photo']}")
            locally_full_size = raw_regions(raw, detector, fusion) if cohort == "development_rejected" else []
            rows.append({
                "cohort": cohort, "photo": photo["photo"], "source_sha256": photo["sha256"],
                "result_path": str(transformed.relative_to(output)), "result_sha256": file_sha256(transformed),
                "result_bytes": len(encoded), "result_dimensions": dimensions,
                "original": baseline, "reduced": prediction, "full_size_cpu_reference": locally_full_size})
            print(cohort, len(rows), photo["original_dimensions"], "->", dimensions,
                  "original status", baseline["status"], "reduced boxes", len(prediction["regions"]), flush=True)
    save(output / "predictions.json", rows)
    save(output / "lock.json", {"plan_sha256": file_sha256(output / "plan.json"),
         "predictions_sha256": file_sha256(output / "predictions.json"), "instance": instance})


def locked_trial(output):
    lock = read(output / "lock.json")
    plan = checked(output / "plan.json", lock["plan_sha256"])
    observations = checked(output / "predictions.json", lock["predictions_sha256"])
    if lock["instance"]["implementation_sha256"] != plan["implementation"]:
        raise ValueError("Prediction server diverged from the frozen plan")
    return plan, observations, lock


def score(output):
    plan, observations, lock = locked_trial(output)
    names = {int(i): v for i, v in read(DETECTOR / "config.json")["id2label"].items()}
    truth = {"development_rejected": {row["photo"]: row for row in development_rows(names)},
             "external_control": {row["photo"]: row for row in external_rows(names)}}
    expected = {(cohort, row["photo"]): row for cohort, rows in plan["arms"].items() for row in rows}
    arms = defaultdict(lambda: defaultdict(list))
    options = defaultdict(int)
    for response in observations:
        cohort, image = response["cohort"], response["photo"]
        source = expected.pop((cohort, image))
        ref = truth[cohort][image]
        if not source["sha256"] == ref["sha256"] == response["source_sha256"] or source["group"] != ref["group"]:
            raise ValueError("Source or cohort identity does not match the reference")
        if file_sha256(output / response["result_path"]) != response["result_sha256"]:
            raise ValueError("Transformed RGB changed")
        for label in ("original", "reduced"):
            arms[cohort][label].append(native_arm(ref, response[label]["regions"], "fused_g"))
        if cohort == "development_rejected":
            arms[cohort]["full_size_cpu_reference"].append(native_arm(ref, response["full_size_cpu_reference"], "fused_g"))
        options[cohort] += sum(bool(box["source_option"]) for box in response["reduced"]["regions"])
    if expected:
        raise ValueError("A planned observation is missing")
    metrics = {"scope": plan["scope"], "implementation": plan["implementation"], "groups_per_cohort": {
                   cohort: len({row["group"] for row in rows}) for cohort, rows in plan["arms"].items()},
               "metrics": {cohort: {label: summary(rows) for label, rows in trials.items()} for cohort, trials in arms.items()},
               "reduced_minus_original": {cohort: comparison(trials["reduced"], trials["original"])
                                          for cohort, trials in arms.items()},
               "reduced_minus_full_size_cpu_development": comparison(arms["development_rejected"]["reduced"],
                                                          arms["development_rejected"]["full_size_cpu_reference"]),
               "preparation_options_on_reduced_service_boxes": dict(options),
               "prediction_sha256": lock["predictions_sha256"]}
    save(output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def score_browser(output, browser_path):
    plan, observations, lock = locked_trial(output)
    browser = read(browser_path)
    fpb_assets = {name: digest for name, digest in lock["instance"]["auxiliary_assets"].items()
                  if name.startswith("fpb_")}
    if browser["implementation"] != plan["implementation"] or browser["fpbAssets"] != fpb_assets:
        raise ValueError("Browser and reference outputs must use the same service version and FPB assets")
    if not browser["eachOptInSendsResizedBytesOnly"] or not browser["suggestedGramsRequireConfirmation"]:
        raise ValueError("Browser replay did not verify the resize and confirmation path")
    names = {int(i): v for i, v in read(DETECTOR / "config.json")["id2label"].items()}
    truth = {row["photo"]: row for row in development_rows(names)}
    expected = {row["photo"]: row for row in plan["arms"]["development_rejected"]}
    references = {row["photo"]: row for row in observations if row["cohort"] == "development_rejected"}
    scores, pairs = defaultdict(list), defaultdict(list)
    for fixture in browser["fixtures"]:
        photo = fixture["source"]
        source, ref, reference = expected.pop(photo), truth[photo], references[photo]
        if (not source["sha256"] == ref["sha256"] == fixture["source_sha256"] == reference["source_sha256"]
                or source["group"] != ref["group"] or not source["encoded_bytes"] <= MAX_BYTES
                or fixture["resized_sha256"] == source["sha256"]
                or not 0 < fixture["bytes"] <= MAX_BYTES or not 0 < max(fixture["dimensions"]) <= LONG_SIDE):
            raise ValueError(f"Browser fixture is inconsistent with the frozen source: {photo}")
        canvas = [region | {"fused_g": region["fusedGrams"]} for region in fixture["candidates"]]
        scores["browser"].append(native_arm(ref, canvas, "fused_g"))
        for label, regions in {"original_upload": reference["original"]["regions"],
                               "original_offline": reference["full_size_cpu_reference"],
                               "pillow_resize": reference["reduced"]["regions"]}.items():
            scores[label].append(native_arm(ref, regions, "fused_g"))
            for pair in match(regions, canvas):
                previous, current = regions[pair["truth"]]["fused_g"], canvas[pair["guess"]]["fused_g"]
                if previous is not None and current is not None:
                    pairs[label].append((pair["iou"], abs(previous - current)))
    if expected:
        raise ValueError("Browser evidence is missing planned development fixtures")
    parity = {}
    for label, records in pairs.items():
        overlaps, errors = zip(*records)
        parity[label] = {"matched_boxes_with_weight": len(records), "iou_min": min(overlaps),
                         "iou_median": median(overlaps), "mean_absolute_weight_change_g": mean(errors),
                         "max_absolute_weight_change_g": max(errors)}
    save(browser_path.parent / "metrics.json", {
        "scope": "Browser-generated JPEGs from the frozen FPB oversized development cohort; no official test use.",
        "implementation": plan["implementation"], "browser_evidence_sha256": file_sha256(browser_path),
        "prediction_reference_sha256": lock["predictions_sha256"],
        "accuracy": {label: summary(rows) for label, rows in scores.items()},
        "box_and_weight_parity": parity,
        "browser_minus_reference": {label: comparison(scores["browser"], rows)
                                    for label, rows in scores.items() if label != "browser"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "predict", "score", "score-browser"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--port", type=int, default=60568)
    parser.add_argument("--browser-evidence", type=Path)
    arguments = parser.parse_args()
    if arguments.phase == "predict":
        predict(arguments.output.resolve(), arguments.port)
    elif arguments.phase == "score-browser":
        if not arguments.browser_evidence:
            parser.error("score-browser requires --browser-evidence")
        score_browser(arguments.output.resolve(), arguments.browser_evidence.resolve())
    else:
        {"prepare": prepare, "score": score}[arguments.phase](arguments.output.resolve())
