"""Export the checksum-verified inference assets from the confirmed public DFood plate study."""

import argparse
from importlib.metadata import version
import math
from pathlib import Path
import platform
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirm_dfood_public_plate_crop import BASE, DATA, OPTIONS, OUTPUT as SEALED_STUDY, protocol_for
from download_food_detector import FILES as DETECTOR_FILES, MODEL_ID as DETECTOR_ID, REVISION as DETECTOR_REVISION
from foodcal.file_lock import lock_exclusive
from run_dfood_energy_public import ENCODER_HASHES
from score_dfood_energy_loss import digest, read, write_new


OUTPUT = ROOT / "runs/dfood_public_plate_preview_bundle_v1"
KIND = "foodcal-public-dfood-plate-preview"
SCHEMA_VERSION = 1
ENCODER_ID = "facebook/dinov2-small"
ENCODER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
ASSET_NAMES = {"region_head": "region.safetensors", "set_head": "baseline.safetensors",
               "gallery": "gallery.npz", "menu": "menu.json"}


def digest_matches(path, expected):
    measured = digest(path)
    if measured != expected:
        raise ValueError(f"Frozen source checksum differs: {path.name}")
    return measured


def sealed_holdout(run, truth):
    protocol = protocol_for(run)
    score_lock_path = run / "score_lock.json"
    score_lock = read(score_lock_path)
    prediction_lock_path = run / "prediction_lock.json"
    prediction_lock_sha = digest_matches(prediction_lock_path, score_lock["prediction_lock_sha256"])
    predictions = read(prediction_lock_path)
    protocol_sha = digest_matches(run / "protocol.json", predictions["protocol_sha256"])
    predictions_sha = digest_matches(run / "predictions.json", predictions["predictions_sha256"])
    per_meal_sha = digest_matches(run / "per_meal.csv", score_lock["per_meal_sha256"])
    metrics_path = run / "metrics.json"
    metrics_sha = digest_matches(metrics_path, score_lock["metrics_sha256"])
    result = read(metrics_path)
    truth_sha = digest_matches(truth, protocol["weight_reference_sha256"])
    holdout = result["cohorts"]["heldout"]
    base, crop = (holdout["metrics"][name] for name in ("baseline", "plate_crop"))
    counts = protocol["holdout_counts"]
    expected_gate = {
        "lower_meal_mae_kcal": crop["meal_mae_kcal"] < base["meal_mae_kcal"],
        "no_increase_inclusive_g": crop["inclusive_g"] <= base["inclusive_g"],
        "no_extra_misses": crop["missed"] <= base["missed"],
    }
    if (protocol["geometry"] != "ellipse" or result["geometry"] != "ellipse"
            or protocol["screening"]["ellipse"]["eligible"] is not True
            or result["eligible"] is not True or holdout["eligible"] is not True
            or holdout["gate"] != expected_gate or not all(expected_gate.values())
            or result["truth_sha256"] != truth_sha or counts["meals"] != 100
            or holdout["people"] != counts["participants"]
            or any(arm["meals"] != counts["meals"] or arm["portions"] != counts["measured_portions"]
                   for arm in (base, crop))):
        raise ValueError("The original paired holdout did not authorize the ellipse research preview")
    summary = {
        "counts": counts, "gate": expected_gate, "eligible": True,
        "geometry": "ellipse", "plates_located": result["plate_found"],
        "metrics": {
            arm: {key: metrics[key] for key in ("meal_mae_kcal", "inclusive_g", "missed", "extra")}
            for arm, metrics in (("baseline", base), ("plate_crop", crop))
        },
        "paired_crop_minus_baseline_95": {
            key: holdout["paired_crop_minus_baseline_95"][key]
            for key in ("meal_mae_kcal", "inclusive_g")
        },
        "source_hashes": {
            "protocol_sha256": protocol_sha, "prediction_lock_sha256": prediction_lock_sha,
            "predictions_sha256": predictions_sha, "score_lock_sha256": digest(score_lock_path),
            "metrics_sha256": metrics_sha, "per_meal_sha256": per_meal_sha, "weighed_reference_sha256": truth_sha,
        },
    }
    return protocol, summary


def validate_gallery(path, codes, base):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"vectors", "grams", "people"}:
            raise ValueError("Unexpected arrays in the official reference gallery")
        vectors, grams, people = (data[name] for name in ("vectors", "grams", "people"))
        meals = base["train_meals"]
        if (vectors.shape != (meals, 384) or vectors.dtype != np.float32
                or grams.shape != (meals, len(codes)) or grams.dtype != np.float32
                or people.shape != (meals,) or people.dtype.kind != "U"
                or len(set(people)) != base["train_people"] or not np.isfinite(vectors).all()
                or not np.isfinite(grams).all() or (grams < 0).any() or not (grams > 0).any(axis=0).all()):
            raise ValueError("The full-RGB reference gallery does not match the frozen model labels")


def upstream_pins(protocol, base):
    detector = protocol["detector"]
    expected = {name: expected for name, (_, expected) in DETECTOR_FILES.items()}
    if ((detector["model"], detector["revision"], detector["device"]) != (DETECTOR_ID, DETECTOR_REVISION, "cpu")
            or detector["upstream_digests"] != expected or base["encoder_sha256"] != ENCODER_HASHES):
        raise ValueError("The original run did not use the supported open visual models")
    return {
        "plate_detector": {
            "model": DETECTOR_ID, "revision": DETECTOR_REVISION,
            "files": {
                name: {"bytes": size, "digest": expected,
                       "algorithm": "sha256" if len(expected) == 64 else "git_blob_sha1"}
                for name, (size, expected) in DETECTOR_FILES.items()
            },
        },
        "encoder": {
            "model": ENCODER_ID, "revision": ENCODER_REVISION,
            "files": {name: {"sha256": expected} for name, expected in ENCODER_HASHES.items()},
        },
    }


def asset_sources(protocol):
    candidate_dir = OPTIONS["ellipse"] / "candidate"
    base_model_path, candidate_model_path = BASE / "model.json", candidate_dir / "model.json"
    base, candidate = read(base_model_path), read(candidate_model_path)
    codes = base["codes"]
    if (not codes or len(set(codes)) != len(codes) or any(type(code) is not int or code < 0 for code in codes)
            or candidate["codes"] != codes or base["threshold"] != .5 or base["device"] != "cpu"):
        raise ValueError("The selected crop heads do not match the public model label order and reporting threshold")
    sources = {"region_head": candidate_dir / ASSET_NAMES["region_head"],
               "set_head": candidate_dir / ASSET_NAMES["set_head"],
               "gallery": BASE / ASSET_NAMES["gallery"], "menu": DATA / ASSET_NAMES["menu"]}
    assets = {}
    for key, source in sources.items():
        sha = digest_matches(source, protocol["input_sha256"][str(source)])
        asset = {"path": ASSET_NAMES[key], "sha256": sha, "bytes": source.stat().st_size}
        if key in ("region_head", "set_head") and candidate["heads_sha256"][source.name] != sha:
            raise ValueError(f"Crop head does not match the selected model: {source.name}")
        if key == "gallery" and base["assets_sha256"][source.name] != sha:
            raise ValueError("Gallery does not match the original full-RGB reference")
        assets[key] = asset
    validate_gallery(sources["gallery"], codes, base)
    menu = read(sources["menu"])
    menu_codes = {row["id"] for row in menu}
    if (len(menu_codes) != len(menu) or not set(codes) <= menu_codes
            or any(type(row["id"]) is not int or not isinstance(row["name"], str) or not row["name"].strip()
                   or type(row["kcal_per_100g"]) not in (int, float)
                   or not math.isfinite(row["kcal_per_100g"]) or not 0 < row["kcal_per_100g"] <= 1000
                   for row in menu)):
        raise ValueError("The official menu is missing recipe information for the trained labels")
    identities = {
        "baseline_model_sha256": digest_matches(base_model_path, protocol["input_sha256"][str(base_model_path)]),
        "crop_model_sha256": digest_matches(candidate_model_path, protocol["input_sha256"][str(candidate_model_path)]),
    }
    return base, assets, sources, identities


def runtime_pins():
    versions = {name: version(name) for name in ("torch", "torchvision", "transformers", "numpy", "Pillow",
                                                 "safetensors", "scipy")}
    versions |= {"python": platform.python_version(), "opencv": cv2.__version__}
    return {"device": "cpu", "torch_threads": 4, "opencv_threads": 1, "versions": versions}


def export_bundle(run, output):
    run, output = run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new bundle directory: {output}")
    protocol, holdout = sealed_holdout(run, DATA / "heldout_truth.json")
    base, assets, sources, identities = asset_sources(protocol)
    manifest = {
        "schema_version": SCHEMA_VERSION, "kind": KIND, "geometry": "ellipse",
        "model": {"codes": base["codes"], "threshold": base["threshold"], "region_weight": .5, "set_weight": .5,
                  "reference_people": 9, "token_width": 384, "patch_count": 64},
        "assets": assets, "runtime": runtime_pins(), "upstream": upstream_pins(protocol, base),
        "provenance": {
            "source": "https://doi.org/10.57760/sciencedb.28012", "license": "CC0-1.0",
            "scope": "Public-data research preview; suggest dish names and grams for user confirmation.",
            "holdout": holdout, **identities,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.export.lock").open("a+b") as lock:
        lock_exclusive(lock)
        if output.exists():
            raise FileExistsError(f"Choose a new bundle directory: {output}")
        with TemporaryDirectory(dir=output.parent, prefix=".bundle-") as staging:
            pending = Path(staging) / "bundle"
            pending.mkdir()
            for key, source in sources.items():
                record = assets[key]
                target = pending / record["path"]
                copyfile(source, target)
                digest_matches(target, record["sha256"])
                if target.stat().st_size != record["bytes"]:
                    raise ValueError(f"Copied bundle asset has changed: {target.name}")
            write_new(pending / "manifest.json", manifest)
            pending.rename(output)
    return digest(output / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=SEALED_STUDY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest_sha = export_bundle(args.study, args.output)
    print(f"Bundle: {args.output.resolve()}")
    print(f"Manifest SHA-256: {manifest_sha}")


if __name__ == "__main__":
    main()
