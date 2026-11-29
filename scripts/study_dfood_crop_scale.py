"""Cross the fixed 418/479 training prefixes with full/plate-cropped RGB."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file, save_file
import torch

import extract_dfood_public_plate_features as plate
from foodcal.file_lock import lock_exclusive
import run_dfood_energy_public as study
from score_dfood_energy_loss import digest, read, summarize_cohort, weighed_references, write_new
from score_dfood_set_prediction_heldout import COLUMNS, evaluate_photo
import study_dfood_learning_curve as curve
import study_dfood_public_plate_crop as earlier


ROOT = study.ROOT
DATA = curve.DATA
OLD_DATA = curve.CONTROL_DATA
OLD_CACHE = ROOT / "runs/dfood_plate_features_public_676"
OLD_CROP = ROOT / "runs/dfood_public_plate_crop_v1"
EXTENSION = ROOT / "runs/dfood_plate_features_public_737"
OUTPUT = ROOT / "runs/dfood_crop_scale_v1"
ROLES = ("development", "calibration")
SIZES = (418, 479)
ARMS = tuple(f"{size}_{view}" for size in SIZES for view in ("full", "ellipse"))
COMPARISONS = ((ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[3]))


def curve_receipt():
    protocol = curve.locked_protocol(curve.OUTPUT)
    lock = read(curve.OUTPUT / "prediction_lock.json")
    for key, name in (("predictions_sha256", "predictions.json"), ("protocol_sha256", "protocol.json"),
                      ("training_sha256", "training.json"), ("features_lock_sha256", "features_lock.json")):
        if lock[key] != digest(curve.OUTPUT / name):
            raise ValueError(f"Frozen full-RGB input changed: {name}")
    if protocol["sizes"][-2:] != list(SIZES):
        raise ValueError("The full-RGB curve has different sizes")
    return read(curve.OUTPUT / "training.json")


def crop_receipt():
    if earlier.locked(OLD_CROP) != OLD_CACHE.resolve():
        raise ValueError("The previous ellipse study used a different crop feature cache")
    spec = read(OLD_CROP / "candidate/model.json")
    lock = read(OLD_CROP / "prediction_lock.json")
    if (spec["protocol_sha256"] != digest(OLD_CROP / "protocol.json")
            or spec["features"] != plate.load_receipt(OLD_CACHE)
            or spec["train_meals"] != SIZES[0]
            or lock["candidate_sha256"] != digest(OLD_CROP / "candidate/model.json")
            or lock["predictions_sha256"] != digest(OLD_CROP / "predictions.json")
            or any(digest(OLD_CROP / "candidate" / name) != sha for name, sha in spec["heads_sha256"].items())):
        raise ValueError("Previous 418-meal ellipse assets changed")
    return spec


def freeze(output):
    training = curve_receipt()
    crop = crop_receipt()
    train, queries = curve.training_and_queries(DATA)
    old_train, old_queries = curve.training_and_queries(OLD_DATA)
    if (train[:SIZES[0]] != old_train or queries != old_queries or len(train) != SIZES[1]
            or crop["codes"] != training["prefixes"][str(SIZES[0])]["labels"]
            or not training["control_418"]["same_training_rows_in_order"]):
        raise ValueError("The prior models need the same prefix, menu and assessment identities")
    old_protocol = read(OLD_CACHE / "protocol.json")
    comparable = plate.make_protocol(OLD_DATA, plate.DETECTOR, "cpu", old_protocol["chunk_size"],
                                     study.load_dataset(OLD_DATA))
    if old_protocol != comparable:
        raise ValueError("Current crop preprocessing or software differs from the frozen 418-meal cache")
    paths = (
        Path(__file__), Path(plate.__file__), Path(curve.__file__), Path(earlier.__file__),
        ROOT / "scripts/score_dfood_energy_loss.py", ROOT / "scripts/score_dfood_set_prediction_heldout.py",
        *study.protocol_files(DATA), OLD_CACHE / "receipt.json", OLD_CACHE / "protocol.json",
        OLD_CROP / "candidate/model.json", OLD_CROP / "prediction_lock.json", OLD_CROP / "predictions.json",
        curve.OUTPUT / "prediction_lock.json", curve.OUTPUT / "training.json",
        curve.CONTROL_RUN / "evaluation/score_lock.json",
    )
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", {
        "scope": "Four predeclared unweighted heads at 418 and 479 training meals, full RGB or ellipse. "
                 "The original ellipse train/evaluation features are unchanged. Extract only the 61 added "
                 "training images with the same pinned models and recipe. Use one 479-meal full-RGB "
                 "nine-person reference mass gallery restricted to each trained menu. Missing/ambiguous "
                 "plate falls back to full RGB. Seal all forecasts before loading weighed answers. "
                 "Descriptive fixed development/calibration protocol. No retuning or heldout access.",
        "seed": study.SEED, "threshold": study.THRESHOLD, "sizes": list(SIZES), "arms": list(ARMS),
        "comparisons": COMPARISONS, "gate": "Each cohort separately: lower meal kcal MAE, "
                                          "no rise in miss count or inclusive grams per portion.",
        "extension_train_photo_ids": [r["photo"] for r in train[SIZES[0]:]],
        "query_identities": [curve.forecast_identity(r) for r in queries],
        "hashes": {str(path): digest(path) for path in paths},
    })
    print(f"Prespecified 4 arms and {len(queries)} unchanged evaluation images", flush=True)


def locked(output):
    protocol = read(output / "protocol.json")
    if any(digest(Path(path)) != value for path, value in protocol["hashes"].items()):
        raise ValueError("One of the crop-scale protocol inputs changed")
    return protocol


def extension_chunks(protocol):
    train, _ = curve.training_and_queries(DATA)
    extra = train[SIZES[0]:]
    if protocol["extension_train_photo_ids"] != [r["photo"] for r in extra]:
        raise ValueError("Extension training photo order changed")
    return list(plate.chunks({"train": extra}, 16, ("train",)))


def extract(output):
    protocol = locked(output)
    EXTENSION.mkdir(parents=True, exist_ok=True)
    with (EXTENSION / ".extract.lock").open("a+b") as lock_file:
        lock_exclusive(lock_file)
        receipt_path = EXTENSION / "receipt.json"
        if receipt_path.exists():
            extension_matrix(output, protocol)
            return
        cache_protocol = EXTENSION / "protocol.json"
        spec = {
            "study_sha256": digest(output / "protocol.json"),
            "base_cache_receipt_sha256": digest(OLD_CACHE / "receipt.json"),
            "detector": plate.detector_identity(plate.DETECTOR),
            "photos": protocol["extension_train_photo_ids"],
            "scope": "Additional training rows only. Prefix and evaluation come from the 676 cache.",
        }
        if not cache_protocol.exists():
            write_new(cache_protocol, spec)
        if read(cache_protocol) != spec:
            raise ValueError("Extension output was prepared for a different protocol")
        encoder = study.verified_encoder("cpu")
        locator = plate.PlateLocator(model_dir=plate.DETECTOR, device="cpu")
        chunks, located = {}, 0
        times = []
        for chunk, rows in extension_chunks(protocol):
            path = EXTENSION / chunk
            if not path.exists():
                plate.write_chunk(path, rows, locator, encoder, "cpu")
            receipt = plate.validate_chunk(path, rows)
            chunks[chunk] = digest(path / "receipt.json")
            found = sum(part["plate_box"] is not None for part in receipt["photos"])
            located += found
            times.extend(part["detect_seconds"] for part in receipt["photos"])
            print(f"{chunk}: {found}/{len(rows)} plates", flush=True)
        write_new(receipt_path, {"protocol_sha256": digest(cache_protocol),
                                "chunks_sha256": chunks, "located": located, "profiles": plate.elapsed_summary(times)})


def extension_matrix(output, protocol):
    cache_protocol = EXTENSION / "protocol.json"
    receipt = read(EXTENSION / "receipt.json")
    index = extension_chunks(protocol)
    if (read(cache_protocol)["study_sha256"] != digest(output / "protocol.json")
            or receipt["protocol_sha256"] != digest(cache_protocol)
            or set(receipt["chunks_sha256"]) != {chunk for chunk, _ in index}):
        raise ValueError("Extension features do not match the locked study")
    matrices = []
    for chunk, rows in index:
        path = EXTENSION / chunk
        if digest(path / "receipt.json") != receipt["chunks_sha256"][chunk]:
            raise ValueError(f"Extension feature receipt changed: {chunk}")
        _, matrix = plate.validate_chunk(path, rows, return_tokens=True)
        matrices.append(matrix)
    all_tokens = torch.from_numpy(np.concatenate(matrices).astype(np.float32))
    regions = all_tokens[:, 1:]
    return regions, torch.ones(regions.shape[:2], dtype=torch.bool), all_tokens[:, 0]


def fit(output):
    protocol = locked(output)
    train, _ = curve.training_and_queries(DATA)
    codes, grams = study.load_training_truth(DATA, train)
    recipe = {row["id"]: row["kcal_per_100g"] for row in read(DATA / "menu.json")}
    density = np.asarray([recipe[code] for code in codes])
    people = np.asarray([row["group"] for row in train])
    old = plate.load_features(OLD_DATA, OLD_CACHE, ("train",))
    new = extension_matrix(output, protocol)
    train_features = tuple(torch.cat((a, b), dim=0) for a, b in zip(old, new, strict=True))
    if len(train_features[0]) != len(train):
        raise ValueError("Crop train size mismatches manifest")
    heads, _ = study.fit_heads(train_features, grams, people, np.arange(len(train)), density)
    bundle = output / "candidate"
    bundle.mkdir(exist_ok=False)
    for name in ("region", "baseline"):
        save_file(heads[name].state_dict(), str(bundle / f"{name}.safetensors"))
    write_new(bundle / "model.json", {
        "protocol_sha256": digest(output / "protocol.json"), "codes": codes,
        "extension_receipt_sha256": digest(EXTENSION / "receipt.json"),
        "heads_sha256": {path.name: digest(path) for path in bundle.glob("*.safetensors")},
    })


@torch.inference_mode()
def predict(output):
    protocol = locked(output)
    training = curve_receipt()
    old_crop = crop_receipt()
    train, queries = curve.training_and_queries(DATA)
    if [curve.forecast_identity(r) for r in queries] != protocol["query_identities"]:
        raise ValueError("Assessment photo order changed")
    train_rgb, query_rgb = curve.cached_features(curve.OUTPUT, train, queries)
    query_crop = plate.load_features(OLD_DATA, OLD_CACHE, ROLES)
    model = read(output / "candidate/model.json")
    if (model["protocol_sha256"] != digest(output / "protocol.json")
            or model["extension_receipt_sha256"] != digest(EXTENSION / "receipt.json")
            or any(digest(output / "candidate" / name) != sha for name, sha in model["heads_sha256"].items())):
        raise ValueError("479-meal crop model or feature receipt changed")
    codes, grams = study.load_training_truth(DATA, train)
    people = np.asarray([row["group"] for row in train])
    if model["codes"] != codes:
        raise ValueError("Larger crop and full model have different menus")
    old_codes = old_crop["codes"]
    indices = [codes.index(code) for code in old_codes]
    full = {}
    for size, label_codes in ((SIZES[0], old_codes), (SIZES[1], codes)):
        spec = training["prefixes"][str(size)]
        if (spec["labels"] != label_codes or
                any(digest(curve.OUTPUT / name) != value for name, value in spec["models"].items())):
            raise ValueError(f"Full-RGB weights changed for {size} meals")
        models = {"region": study.RegionBags(len(label_codes)), "baseline": study.SetDishHead(len(label_codes), 4)}
        for name, head in models.items():
            head.load_state_dict(load_file(str(curve.OUTPUT / f"{size}_{name}.safetensors")))
            head.eval()
        full[size] = models
    full[SIZES[1]]["energy_weighted"] = full[SIZES[1]]["baseline"]
    large_score, common_mass = study.infer(full[SIZES[1]], query_rgb, train_rgb[-1].numpy(), grams, people)

    def infer(heads, features):
        return (heads["region"](*features).sigmoid().numpy() +
                heads["baseline"].probabilities(*features).numpy()) * .5

    forecasts = (
        curve.proposals(old_codes, infer(full[SIZES[0]], query_rgb), common_mass[:, indices]),
        curve.proposals(old_codes, infer(earlier.load_heads(OLD_CROP / "candidate", len(old_codes)), query_crop),
                        common_mass[:, indices]),
        curve.proposals(codes, large_score["baseline"], common_mass),
        curve.proposals(codes, infer(earlier.load_heads(output / "candidate", len(codes)), query_crop), common_mass),
    )
    originals = read(curve.OUTPUT / "predictions.json")
    original_crop = read(OLD_CROP / "predictions.json")
    control = {"418_full_exact": 0, "479_full_exact": 0, "418_ellipse_menu_exact": 0}
    rows = []
    for i, query in enumerate(queries):
        identity = curve.forecast_identity(query)
        if any({key: record[key] for key in identity} != identity for record in (originals[i], original_crop[i])):
            raise ValueError("Control prediction identity differs")
        arms = dict(zip(ARMS, (values[i] for values in forecasts), strict=True))
        if arms[ARMS[0]] != originals[i]["proposals"][f"418_{curve.MODES[1]}"]:
            raise ValueError("418-meal full RGB plus common gallery failed to reproduce")
        if arms[ARMS[2]] != originals[i]["proposals"][f"479_{curve.MODES[1]}"]:
            raise ValueError("479-meal full RGB plus common gallery failed to reproduce")
        if ([item["food_id"] for item in arms[ARMS[1]]] !=
                [item["food_id"] for item in original_crop[i]["proposals"]["plate_crop"]]):
            raise ValueError("418-meal ellipse candidate ordering failed to reproduce")
        for name in control:
            control[name] += 1
        rows.append(identity | {"proposals": arms})
    write_new(output / "predictions.json", rows)
    write_new(output / "prediction_lock.json", {
        "protocol_sha256": digest(output / "protocol.json"), "predictions_sha256": digest(output / "predictions.json"),
        "candidate_sha256": digest(output / "candidate/model.json"), "controls": control,
    })
    print(f"Sealed {len(rows)} common-photo predictions across four arms; {control}", flush=True)


def score(output):
    protocol = locked(output)
    lock = read(output / "prediction_lock.json")
    for key, name in (("protocol_sha256", "protocol.json"), ("predictions_sha256", "predictions.json"),
                      ("candidate_sha256", "candidate/model.json")):
        if digest(output / name) != lock[key]:
            raise ValueError("The prediction seal no longer matches the artifacts")
    candidate = read(output / "candidate/model.json")
    if (candidate["extension_receipt_sha256"] != digest(EXTENSION / "receipt.json")
            or any(digest(output / "candidate" / name) != sha for name, sha in candidate["heads_sha256"].items())):
        raise ValueError("The crop head or feature receipt changed after sealing")
    rows = read(output / "predictions.json")
    if [{key: r[key] for key in protocol["query_identities"][0]} for r in rows] != protocol["query_identities"]:
        raise ValueError("Forecast rows differ from locked assessment identities")
    for row in rows:
        if digest(ROOT / row["image_path"]) != row["image_sha256"] or set(row["proposals"]) != set(ARMS):
            raise ValueError("One of the assessment photos or arms changed")
    truth, density, truth_hash = weighed_references({"truth": str(DATA / "evaluation_truth.json")},
                                                   rows, read(DATA / "menu.json"))
    if truth_hash != read(curve.CONTROL_RUN / "evaluation/score_lock.json")["truth_sha256"]:
        raise ValueError("Original frozen weighed evaluation scope changed")
    rows = [row | {"errors": {name: evaluate_photo(truth[row["photo"]], items, density)
                             for name, items in row["proposals"].items()}} for row in rows]
    summaries = {}
    for role in ROLES:
        cohort = [row for row in rows if row["role"] == role]
        metrics, paired, gates = {}, {}, {}
        for first, second in COMPARISONS:
            report = summarize_cohort([row | {"errors": {"baseline": row["errors"][first],
                                                          "energy_weighted": row["errors"][second]}} for row in cohort])
            baseline, challenger = report["metrics"]["baseline"], report["metrics"]["energy_weighted"]
            metrics[first], metrics[second] = baseline, challenger
            key = f"{second}_minus_{first}"
            paired[key] = report["paired_weighted_minus_baseline_95"]
            gates[key] = report["gate"] | {"no_extra_misses": challenger["missed"] <= baseline["missed"]}
        summaries[role] = {"meals": len(cohort), "people": report["people"], "metrics": metrics,
                           "participant_paired_95": paired, "gates": gates}
    fields = ("role", "photo", "person", "meal")
    with (output / "per_meal.csv").open("x", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=[*fields, "arm", *COLUMNS])
        csv_writer.writeheader()
        for row in rows:
            for arm in ARMS:
                csv_writer.writerow({key: row[key] for key in fields} | {"arm": arm} | row["errors"][arm])
    write_new(output / "metrics.json", {"results": summaries, "truth_sha256": truth_hash, "controls": lock["controls"],
                                       "predictions_sha256": lock["predictions_sha256"]})
    write_new(output / "score_lock.json", {"metrics_sha256": digest(output / "metrics.json"),
                                           "per_meal_sha256": digest(output / "per_meal.csv"),
                                           "prediction_lock_sha256": digest(output / "prediction_lock.json")})
    print(f"Scored {len(rows)} frozen development/calibration photos; no holdout scored", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "extract", "fit", "predict", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    {"freeze": freeze, "extract": extract, "fit": fit, "predict": predict, "score": score}[args.stage](args.output.resolve())
