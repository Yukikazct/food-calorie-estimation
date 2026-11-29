"""Run the frozen DFood energy-loss comparison on the 98 historical RGB meals."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs/dfood_energy_loss_v1"
BASELINE = ROOT / "runs/dfood_set_prediction_v1"
HISTORY = ROOT / "runs/dfood_set_prediction_heldout_v1"
GALLERY = ROOT / "runs/dfood_region_bag_cli_v1"
PHOTOS = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/photos"
SETTINGS = ["four_hidden_exemplars", 56, .5, .5]
ARMS = ("baseline", "energy_weighted")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require_gate(output):
    from score_dfood_energy_loss import require_development_gate

    development = output / "evaluation"
    if not (development / "score_lock.json").is_file():
        raise ValueError("Run and score both development cohorts before freezing the historical holdout")
    provenance = read(development / "protocol.json")["provenance"]
    require_development_gate(development, provenance)
    return provenance


def historical_rows():
    protocol_path = HISTORY / "protocol.json"
    manifest = HISTORY / "images_only.json"
    if not all(path.is_file() for path in (protocol_path, manifest, HISTORY / "freeze_lock.json")):
        raise ValueError("Restore the original historical identity files or use the original "
                         "confirm_dfood_set_prediction_heldout.py freeze with its archived inputs")
    if digest(protocol_path) != read(HISTORY / "freeze_lock.json")["protocol_sha256"]:
        raise ValueError("The historical identity protocol changed")
    hashes = {path.replace("\\", "/"): value for path, value in read(protocol_path)["sha256"].items()}
    if digest(manifest) != hashes.get(manifest.relative_to(ROOT).as_posix()):
        raise ValueError("The historical 98-photo manifest changed")
    rows = read(manifest)
    if (
        len(rows) != 98 or len({r["person"] for r in rows}) != 12 or
        any(len({r[key] for r in rows}) != 98 for key in ("photo", "meal", "component", "image_sha256"))
    ):
        raise ValueError("Expected 98 historical meals from 12 distinct participants")
    for row in rows:
        expected = (PHOTOS / (row["photo"] + ".png")).relative_to(ROOT).as_posix()
        if not row["photo"].isdecimal() or row["path"].replace("\\", "/") != expected:
            raise ValueError(f"Unexpected historical photo path: {row['path']}")
        row["path"] = expected
    return rows


def freeze(output, baseline):
    from score_dfood_energy_loss import load_sealed

    provenance = require_gate(output)
    models = {"baseline": baseline, "energy_weighted": output / "energy_weighted"}
    if (
        digest(models["baseline"] / "model.json") != provenance["baseline_model_sha256"] or
        digest(models["energy_weighted"] / "model.json") != provenance["model_sha256"]
    ):
        raise ValueError("The two model identities must match the passing development comparison")
    specs = [read(model / "model.json") for model in models.values()]
    if (
        any(spec["settings"] != SETTINGS for spec in specs) or
        any(specs[0][key] != specs[1][key] for key in ("codes", "base_sha256", "gallery_sha256"))
    ):
        raise ValueError("The comparison changed inference settings or shared reference assets")
    rows = historical_rows()
    protocol, previous, _ = load_sealed(output / "evaluation", "development")
    menu = Path(protocol["menu"])
    if digest(menu) != protocol["menu_sha256"]:
        raise ValueError("The recipe-density table changed after the development score")
    for key in ("photo", "person", "meal", "image_sha256", "component"):
        overlap = {r[key] for r in rows} & {r.get(key) for r in previous}
        if overlap:
            raise ValueError(f"Development and historical holdout share {key}")
    inputs = [
        Path(__file__), output / "evaluation" / "score_lock.json", menu,
        GALLERY / "model.json", GALLERY / "head.safetensors", GALLERY / "references.npz",
        *(model / name for model in models.values()
          for name in ("model.json", "selection.json", "head.safetensors")),
        *(ROOT / "scripts" / name for name in (
            "infer_dfood_set_prediction.py", "infer_dfood_region_bags.py",
            "study_dfood_set_prediction.py", "replay_dfood_augmented_menu.py",
            "evaluate_dfood_dish_reporting.py", "score_dfood_energy_loss.py",
        )),
        *(ROOT / "foodcal" / name for name in ("dfood_reporting.py", "dfood_set.py", "dfood_visual.py")),
    ]
    hashes = {str(path): digest(path) for path in inputs}
    directory = output / "heldout"
    directory.mkdir(exist_ok=False)
    identity = directory / "identity.json"
    write_new(identity, {
        "scope": "Historical DFood-TJ holdout. Earlier project studies used this cohort.",
        "provenance": provenance,
        "models": {arm: str(path) for arm, path in models.items()},
        "inputs_sha256": hashes,
        "images": rows,
    })
    write_new(directory / "identity_lock.json", {"identity_sha256": digest(identity)})
    print("Frozen 98 historical meal identities. Original pixels and weighed answers remain unopened.")


def frozen(output):
    directory = output / "heldout"
    identity_path = directory / "identity.json"
    lock = read(directory / "identity_lock.json")
    if digest(identity_path) != lock["identity_sha256"]:
        raise ValueError("The frozen holdout identity changed")
    identity = read(identity_path)
    if require_gate(output) != identity["provenance"]:
        raise ValueError("The passing development comparison changed")
    for name, expected in identity["inputs_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen holdout input changed: {name}")
    return identity, lock["identity_sha256"]


def predict(output):
    from score_dfood_energy_loss import seal_predictions

    identity, fingerprint = frozen(output)
    directory = output / "heldout"
    evaluation = directory / "evaluation"
    if (evaluation / "prediction_lock.json").is_file():
        print("Holdout forecasts are already sealed. Run the score stage to verify them.")
        return

    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    from evaluate_dfood_dish_reporting import BASELINE as REPORT_RULE, ordered_proposals
    from infer_dfood_set_prediction import PlateFeatures
    from replay_dfood_augmented_menu import masses_for
    from study_dfood_set_prediction import load_models

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    spec, baseline, shared, mix, _ = load_models(Path(identity["models"]["baseline"]))
    _, weighted, _, _, _ = load_models(Path(identity["models"]["energy_weighted"]))
    with np.load(GALLERY / "references.npz", allow_pickle=False) as gallery:
        codes, people, grams = gallery["codes"], gallery["people"], gallery["grams"]
    if list(codes) != spec["codes"]:
        raise ValueError("Shared reference gallery dish order changed")
    if set(people) & {row["person"] for row in identity["images"]}:
        raise ValueError("A holdout participant occurs in the reference gallery")
    support = np.array([
        min(9, len(set(people[grams[:, index] > 0]))) for index in range(len(codes))
    ])
    journal = directory / "journal"
    journal.mkdir(exist_ok=True)
    forecasts = []
    extractor = None
    for index, row in enumerate(identity["images"], start=1):
        image_path = ROOT / row["path"]
        forecast_path = journal / f"{index:03d}.json"
        result = {
            "role": "heldout", "photo": row["photo"], "person": row["person"], "meal": row["meal"],
            "image_path": str(image_path), "image_sha256": row["image_sha256"],
            "component": row["component"],
        }
        if digest(image_path) != row["image_sha256"]:
            raise ValueError(f"Original historical photo changed: {image_path}")
        if forecast_path.is_file():
            record = read(forecast_path)
            forecast = record["forecast"]
            if record["identity_sha256"] != fingerprint or any(
                forecast.get(key) != value for key, value in result.items()
            ):
                raise ValueError(f"The holdout journal does not match frozen photo {row['photo']}")
            forecasts.append(forecast)
            continue
        if extractor is None:
            extractor = PlateFeatures()
        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        with torch.inference_mode():
            features = extractor.extract(image)
            proposals = {arm: [] for arm in ARMS}
            if features is not None:
                _, regions, visible, whole = features
                _, weights = masses_for(whole)
                base_scores = shared(regions, visible, whole).sigmoid().numpy()[0]
                for arm, head in zip(ARMS, (baseline, weighted), strict=True):
                    dish_scores = head.probabilities(regions, visible, whole).numpy()[0]
                    scores = mix * dish_scores + (1 - mix) * base_scores
                    proposals[arm] = ordered_proposals(codes, scores, weights[0], support, REPORT_RULE)
        result.update(located=features is not None, proposals=proposals)
        # Checkpoint each completed photo atomically so an interrupted run can resume.
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=journal, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"identity_sha256": fingerprint, "forecast": result}, stream, allow_nan=False)
            temporary.replace(forecast_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        forecasts.append(result)
        if index in (1, 98) or index % 10 == 0:
            print(f"Paired forecasts for {index}/98 historical meals", flush=True)
    frozen(output)
    seal_predictions(
        evaluation, forecasts, identity["provenance"], phase="heldout", development=output / "evaluation",
    )


def score(output):
    from score_dfood_energy_loss import load_sealed, score_predictions

    identity, _ = frozen(output)
    evaluation, development = output / "heldout/evaluation", output / "evaluation"
    _, forecasts, _ = load_sealed(evaluation, "heldout", development)
    keys = ("photo", "person", "meal", "image_sha256", "component")
    if any(any(original[key] != forecast[key] for key in keys)
           for original, forecast in zip(identity["images"], forecasts, strict=True)):
        raise ValueError("Sealed forecasts do not correspond to the exact historical holdout")
    report = score_predictions(evaluation, phase="heldout", development=development)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "predict", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Research run directory")
    parser.add_argument("--baseline-model", type=Path, default=BASELINE, help="Baseline model directory for freeze")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.step == "freeze":
        freeze(output, args.baseline_model.resolve())
    else:
        {"predict": predict, "score": score}[args.step](output)


if __name__ == "__main__":
    main()
