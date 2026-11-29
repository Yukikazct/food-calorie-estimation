"""Inventory the original DFood-TJ training and 89/69/98 evaluation artifacts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re

from audit_dfood_tj import TRUTH_SHA256


ROOT = Path(__file__).resolve().parents[1]
SET = "runs/dfood_set_prediction_v1"
BAGS = "runs/dfood_region_bag_cli_v1"
TRAIN = "runs/named_rgb_grams_v1/dfood"
REGIONS = "runs/dfood_full_menu_regions_v1"
NEIGHBORS = "runs/dfood_local_reference_neighbors_v1"
DEVELOPMENT = "runs/dfood_photo_to_meal_v1"
CALIBRATION = "runs/dfood_region_bags_calibration_v1"
CALIBRATION_FEATURES = "runs/dfood_augmented_menu_calibration_v1"
SINGLE = "runs/dfood_single_dish_views_v1"
HOLDOUT = "runs/dfood_set_prediction_heldout_v1"
WEIGHED = "data/processed/chinese_portions_v2"
RAW = "data/raw/dfood_tj_v3/portion_food_v1"
TABLE_RECEIPT = "runs/chinese_portion_study_v1/feature_protocol.json"
DENSITY = "data/raw/dfood_tj_v3/DFoodTJ-Nutr.zip"
DENSITY_SHA256 = "36eb81b01fae2a946f9515dd63b17477133c236920f5b4289f0ddf4db5d90105"


def files(directory, *names):
    return {f"{directory}/{name}" for name in names}


REVIEWED = (
    ("runs/dfood_train_reviewed_bindings_v1", "confirmed_name_region_only.json", "confirmed_sha256"),
    ("runs/dfood_expanded_training_blind_v1/reconciliation", "confirmed_name_region_only.json", "confirmed_sha256"),
    ("runs/dfood_verified_region_mass_binding_v1", "verified_bindings.json", "manifest_sha256"),
)
MODEL_FILES = files(SET, "model.json", "selection.json", "head.safetensors") | files(
    BAGS, "model.json", "head.safetensors", "references.npz",
)
REGION_RECEIPTS = files(REGIONS, "automatic_receipt.json", "native_receipt.json")
FITTING = (files(TRAIN, "protocol.json", "train.json", "feature_receipt.json")
           | files(NEIGHBORS, "protocol.json", "global_features.npz")
           | files(DEVELOPMENT, "images_only.json") | REGION_RECEIPTS
           | files(SINGLE, "crop_receipt.json", "single_views.json", "single_vectors.npz")
           | {f"{WEIGHED}/menu.json", f"{CALIBRATION}/freeze.json",
              "runs/dfood_singleton_supervision_v1/train_pairs.json"})
for folder, record, _ in REVIEWED:
    FITTING |= files(folder, "receipt.json", record)
REFERENCE = files(WEIGHED, "menu.json", "photos.json") | {TABLE_RECEIPT, f"{RAW}/truth_raw_v3.xlsx", DENSITY}
DEVELOPMENT_FILES = (
    FITTING | MODEL_FILES | files(SET, "both_locked.json", "development/predictions.json", "calibration/predictions.json")
    | files(CALIBRATION, "worklist.json") | files(CALIBRATION_FEATURES, "feature_receipt.json", "features.npz")
    | REFERENCE
)
HOLDOUT_FILES = (
    MODEL_FILES | REFERENCE | files(HOLDOUT, "protocol.json", "images_only.json", "freeze_lock.json")
    | files(BAGS, "menu.json")
    | files("models/dinov2-small", "config.json", "model.safetensors")
    | files("models/grounding-dino-tiny", "config.json", "preprocessor_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.txt", "model.safetensors")
    | {"runs/dfood_native_region_transfer_v1/adapted/weights/last.pt"}
)


def project_path(path):
    parent = PurePosixPath(path.replace("\\", "/"))
    if parent.is_absolute() or ".." in parent.parts or any(":" in part for part in parent.parts):
        raise ValueError(f"Expected a project-relative receipt path, got {path!r}")
    return parent.as_posix()


def inspect(root):
    development = set(DEVELOPMENT_FILES)
    holdout = set(HOLDOUT_FILES)
    checks = {}
    errors = {}
    decoded = {}

    def receipt(relative, kind=dict):
        path = root / relative
        if not path.is_file():
            return kind()
        if relative not in decoded:
            try:
                decoded[relative] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                errors[relative] = str(error)
                decoded[relative] = None
        result = decoded[relative]
        if not isinstance(result, kind):
            errors.setdefault(relative, f"Expected a JSON {kind.__name__}")
            return kind()
        return result

    def ledger(relative, field):
        entries = receipt(relative).get(field)
        if not isinstance(entries, dict) or not entries:
            if (root / relative).is_file():
                errors.setdefault(relative, f"Missing or invalid {field} checksum map")
            return {}
        return entries

    def require(relative, expected, stages, owner=None):
        try:
            relative = project_path(relative)
        except ValueError as error:
            errors[owner or relative] = str(error)
            return
        for stage in stages:
            stage.add(relative)
        if expected is None and owner is not None and not (root / owner).is_file():
            return
        if not isinstance(expected, str) or re.fullmatch("[a-fA-F0-9]{64}", expected) is None:
            errors.setdefault(owner or relative, f"Missing or invalid SHA-256 for {relative}")
        elif relative in checks and checks[relative] != expected.lower():
            errors[relative] = "Saved receipts disagree on SHA-256"
        else:
            checks[relative] = expected.lower()

    def checksums(owner, fields, stages):
        declared = receipt(owner)
        for relative, field in fields.items():
            require(relative, declared.get(field), stages, owner)

    def sample_ids(relative, *, count=None, image_stage=None, id_field="photo", reviewed=False):
        result = set()
        entries = receipt(relative, list)
        if count is not None and (root / relative).is_file() and len(entries) != count:
            errors.setdefault(relative, f"Expected {count} frozen photos, found {len(entries)}")
        for row in entries:
            if not isinstance(row, dict):
                errors.setdefault(relative, "Expected photo identity records")
                continue
            if reviewed and id_field == "nutr" and (row.get("role") != "train" or not row.get("strict_same_role_component")):
                continue
            photo = row.get(id_field)
            if not isinstance(photo, str) or re.fullmatch("[0-9]{6}", photo) is None:
                errors.setdefault(relative, "Invalid photo identifier")
                continue
            if photo in result and not reviewed:
                errors.setdefault(relative, f"Repeated photo identifier {photo}")
            result.add(photo)
            if image_stage is not None:
                path = f"{RAW}/photos/{photo}.png"
                recorded_path = row.get("path")
                if not isinstance(recorded_path, str) or recorded_path.replace("\\", "/") != path:
                    errors.setdefault(relative, f"Unexpected photo path for {photo}")
                require(path, row.get("image_sha256"), [image_stage], relative)
        return result

    def embeddings(owner, folder, expected):
        declared = ledger(owner, "sha256")
        for photo in sorted(expected or declared.keys()):
            if re.fullmatch("[0-9]{6}", photo) is None:
                errors.setdefault(owner, "Invalid photo identifier in checksum map")
                continue
            require(f"{folder}/{photo}.npz", declared.get(photo), [development], owner)

    checksums(f"{SET}/both_locked.json",
              {f"{SET}/{role}/predictions.json": role for role in ("development", "calibration")}, [development])
    checksums(f"{SET}/model.json", {f"{SET}/head.safetensors": "head_sha256",
              f"{SET}/selection.json": "selection_sha256", f"{BAGS}/head.safetensors": "base_sha256",
              f"{BAGS}/references.npz": "gallery_sha256"}, [development, holdout])
    bags_model = f"{BAGS}/model.json"
    for path, sha in ledger(bags_model, "sha256").items():
        require(path, sha, [holdout], bags_model)
    checksums(f"{TRAIN}/protocol.json", {f"{TRAIN}/train.json": "train_sha256"}, [development])
    checksums(f"{NEIGHBORS}/protocol.json", {f"{NEIGHBORS}/global_features.npz": "global_sha256"}, [development])
    training = sample_ids(f"{TRAIN}/train.json", count=418)
    dev_photos = sample_ids(f"{DEVELOPMENT}/images_only.json", count=89, image_stage=development)
    sample_ids(f"{CALIBRATION}/worklist.json", count=69, image_stage=development)
    sample_ids(f"{HOLDOUT}/images_only.json", count=98, image_stage=holdout)
    embeddings(f"{TRAIN}/feature_receipt.json", f"{TRAIN}/tokens", training)
    embeddings(f"{REGIONS}/automatic_receipt.json", f"{REGIONS}/automatic", training | dev_photos)
    native_photos = set()
    for folder, name, field in REVIEWED:
        relative = f"{folder}/{name}"
        checksums(f"{folder}/receipt.json", {relative: field}, [development])
        native_photos |= sample_ids(relative, reviewed=True, id_field="nutr" if name == "verified_bindings.json" else "photo")
    embeddings(f"{REGIONS}/native_receipt.json", f"{REGIONS}/native", native_photos)
    checksums(f"{SINGLE}/crop_receipt.json", {f"{SINGLE}/single_views.json": "views_hash",
              f"{SINGLE}/single_vectors.npz": "embeddings_sha256"}, [development])
    checksums(f"{CALIBRATION}/freeze.json", {f"{CALIBRATION}/worklist.json": "worklist_sha256"}, [development])
    checksums(f"{CALIBRATION_FEATURES}/feature_receipt.json", {f"{CALIBRATION_FEATURES}/features.npz": "features",
              f"{CALIBRATION}/worklist.json": "worklist"}, [development])
    checksums(f"{HOLDOUT}/freeze_lock.json", {f"{HOLDOUT}/protocol.json": "protocol_sha256"}, [holdout])
    history = f"{HOLDOUT}/protocol.json"
    historical_checksums = {path.replace("\\", "/"): sha for path, sha in ledger(history, "sha256").items()}
    require(f"{HOLDOUT}/images_only.json", historical_checksums.get(f"{HOLDOUT}/images_only.json"), [holdout], history)
    checksums(TABLE_RECEIPT, {f"{WEIGHED}/photos.json": "photos_sha256"}, [development, holdout])
    require(f"{RAW}/truth_raw_v3.xlsx", TRUTH_SHA256, [development, holdout])
    require(DENSITY, DENSITY_SHA256, [development, holdout])
    for path, sha in checks.items():
        if (root / path).is_file():
            try:
                with (root / path).open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != sha:
                        errors[path] = "SHA-256 differs from the saved receipt"
            except OSError as error:
                errors[path] = str(error)

    def summarize(required):
        invalid = {path: errors[path] for path in sorted(required & errors.keys())}
        missing = sorted(path for path in required if not (root / path).is_file())
        return {"ready": not invalid and not missing, "required_files": len(required),
                "checked_hashes": len({path for path in required & checks.keys() if (root / path).is_file()}),
                "missing": missing, "invalid": invalid}

    return {"root": str(root), "development_and_calibration": summarize(development),
            "historical_holdout_inputs": summarize(holdout)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root or a copy of the archived research files")
    parser.add_argument("--json", action="store_true", help="Emit the inventory as JSON")
    args = parser.parse_args()
    result = inspect(args.root.resolve())
    stages = {key: value for key, value in result.items() if key != "root"}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        for key, stage in stages.items():
            print(f"{key}: {len(stage['missing'])} missing, {len(stage['invalid'])} invalid, "
                  f"{stage['checked_hashes']} hashes checked")
            for path in stage["missing"]:
                print(f"  missing {path}")
            for path, reason in stage["invalid"].items():
                print(f"  invalid {path}: {reason}")
    return 0 if all(stage["ready"] for stage in stages.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
