"""Recalculate the Chinese plate study from source labels, fixed splits and per-photo predictions."""
import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs/chinese_portion_study_v1/menu"
DATA = ROOT / "data/processed/chinese_portions_v2"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(a, b):
    if not np.isclose(a, b, rtol=2e-6, atol=1e-5):
        raise ValueError(f"Recalculated {a}, recorded {b}")


def check_error(rows, reported):
    if not rows:
        assert reported is None
        return
    grouped = defaultdict(list)
    for group, actual, predicted in rows:
        grouped[group].append(abs(actual - predicted))
    assert (len(rows), len(grouped)) == (reported["n"], reported["patients"])
    close(mean(error for values in grouped.values() for error in values), reported["mae"])
    close(mean(mean(errors) for errors in grouped.values()), reported["patient_mae"])
    close(median(abs(a-b) for _, a, b in rows), reported["median_ae"])
    close(mean(b-a for _, a, b in rows), reported["bias"])


def audit_split(photos, partitions):
    result = {}
    prior_groups, prior_fingerprints, seen_hashes = set(), [], set()
    for name in ("held_out", "calibration", "development", "train"):
        ids = partitions[name]
        groups = {photos[key]["patient_group"] for key in ids}
        assert not groups & prior_groups
        prior_groups.update(groups)
        accepted, fingerprints = set(), set()
        for key in ids:
            with np.load(STUDY.parent / "features" / (key + ".npz")) as record:
                fingerprint = int(str(record["dhash"]), 16)
                image_hash = str(record["source_sha"])
                assert image_hash not in seen_hashes
                assert all((fingerprint ^ other).bit_count() > 5 for other in prior_fingerprints)
                seen_hashes.add(image_hash)
                fingerprints.add(fingerprint)
                if record["plate"].size:
                    accepted.add(key)
        prior_fingerprints.extend(fingerprints)
        result[name] = accepted
    return result


def verify_role(folder, role, photos, partitions, accepted, train_stats, codes, lock):
    report = read(folder / f"{role}_metrics.json")
    assert report["photos"] == len(partitions[role])
    assert report["located"] == len(accepted[role])
    training_totals, dish_medians, support = train_stats
    errors = defaultdict(list)
    expected_pairs = {(key, part["food_id"]) for key in accepted[role] for part in photos[key]["portions"]}
    assert len(expected_pairs) == report["measured_portions"]
    actual = {(key, part["food_id"]): part["grams"] for key in accepted[role] for part in photos[key]["portions"]}
    seen, totals, coverage = set(), {}, defaultdict(list)
    with (folder / f"{role}_predictions.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key, code = row["photo"], int(row["food_id"])
            pair = (key, code)
            assert pair not in seen and pair in expected_pairs
            seen.add(pair)
            group, grams = photos[key]["patient_group"], float(row["actual_grams"])
            assert actual[pair] == grams and row["anonymous_group"] == group
            assert float(row["actual_total"]) == photos[key]["grams"]
            total_row = tuple(float(row[k]) for k in ("estimated_total", "existing_total", "online_model_total"))
            if key in totals:
                assert totals[key] == total_row
            totals[key] = total_row
            eligible = support[code]
            selected = lock["selected_dishes"][codes.index(code)]
            assert (row["supported"] == "True") == eligible
            assert (row["dev_selected"] == "True") == selected
            prediction = float(row["estimated_grams"])
            for name, use in (("all", eligible), ("selected", selected)):
                if not use:
                    continue
                close(dish_medians[code], float(row["training_dish_median"]))
                errors[name].append((group, grams, prediction))
                errors[name+"_median"].append((group, grams, dish_medians[code]))
                if role == "held_out":
                    radius = lock["portion_radius"][codes.index(code)]
                    close(radius, float(row["dish_error_radius"]))
                    coverage[name].append(abs(prediction-grams) <= radius)
    assert seen == expected_pairs and set(totals) == accepted[role]
    for key, (new, old, public) in totals.items():
        gt, group = photos[key]["grams"], photos[key]["patient_group"]
        for name, value in (("total", new), ("median", training_totals), ("deployed", old), ("public", public)):
            errors[name].append((group, gt, value))
        coverage["total"].append(abs(gt-new) <= lock["total_radius"])
    check_error(errors["total"], report["total"])
    for name in ("median", "deployed", "public"):
        check_error(errors[name], report["total_baselines"][name])
    for name, values in (("all", report), ("selected", report["selected_portions"])):
        check_error(errors[name], values["portion"])
        check_error(errors[name+"_median"], values["median_portion"])
        if role == "held_out" and coverage[name]:
            tag = "all_supported" if name == "all" else "selected"
            close(mean(coverage[name]), report["band_"+tag]["coverage"])
    if role == "held_out":
        close(mean(coverage["total"]), report["empirical_total_band"]["coverage"])
    names_seen, hits, top_one = set(), defaultdict(int), defaultdict(int)
    with (folder / f"{role}_names.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["photo"]
            assert key not in names_seen and key in totals
            names_seen.add(key)
            for column in ("predicted", "frequency", "zero_shot"):
                guesses = list(map(int, row[column].split()))
                assert len(set(guesses)) == len(guesses) == 3 and set(guesses) <= set(codes)
                hits[column] += sum((key, g) in seen for g in guesses)
                top_one[column] += (key, guesses[0]) in seen
    assert names_seen == set(totals)
    for column, metric in (("predicted","presence"), ("frequency","frequency_presence"), ("zero_shot","zero_shot")):
        assert report[metric]["hits"] == hits[column]
        close(hits[column] / len(seen), report[metric]["recall3"])
        close(top_one[column] / len(names_seen), report[metric]["top1_present"])
    return {"photos": len(totals), "portions": len(seen), "participants": report["total"]["patients"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", action="store_true", help="Recalculate the deployment candidate chosen on development")
    args = parser.parse_args()
    folder = STUDY.parent / "depth" if args.depth else STUDY
    photos = {r["id"]: r for r in read(DATA / "photos.json")}
    codes = [r["id"] for r in read(DATA / "menu.json")]
    partitions = read(STUDY / "splits.json")
    accepted = audit_split(photos, partitions)
    training = [photos[k] for k in accepted["train"]]
    train_mass, train_groups = defaultdict(list), defaultdict(set)
    for row in training:
        for part in row["portions"]:
            code = part["food_id"]
            train_mass[code].append(part["grams"])
            train_groups[code].add(row["patient_group"])
    stats = (median(r["grams"] for r in training),
             {k: median(v) for k, v in train_mass.items()},
             {k: len(train_mass[k]) >= 10 and len(train_groups[k]) >= 3 for k in codes})
    lock = read(folder / "locked.json")
    assert digest(STUDY / "splits.json") == read(STUDY / "locked.json")["split_sha256"]
    if args.depth:
        assert digest(STUDY / "locked.json") == lock["primary_lock"]
    reports = {r: verify_role(folder, r, photos, partitions, accepted, stats, codes, lock) for r in ("development", "held_out")}
    sources = [folder / "locked.json", STUDY / "selected.json", DATA / "photos.json", DATA / "menu.json"]
    availability = STUDY / "source_availability.json"
    if availability.is_file():
        source = read(availability)
        missing = set(source["unavailable_photo_ids"])
        assert source["source_sha256"] == digest(DATA / "photos.json")
        assert missing <= photos.keys() and source["available"] + len(missing) == len(photos)
        dedup = read(STUDY / "split_audit.json")["excluded"]
        for role, ids in partitions.items():
            assert not missing.intersection(ids)
            assert len(ids) + dedup.get(role, 0) == source["role_counts"][role]
        sources.append(availability)
    if args.depth:
        sources.extend(folder / name for name in ("decision.json", "corrections.json", "protocol.json"))
    for role in reports:
        sources.extend(folder / (role + suffix) for suffix in ("_metrics.json", "_names.csv", "_predictions.csv"))
    verification = {"passed": True, "roles": reports, "source_sha256": {p.name: digest(p) for p in sources}}
    with (folder / "independent_verification.json").open("x") as file:
        json.dump(verification, file, indent=2)
        file.write("\n")
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
