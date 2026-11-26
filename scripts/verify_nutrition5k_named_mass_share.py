"""Independently verify official source rows, split isolation, model choice and locked replay scores."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/nutrition5k_named_mass_share_v1"
SRC = ROOT / "runs/named_rgb_grams_v1/nutrition5k"
DATA = ROOT / "data/raw/nutrition5k"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def id_index(rows, key):
    mapping = {r[key]: r for r in rows}
    assert len(mapping) == len(rows)
    return mapping


def session_ids(ids):
    result = {}
    before = None
    for photo in sorted(ids, key=lambda p: int(p.split("_")[1])):
        timestamp = int(photo.split("_")[1])
        if before is None or timestamp - before > 3600:
            first = photo
        result[photo] = "capture_session_" + first
        before = timestamp
    return result


def image_bits(row):
    path = ROOT / row["path"]
    assert digest(path) == row["image_sha256"]
    with Image.open(path) as image:
        g = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits((g[:, :-1] > g[:, 1:]).ravel(), bitorder="little")
    return int.from_bytes(bytes(bits), byteorder="little")


def check_folds(train, photos, spec):
    official = {s: set((DATA / f"dish_ids/splits/rgb_{s}_ids.txt").read_text().split()) for s in ("train", "test")}
    assert official["train"].isdisjoint(official["test"])
    assert {r["photo"] for r in train} <= official["train"] and {r["photo"] for r in photos} <= official["test"]
    current = session_ids(official["train"] | official["test"])
    assert all(current[r["photo"]] == r["group"] for r in train + photos)
    assert len(id_index(train + photos, "photo")) == len(train) + len(photos)
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in photos)
    assert {r["image_sha256"] for r in train}.isdisjoint(r["image_sha256"] for r in photos)
    fit_bits, held_bits = ([image_bits(r) for r in rows] for rows in (train, photos))
    minimum_distance = min((a ^ b).bit_count() for a in fit_bits for b in held_bits)
    assert minimum_distance > 5

    # Rebuild connected components from all within-training cross-session dHash pairs.
    components = {r["group"]: r["group"] for r in train}
    def find(group):
        while group != components[group]:
            group = components[group]
        return group
    for i, j in combinations(range(len(train)), 2):
        gi, gj = train[i]["group"], train[j]["group"]
        if gi != gj and (fit_bits[i] ^ fit_bits[j]).bit_count() <= 5:
            a, b = sorted((find(gi), find(gj)))
            components[b] = a
    assert all(find(r["group"]) == r["validation_group"] for r in train)
    blocks = Counter(find(r["group"]) for r in train)
    fold_records, sizes, seen = [], [], set()
    for k, validation in enumerate(spec["folds"]):
        fold = load(OUT / f"fold_{k}.json")
        assert seen.isdisjoint(validation)
        seen.update(validation)
        inside = {i for i, r in enumerate(train) if r["validation_group"] not in validation}
        outside = set(range(len(train))) - inside
        assert len(inside) == fold["fit_n"] and len(outside) == fold["held_n"]
        gs = {train[i]["group"] for i in inside}
        hs = {train[i]["group"] for i in outside}
        assert gs == set(fold["fit_sessions"]) and hs == set(fold["held_sessions"]) and gs.isdisjoint(hs)
        expect = {(i, name, rank) for i in outside if len(values := train[i]["grams"]) >= 3
                  for rank, name in enumerate(sorted(values, key=lambda n: (-values[n], n))[:3], 1)}
        actual = {(r["idx"], r["name"], r["rank"]) for r in fold["records"]}
        assert actual == expect and len(actual) == len(fold["records"])
        for r in fold["records"]:
            source = train[r["idx"]]
            assert source["group"] == r["group"] and source["grams"][r["name"]] == r["grams"]
        fold_records.extend(fold["records"])
        sizes.append({"fit_photos": len(inside), "held_photos": len(outside), "held_sessions": len(hs),
                      "fit_sessions": len(gs), "held_ranked_targets": len(actual)})
    assert seen == set(blocks)
    return fold_records, {"verified_original_rgb_hashes": len(train) + len(photos),
            "verified_official_train_photos": len(train), "verified_official_test_photos": len(photos),
            "train_sessions": len(components), "test_sessions": len({r["group"] for r in photos}),
            "train_test_session_overlap": 0, "train_test_duplicate_sha256": 0,
            "cross_role_dhash_pairs": len(train)*len(photos), "min_cross_role_dhash_distance": minimum_distance,
            "train_session_components": len(blocks), "largest_linked_training_component_photos": max(blocks.values()), "folds": sizes}


def verify_gold(train, answers):
    expected = {r["photo"] for r in train} | {a["photo"] for a in answers.values()}
    rows = {}
    for path in sorted((DATA / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as f:
            for line, text in enumerate(f, start=1):
                identifier = text.partition(",")[0]
                if identifier in expected:
                    assert identifier not in rows
                    cols, = csv.reader([text])
                    entries = [(cols[i].strip(), cols[i+1].strip().casefold(), float(cols[i+2]), float(cols[i+3]))
                               for i in range(6, len(cols), 7) if float(cols[i+2]) > 0]
                    rows[identifier] = (str(path.relative_to(ROOT)), line, cols, entries)
    assert set(rows) == expected
    for r in train:
        entries = rows[r["photo"]][3]
        grams = defaultdict(float)
        for _, name, mass, _ in entries:
            grams[name] += mass
        assert grams == r["grams"] and [[e[0], e[2]] for e in entries] == r["components_in_order"]
    for r in answers.values():
        path, line, cols, entries = rows[r["photo"]]
        assert r["label_source_path"] == path and r["label_source_line"] == line
        assert sha256(json.dumps(cols, separators=(",", ":")).encode()).hexdigest() == r["label_row_canonical_sha256"]
        item = sorted(entries, key=lambda e: (-e[2], e[0], e[1]))[r["truth_mass_rank"]-1]
        assert item == (r["ingredient_id"], r["name"].casefold(), r["grams"], r["kcal"])


def check_selection(oof):
    chosen = load(OUT / "selection.json")
    criterion = {}
    for method in chosen["training_oof"]:
        session_mae, overall_mae = {}, {}
        for rank in range(4):
            values = defaultdict(list)
            for r in oof:
                if rank in (0, r["rank"]):
                    values[r["group"]].append(abs(r["values"][method] - r["grams"]))
            session_mae[rank] = float(np.mean([np.mean(x) for x in values.values()]))
            overall_mae[rank] = float(np.mean([e for v in values.values() for e in v]))
            frozen = chosen["training_oof"][method]["rank"][str(rank)]
            np.testing.assert_allclose([frozen["session_mae"], frozen["mae"]], [session_mae[rank], overall_mae[rank]], rtol=0, atol=1e-10)
        criterion[method] = ((session_mae[0] + session_mae[1])/2, overall_mae[0], method)
    winner = min(criterion, key=criterion.get)
    assert winner == chosen["best"] == "direct_30"
    assert chosen["fold_sha256"] == [digest(OUT / f"fold_{k}.json") for k in range(4)]
    return winner


def check_scores(answers):
    cases = id_index(load(OUT / "predictions.json"), "query_id")
    scored = id_index(load(OUT / "scored.json"), "query_id")
    pool = id_index(load(SRC / "fitting/predictions.json"), "query_id")
    r1_path = ROOT / "runs/food_r1_official_mlx_bf16_v1/predictions.jsonl"
    r1 = id_index([r for line in r1_path.read_text().splitlines() if (r := json.loads(line))["query_id"] in cases], "query_id")
    assert set(cases) == set(answers) == set(scored) == set(r1) == set(pool)
    groups = defaultdict(list)
    for key, case in cases.items():
        item, old = answers[key], pool[key]["values"]
        row = scored[key]
        assert (row["photo"], row["name"], row["rank"], row["grams"], row["kcal_per_g"], row["group"]) == (
            item["photo"], item["name"].casefold(), item["truth_mass_rank"], item["grams"], item["kcal"]/item["grams"], case["group"])
        predicted = {"candidate":case["grams_prediction"], "pool_24":old["pool_24"], "food_r1":r1[key]["grams"],
                     "name_median":old["name_median"], "weighted_name_prior":case["weighted_name_prior"]}
        assert all(row[k] == v for k, v in predicted.items())
        groups[case["group"]].append(row)
    ordered = [sorted(groups[k], key=lambda v: v["rank"]) for k in sorted(groups)]
    assert len(ordered) == 30 and all([r["rank"] for r in g] == [1,2,3] for g in ordered)
    result = load(OUT / "result.json")
    assert result["scored_sha256"] == digest(OUT / "scored.json") and result["food_r1_sha256"] == digest(r1_path)
    rng = np.random.default_rng(261127)
    session_draws = rng.integers(0, len(ordered), (10000,len(ordered)))
    for rank in range(4):
        batches = [[r for r in group if rank in (0,r["rank"])] for group in ordered]
        report = result["ranked"][str(rank)]
        absolute = {}
        kcal = np.array([[r["kcal_per_g"] for r in b] for b in batches])
        for method, stats in report["metrics"].items():
            errors = np.array([[r[method]-r["grams"] for r in b] for b in batches])
            absolute[method] = np.abs(errors)
            for metric, value in {"mae_g":abs(errors).mean(), "bias_g":errors.mean(), "p90_absolute_error_g":np.quantile(abs(errors),.9),
                                  "grams_induced_mae_kcal":(abs(errors)*kcal).mean()}.items():
                np.testing.assert_allclose(value, stats[metric], rtol=0, atol=1e-10)
        for control, stats in report["paired_session_bootstrap"].items():
            per_session = (absolute["candidate"] - absolute[control]).mean(axis=1)
            np.testing.assert_allclose(per_session.mean(), stats["candidate_minus_control_mae_g"], rtol=0, atol=1e-10)
            quantiles = np.percentile(per_session[session_draws].mean(axis=1), [2.5,97.5])
            np.testing.assert_allclose(quantiles, stats["ci95_g"], rtol=0, atol=1e-10)
    return {"weighed_targets_verified_against_official_rows": len(cases), "methods": len(absolute),
            "rank_reports_verified": 4, "paired_intervals_reproduced": 16, "bootstrap_session_draws": len(session_draws)}


def main():
    proto, spec = load(OUT / "protocol.json"), load(SRC / "protocol.json")
    for prereqs in (proto["inputs_sha256"], spec["source_sha256"]):
        assert all(digest(ROOT / p) == d for p, d in prereqs.items())
    pred_lock = load(OUT / "prediction_lock.json")
    assert pred_lock["selection_sha256"] == digest(OUT / "selection.json") and pred_lock["predictions_sha256"] == digest(OUT / "predictions.json")
    answers_path = ROOT / "runs/food_r1_referred_ingredients_v1/nutrition5k_answers.json"
    assert digest(answers_path) == load(OUT / "result.json")["answer_sha256"]
    train, query = load(SRC / "train.json"), load(SRC / "query.json")
    answers = load(answers_path)
    oof, isolation = check_folds(train, query["photos"], spec)
    verify_gold(train, answers)
    report = {"verified":True, "isolation":isolation, "source_train_label_rows_verified":len(train),
              "selected_from_training_oof":check_selection(oof), "historical_same_photo_benchmark":check_scores(answers),
              "source_and_scoring_locks_verified":True, "verification_code_sha256":digest(Path(__file__))}
    report_path = OUT / "verification.json"
    if report_path.exists():
        assert report == load(report_path)
    else:
        with report_path.open("x") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
