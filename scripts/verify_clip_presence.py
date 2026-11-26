"""Recheck presence labels, calibration thresholds and paired responses from original Café 1 records."""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from math import floor
from pathlib import Path

import numpy as np

from prepare_clip_named_portions import ROOT, TRAIN, digest, read, write
from prepare_clip_presence import OUT


def original_inventories(rows):
    raw = ROOT / "data/raw/nutrition5k"
    train_ids = set((raw / "dish_ids/splits/rgb_train_ids.txt").read_text().split())
    by_photo = {r["photo"]: r for r in rows}
    assert set(by_photo) <= train_ids
    entries = {}
    times = []
    with (raw / "metadata/dish_metadata_cafe1.csv").open(newline="") as handle:
        for row in csv.reader(handle):
            photo = row[0]
            times.append(int(photo.split("_")[1]))
            if photo not in by_photo:
                continue
            assert photo not in entries and (len(row) - 6) % 7 == 0
            parts = [(row[i].strip(), row[i+1].strip().casefold(), float(row[i+2])) for i in range(6,len(row),7)]
            totals = defaultdict(float)
            for _, name, grams in parts:
                if grams > 0:
                    totals[name] += grams
            assert totals == by_photo[photo]["grams"]
            entries[photo] = parts
    assert set(entries) == set(by_photo)
    return by_photo, entries, sorted(times)


def verify_pairs(pairs, by_photo, source, times):
    images = set()
    for pair in pairs:
        a, b, name = pair["before"], pair["after"], pair["ingredient"]
        ta, tb = int(a.split("_")[1]), int(b.split("_")[1])
        assert 0 < tb-ta == pair["seconds"] <= 120
        assert times[bisect_left(times,ta)+1] == tb
        assert all(previous[1] != name for previous in source[a])
        assert source[b][:-1] == source[a] and source[b][-1][1] == name and source[b][-1][2] > 0
        assert by_photo[a]["group"] == by_photo[b]["group"] == pair["group"]
        assert by_photo[a]["image_sha256"] != by_photo[b]["image_sha256"]
        images.update((a,b))
    for photo in sorted(images):
        row = by_photo[photo]
        assert digest(ROOT / row["path"]) == row["image_sha256"]
    return len(images)


def positive_positions(photo_indices, name_ids, rows, names, source):
    index = {names[i]: col for col, i in enumerate(name_ids)}
    positions = []
    for matrix_row, photo_index in enumerate(photo_indices):
        present = {name for _, name, g in source[rows[photo_index]["photo"]] if g > 0}
        positions.extend((matrix_row,index[n]) for n in present if n in index)
    return tuple(np.array(positions).T)


def verify():
    spec = read(OUT / "protocol.json")
    rows = read(TRAIN / "train.json")
    by_photo, source, times = original_inventories(rows)
    pairs = read(OUT / "addition_pairs.json")["pairs"]
    images = verify_pairs(pairs, by_photo, source, times)
    sealed = read(OUT / "predictions_lock.json")
    fit_lock = read(OUT / "fit_lock.json")
    assert sealed["fit_lock"] == digest(OUT/"fit_lock.json")
    assert fit_lock["algorithm"] == digest(Path(__file__).with_name("study_clip_presence.py"))
    assert fit_lock["additions"] == digest(OUT/"addition_pairs.json")
    assert fit_lock["blind_review_prior_to_scoring"] == digest(OUT/"blind_review/observations.json")
    results = read(OUT/"results.json")
    assert results["predictions_lock"] == digest(OUT/"predictions_lock.json")
    counts = Counter()
    pair_counts = Counter()
    threshold_checks = endpoint_checks = 0
    names = spec["names"]
    pair_output = {mode:{p["id"]:p for p in read(OUT/(mode+"_addition_predictions.json"))}
                   for mode in ("ordinary","unseen")}
    for tag, expected_digest in sealed["fold_hashes"].items():
        mode = "ordinary" if tag.endswith("_ordinary") else "unseen"
        notes = read(OUT/(tag+".json"))
        assert digest(OUT/(tag+".json")) == expected_digest and digest(OUT/(tag+".npz")) == notes["matrix_sha256"]
        with np.load(OUT/(tag+".npz"), allow_pickle=False) as matrices:
            partitions = [{rows[i]["validation_group"] for i in ids} for ids in
                          (notes["fit_photos"], matrices["cal"], matrices["test"])]
            assert sum(map(len,partitions)) == len(set.union(*partitions)) == 59
            if mode == "unseen":
                vocab = [set(notes["fit_names"]),{names[i] for i in matrices["cal_names"]},
                         {names[i] for i in matrices["test_names"]}]
                assert sum(map(len,vocab)) == len(set.union(*vocab))
            cal = positive_positions(matrices["cal"], matrices["cal_names"], rows, names, source)
            test = positive_positions(matrices["test"], matrices["test_names"], rows, names, source)
            index = {rows[i]["photo"]:j for j,i in enumerate(matrices["test"])}
            name_index = {names[i]:j for j,i in enumerate(matrices["test_names"])}
            for retention, methods in notes["thresholds"].items():
                for method, threshold in methods.items():
                    scores = sorted(matrices["cal_"+method][cal].tolist())
                    assert scores[floor((len(scores)-1)*(1-float(retention)))] == threshold
                    threshold_checks += 1
                    predictions = matrices[method]
                    counts[mode,retention,method] += np.count_nonzero(predictions[test] < threshold)
                    for p in pairs:
                        if p["before"] not in index or p["ingredient"] not in name_index:
                            continue
                        output = pair_output[mode][p["id"]]
                        rejected = []
                        for side in ("before","after"):
                            score = float(predictions[index[p[side]],name_index[p["ingredient"]]])
                            reject = score < threshold
                            assert score == output[side]["score"][method]
                            assert reject == output[side]["decline"][retention][method]
                            rejected.append(reject)
                            endpoint_checks += 1
                        pair_counts[mode,retention,method] += int(rejected[0] and not rejected[1])
    for (mode,retention,method), count in counts.items():
        report = results["modes"][mode]
        assert count == report["results"][retention][method]["declined_present"]
        assert pair_counts[mode,retention,method] == report["same_plate_addition_pairs"][method]["thresholds"][retention]["both_ends_correct"]
    value = {"original_source":"Café 1 dish_metadata_cafe1.csv, complete inventories including raw zero-mass entries",
             "official_train_photos":len(rows),"source_weighted_presence_queries":sum(len(set(r["grams"]) & set(names)) for r in rows),
             "paired_original_rows":len(pairs),"paired_image_files_hashed":images,
             "pair_sessions":len({p["group"] for p in pairs}),"pair_components":len({p["component"] for p in pairs}),
             "all_pairs_directly_adjacent_in_unfiltered_raw_cafe1":True,
             "raw_exact_prefix_including_name_id_and_weight":True,"earlier_name_never_listed_including_zero":True,
             "independent_calibration_order_statistics":threshold_checks,"paired_endpoint_score_and_decision_checks":endpoint_checks,
             "checked_modes":2,"fit_files":len(sealed["fold_hashes"]),"counts_match_all_methods_and_thresholds":True,
             "protocol":digest(OUT/"protocol.json"),"results":digest(OUT/"results.json")}
    write(OUT / "verification.json", value)
    print(value)


if __name__ == "__main__":
    verify()
