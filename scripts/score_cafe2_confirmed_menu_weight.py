"""Score locked confirmed-menu outputs, preserving all proportions, conditions and capture groups."""
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from study_cafe2_confirmed_menu_weight import CAFE, OUT, ROOT, check, digest, now, read, write_new
from score_cafe2_automatic_portions import check_source
from compare_cafe2_automatic_portions import normalized


def stats(diffs):
    vals = list(diffs)
    return {"n": len(vals), "mae": mean(map(abs, vals)) if vals else None,
            "median_absolute": median(map(abs, vals)) if vals else None, "bias": mean(vals) if vals else None}


def cluster_difference(records, key, first, second, weights):
    sums, counts = [], []
    for r in records:
        a, b = r["errors"][first][key], r["errors"][second][key]
        if len(a) != len(b):
            raise ValueError("Unpaired labels")
        counts.append(len(a))
        sums.append(sum(map(abs, a))-sum(map(abs, b)))
    drawn_counts = weights @ np.asarray(counts)
    ok = drawn_counts > 0
    total = sum(counts)
    if total == 0:
        return {"items": 0, "mae_difference": None, "ci95": None, "draws_with_data": 0}
    drawn = (weights @ np.asarray(sums))[ok] / drawn_counts[ok]
    return {"items": total, "mae_difference": sum(sums)/total, "ci95": np.quantile(drawn, [.025, .975]).tolist(),
            "draws_with_data": int(ok.sum())}


def row_errors(row, methods, grams, density, published):
    names = row["menu"]
    ranked = sorted(range(len(names)), key=lambda i: (-grams[i], names[i]))
    cuts = {
        "item_g": list(range(len(grams))), "top1_g": ranked[:1], "top3_g": ranked[:3],
        "at_least_50g": [i for i, g in enumerate(grams) if g >= 50],
        "supported_g": [i for i, ok in enumerate(row["supported"]) if ok],
        "unsupported_g": [i for i, ok in enumerate(row["supported"]) if not ok],
        "complete_supported_g": list(range(len(grams))) if all(row["supported"]) else [],
    }
    meal_reference = sum(g*k for g, k in zip(grams, density, strict=True))
    z = {}
    for method, pred in methods.items():
        residual = [p-g for p, g in zip(pred, grams, strict=True)]
        energy_residual = [g*k for g, k in zip(residual, density, strict=True)]
        meal_error = sum(energy_residual)
        meal_estimate = meal_reference + meal_error
        result = {}
        for cut, indices in cuts.items():
            result[cut] = [residual[i] for i in indices]
            prefix = cut[:-2] if cut.endswith("_g") else cut
            result[prefix+"_kcal"] = [energy_residual[i] for i in indices]
        result.update({"meal_kcal": [meal_error], "meal_g": [sum(residual)],
                       "supported_meal_kcal": [meal_error] if all(row["supported"]) else [],
                       "unsupported_meal_kcal": [meal_error] if not all(row["supported"]) else [],
                       "vs_published_positive_meal_kcal": [meal_estimate - published] if published > 0 else []})
        z[method] = result
    return z


def main():
    lock = read(OUT/"prediction_lock.json")
    for key, f in (("predictions_sha256", "predictions.json"), ("selection_sha256", "selection.json"),
                   ("protocol_sha256", "protocol.json"), ("user_inputs_sha256", "user_inputs.json")):
        check(OUT/f, lock[key])
    pred = read(OUT/"predictions.json")
    selection = read(OUT/"selection.json")["chosen"]
    # Official source validation is deliberately after the frozen forecast and preselected one-item question.
    key_file = CAFE/"answer_key/full_menus.json"
    check(key_file, read(CAFE/"full_menu_lock.json")["full_menu_key_sha256"])
    truth, _ = check_source(read(key_file))
    source = ROOT / "data/raw/nutrition5k/metadata/dish_metadata_cafe2.csv"
    selected_ids = {r["photo"] for r in pred}
    with source.open(newline="") as f:
        declared = {r[0]: (float(r[1]), float(r[2])) for r in csv.reader(f) if r[0] in selected_ids}
    if selected_ids != set(truth) or len(pred) != 48 or len({r["group"] for r in pred}) != len(pred):
        raise ValueError("Lost eligible sessions")
    plates, references, items = [], [], []
    unsupported = Counter()
    for r in pred:
        names = r["menu"]
        verified = truth[r["photo"]]
        if len(names) != len(verified) or {normalized(n) for n in names} != set(verified):
            raise ValueError("Input menu differs from source")
        source_items = {n: verified[normalized(n)] for n in names}
        grams = [source_items[k][0] for k in names]
        density = [source_items[k][1] for k in names]
        if not math.isclose(r["net_g"], sum(grams), abs_tol=1e-8):
            raise ValueError("Input whole net grams differs from source mass sum")
        methods = dict(r["estimates"])
        one_name = r["one_question"]
        one = list(methods[selection["raw"]])
        ix = names.index(one_name)
        assert ix == min(range(len(names)), key=lambda i:(-one[i], names[i]))
        one[ix] = grams[ix]
        methods["weigh_one"] = one
        measured = sum(grams)
        kcal = sum(g*d for g, d in zip(grams, density, strict=True))
        declared_kcal, declared_g = declared[r["photo"]]
        errors = row_errors(r, methods, grams, density, declared_kcal)
        plates.append({"photo": r["photo"], "group": r["group"], "errors": errors})
        references.append({"photo": r["photo"], "group": r["group"], "source_items_g": measured,
                           "published_g": declared_g, "source_density_kcal": kcal, "published_kcal": declared_kcal,
                           "items": len(names), "all_names_supported": all(r["supported"]), "ask": one_name,
                           "asked_observed_g": grams[ix], "meal_kcal_estimates": {m: kcal + e["meal_kcal"][0] for m, e in errors.items()}})
        for i, n in enumerate(names):
            if not r["supported"][i]:
                unsupported[n] += 1
            items.append({"photo": r["photo"], "group": r["group"], "name": n, "train_supported":r["supported"][i],
                          "official_id": source_items[n][2], "grams":grams[i], "kcal_per_g":density[i],
                          "source_kcal":grams[i]*density[i], "methods_g":{m:v[i] for m,v in methods.items()}})
    methods = list(plates[0]["errors"])
    outcomes = list(plates[0]["errors"][methods[0]])
    metrics = {m: {k: stats(v for r in plates for v in r["errors"][m][k]) for k in outcomes} for m in methods}
    fixed_rgb = selection["scale_total"].removeprefix("scale_total_")
    comparisons = ((selection["scale_total"], "raw_"+fixed_rgb), (selection["scale_total"], selection["photo_total"]),
                   (selection["scale_total"], selection["raw"]), (selection["photo_total"], selection["raw"]),
                   (selection["scale_total"], "weigh_one"), ("weigh_one", selection["raw"]),
                   ("scale_total_median", "raw_median"), ("scale_total_rgb", "scale_total_median"))
    rng = np.random.default_rng(20261126)
    draws = rng.integers(0, len(plates), (10000,len(plates)))
    weights = np.array([np.bincount(s, minlength=len(plates)) for s in draws])
    ci = {a+"__minus__"+b: {k:cluster_difference(plates, k, a, b, weights) for k in outcomes}
          for a, b in dict.fromkeys(comparisons)}
    gdiff = [r["source_items_g"] - r["published_g"] for r in references]
    kdiff = [r["source_density_kcal"] - r["published_kcal"] for r in references]
    mass_totals = {"ingredient_sum_minus_declared_g": stats(gdiff), "within_0p01g": sum(abs(v)<=.01 for v in gdiff),
                   "within_1g": sum(abs(v)<=1 for v in gdiff), "maximum_abs_g": max(map(abs,gdiff)),
                   "published_mass_zero": sum(r["published_g"]==0 for r in references)}
    energy = {"ingredient_density_minus_declared_all_kcal": stats(kdiff),
              "published_energy_zero": sum(r["published_kcal"]==0 for r in references),
              "positive_and_within_1pct_or_1kcal": sum(r["published_kcal"]>0 and abs(v)<=max(1,.01*r["source_density_kcal"])
                                                       for r,v in zip(references,kdiff,strict=True))}
    example = min(r["photo"] for r in references if r["items"]>=3 and r["all_names_supported"])
    write_new(OUT/"scored_items.json", items)
    write_new(OUT/"scored_plates.json", references)
    write_new(OUT/"metrics.json", {"utc":now(), "methods":metrics, "paired_differences":ci, "plates":len(plates),
              "items":len(items), "supported_plates":sum(r["all_names_supported"] for r in references),
              "unsupported_names":dict(unsupported.most_common()), "mass_reference_check":mass_totals,
              "energy_reference_check":energy, "example_photo":example, "selection":selection,
              "bootstrap":"Paired 10000 draws of 48 one-photo capture sessions with replacement; pooled items on every draw",
              "prediction_lock_sha256":digest(OUT/"prediction_lock.json"), "official_cafe2_sha256":digest(source),
              "items_sha256":digest(OUT/"scored_items.json"),"plates_sha256":digest(OUT/"scored_plates.json"),
              "scoring_sha256":digest(Path(__file__))})
    print("Verified and scored",len(plates),"plates",len(items),"components",selection)


if __name__ == "__main__":
    main()
