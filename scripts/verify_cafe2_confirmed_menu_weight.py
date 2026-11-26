"""Rebuild training selection and external scale/portion comparisons from official source rows."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/nutrition5k_confirmed_menu_net_weight_v1"
TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k"
EXTERNAL = ROOT / "runs/nutrition5k_cafe2_external_v1"
DIET = ROOT / "data/raw/nutrition5k/metadata"


def parse(file):
    return json.loads(file.read_text())


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def exact(actual, expected):
    if isinstance(expected, (int, float)):
        assert math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-9), (actual,expected)
    else:
        assert actual == expected, (actual, expected)


def read_official(cafe, ids):
    with (DIET / "ingredients_metadata.csv").open(newline="") as f:
        by_id = {int(v["id"]): (v["ingr"].strip().casefold(), float(v["cal/g"])) for v in csv.DictReader(f)}
    result = {}
    with (DIET / f"dish_metadata_cafe{cafe}.csv").open(newline="") as f:
        for r in csv.reader(f):
            if r[0] not in ids:
                continue
            assert r[0] not in result
            gram, density = defaultdict(float), {}
            for start in range(6, len(r), 7):
                g = float(r[start+2])
                assert math.isfinite(g) and g >= 0
                if g == 0:
                    continue
                name, d = by_id[int(r[start].strip().split("_")[-1])]
                assert r[start+1].strip().casefold() in ("", name)
                gram[name] += g
                if name in density:
                    exact(density[name], d)
                density[name] = d
            result[r[0]] = (dict(gram), density, float(r[2]), float(r[1]))
    assert set(result) == ids
    return result


def check_folds():
    tr = {r["photo"]: r for r in parse(TRAIN/"train.json")}
    raw = read_official(1, set(tr))
    historical = parse(TRAIN/"protocol.json")
    selection = parse(RUN/"selection.json")
    all_rows = set()
    scores = defaultdict(lambda: defaultdict(list))
    fold_sizes = []
    rare = 0
    for k, groups in enumerate(historical["folds"]):
        path = RUN / f"fold_{k}.json"
        exact(sha(path), selection["folds_sha256"][k])
        fold = parse(path)
        held = {p for p,r in tr.items() if r["validation_group"] in groups}
        fitted = set(tr) - held
        assert set(fold["fit_photos"]) == fitted
        assert {r["photo"] for r in fold["records"]} == held
        assert not ({tr[p]["group"] for p in held} & {tr[p]["group"] for p in fitted})
        assert not (held & all_rows)
        all_rows.update(held)
        training = defaultdict(list)
        for p in fitted:
            grams = raw[p][0]
            assert grams == tr[p]["grams"]
            for n,g in grams.items():
                training[n].append(g)
        overall = median(g for v in training.values() for g in v)
        exact(overall, fold["generic_g"])
        medians = {n: median(v) for n,v in training.items()}
        for row in fold["records"]:
            grams = raw[row["photo"]][0]
            assert row["menu"] == sorted(grams)
            exact(row["group"], tr[row["photo"]]["group"])
            exact(row["supported"], [n in medians for n in row["menu"]])
            for i,(n,g) in enumerate(sorted(grams.items())):
                exact(g,row["grams"][i])
                exact(row["estimates"]["raw_median"][i], medians.get(n,overall))
                rgb = row["estimates"]["raw_rgb"][i]
                if n not in medians:
                    exact(rgb,overall)
                    rare += 1
                exact(row["estimates"]["raw_blend"][i], math.sqrt(rgb * row["estimates"]["raw_median"][i]))
                for m, v in row["estimates"].items():
                    scores[m][row["group"]].append(abs(v[i]-g))
            for base in ("median","rgb","blend"):
                exact(sum(row["estimates"]["scale_total_"+base]),sum(grams.values()))
        fold_sizes.append(len(held))
    assert all_rows == set(tr)
    for m,v in scores.items():
        micro = mean(d for g in v.values() for d in g)
        balanced = mean(mean(g) for g in v.values())
        for key, number in (("item_mae_g",micro),("session_equal_mae_g",balanced),("score",(micro+balanced)/2)):
            exact(number,selection["training"][m][key])
    for c,b in selection["chosen"].items():
        assert min((m for m in scores if m.startswith(c+"_")), key=lambda m: (
            selection["training"][m]["score"],selection["training"][m]["session_equal_mae_g"],m)) == b
    return {"photos":len(all_rows),"folds":fold_sizes,"actual_training_sessions":len(set(r["group"] for r in tr.values())),
            "held_items_not_seen_in_fitting_fold":rare,"oof_items":sum(len(d[0]) for d in raw.values())}


def check_external():
    pr = parse(RUN/"predictions.json")
    lock = parse(RUN/"prediction_lock.json")
    exact(sha(RUN/"predictions.json"),lock["predictions_sha256"])
    scores = parse(RUN/"metrics.json")
    actual = read_official(2, {r["photo"] for r in pr})
    origin = {r["photo"]:r for r in parse(EXTERNAL/"photos.json")}
    comp = {r["photo"]:r for r in parse(RUN/"scored_plates.json")}
    rows = {(r["photo"],r["name"]):r for r in parse(RUN/"scored_items.json")}
    totals = {r["photo"]:r["results"]["ingredient_sum_15"]["grams"] for r in parse(ROOT/"runs/cafe1_sourced_meal_energy_v1/cafe2.json")}
    choices = scores["selection"]
    selected = set(choices.values()) | {"raw_rgb","weigh_one","scale_total_median","raw_median"}
    rng = np.random.default_rng(20261126)
    ix = rng.integers(0,48,size=(10_000,48))
    by_plate = defaultdict(list)
    win = Counter()
    remaining = defaultdict(list)
    for r in pr:
        p = r["photo"]
        gram, density, published_g, published_kcal = actual[p]
        names = sorted(gram)
        assert names == r["menu"] and sha(ROOT/origin[p]["path"]) == r["image_sha256"]
        exact(r["net_g"],sum(gram.values()))
        exact(r["rgb_total_g"],totals[p])
        ask = r["one_question"]
        largest = min(names,key=lambda n:(-gram[n],n))
        win["asked_is_actual_heaviest"] += ask == largest
        win["asked_oo_vocabulary"] += not rows[(p,ask)]["train_supported"]
        for m in scores["methods"]:
            new = dict(zip(names,r["estimates"].get(m,r["estimates"][choices["raw"]]),strict=True))
            if m == "weigh_one":
                new[ask] = gram[ask]
            elif m.startswith(("scale_total_","photo_total_")):
                raw_base = dict(zip(names,r["estimates"]["raw_"+m.rsplit("_",1)[-1]],strict=True))
                supplied = sum(gram.values()) if m.startswith("scale_total_") else totals[p]
                for n in names:
                    exact(raw_base[n] / sum(raw_base.values()) * supplied,new[n])
            for n in names:
                entry = rows[(p,n)]
                exact(entry["grams"],gram[n]);exact(entry["kcal_per_g"],density[n]);exact(new[n],entry["methods_g"][m])
                if n != ask and m in selected:
                    remaining[m].append(abs(new[n]-gram[n]))
            below = set(n for n in names if not rows[(p,n)]["train_supported"])
            ranks = sorted(names,key=lambda n:(-gram[n],n))
            groups = {"item_g":names,"top1_g":ranks[:1],"top3_g":ranks[:3],"at_least_50g":[n for n in names if gram[n]>=50],
                      "supported_g":[n for n in names if n not in below],"unsupported_g":sorted(below),
                      "complete_supported_g":names if not below else []}
            for grp, ns in groups.items():
                ds = [new[n]-gram[n] for n in ns]
                by_plate[(m,grp)].append(ds)
                prefix = grp[:-2] if grp.endswith("_g") else grp
                by_plate[(m,prefix+"_kcal")].append([v*density[n] for n,v in zip(ns,ds,strict=True)])
            kcal = sum(new[n]*density[n] for n in names)
            real = sum(gram[n]*density[n] for n in names)
            exact(comp[p]["meal_kcal_estimates"][m],kcal)
            for label, ds in (("meal_kcal",[kcal-real]),("meal_g",[sum(new.values())-sum(gram.values())]),
                             ("supported_meal_kcal",[] if below else [kcal-real]),
                             ("unsupported_meal_kcal",[kcal-real] if below else []),
                             ("vs_published_positive_meal_kcal",[kcal-published_kcal] if published_kcal>0 else [])):
                by_plate[(m,label)].append(ds)
        exact(comp[p]["published_g"],published_g)
        exact(comp[p]["published_kcal"],published_kcal)
    summaries = 0
    for (m,key), batches in by_plate.items():
        d = [v for b in batches for v in b]
        spec = scores["methods"][m][key]
        for k,v in (("n",len(d)),("mae",mean(map(abs,d)) if d else None),("median_absolute",median(map(abs,d)) if d else None),
                    ("bias",mean(d) if d else None)):
            exact(spec[k],v)
        summaries += 1
    checks = 0
    for label, numbers in scores["paired_differences"].items():
        a,b = label.split("__minus__")
        for k,expected in numbers.items():
            ar,br = by_plate[(a,k)],by_plate[(b,k)]
            counts = np.asarray(list(map(len,ar)))
            sums = np.asarray([sum(map(abs,x))-sum(map(abs,y)) for x,y in zip(ar,br,strict=True)])
            denom = counts[ix].sum(1)
            ok = denom>0
            assert expected["draws_with_data"]==int(ok.sum())
            if ok.any():
                ci = np.percentile(sums[ix].sum(1)[ok]/denom[ok],[2.5,97.5])
                np.testing.assert_allclose(expected["ci95"],ci,atol=1e-8,rtol=1e-9)
                exact(expected["mae_difference"],sums.sum()/counts.sum())
            checks += 1
    return {"photos":len(actual),"ingredient_observations":len(rows),"raw_rgb_sha_checks":len(origin),
            "verified_method_outcome_summaries":summaries,"paired_cluster_intervals":checks,
            "one_item_selection":dict(win),"unweighed_remaining_item_count":len(remaining["weigh_one"]),
            "unweighed_remaining_item_mae_g_on_same_set":{m:mean(v) for m,v in remaining.items()}}


if __name__ == "__main__":
    result = {"training":check_folds(),"external":check_external(),
              "protocol_sha256":sha(RUN/"protocol.json"),"metrics_sha256":sha(RUN/"metrics.json"),
              "verifier_sha256":sha(Path(__file__))}
    with (RUN/"verification.json").open("x") as out:
        json.dump(result,out,indent=2);out.write("\n")
    print(json.dumps(result,ensure_ascii=False))
