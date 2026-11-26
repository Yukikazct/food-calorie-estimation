"""Independent arithmetic replay from the original sources, after the paired forecasts are sealed."""

from collections import Counter, defaultdict
from decimal import Decimal as D
import json
from pathlib import Path

import numpy as np

from confirm_dfood_set_prediction_heldout import OUT, RESAMPLES, SEED, digest, read, utc, write_new
from prepare_chinese_portions import food_table
from score_dfood_set_prediction_heldout import ARMS, frozen_predictions, official_scale


def close(a,b):
    if not np.allclose(a,b,rtol=1e-11,atol=1e-9):
        raise ValueError(f"Saved metrics and independent arithmetic differ: {a!r}, {b!r}")


def raw_pieces(actual,guess,density):
    all_ids = sorted(set(actual) | set(guess))
    diff = {k:D(str(guess.get(k,0))) - actual.get(k,D(0)) for k in all_ids}
    observed = sum(actual.values())
    forecast = sum(D(str(v)) for v in guess.values())
    mass = sum(abs(d) for d in diff.values())
    kcal = sum(abs(v) * density[k] for k,v in diff.items())
    all_kcal = abs(sum(D(str(v))*density[k] for k,v in guess.items()) - sum(v*density[k] for k,v in actual.items()))
    return np.array([len(actual),mass,kcal,all_kcal,abs(forecast-observed),1],dtype=np.float64)


def ratios(t):
    return np.stack((t[...,1]/t[...,0],t[...,2]/t[...,0],t[...,3]/t[...,5],t[...,4]/t[...,5]),axis=-1)


def check():
    rows, predicted = frozen_predictions()
    receipt = read(OUT/"score_lock.json")
    if (receipt["scored_meals_sha256"] != digest(OUT/"scored_meals.json")
            or receipt["metrics_sha256"] != digest(OUT/"metrics.json")
            or receipt["prediction_lock_sha256"] != digest(OUT/"prediction_lock.json")):
        raise ValueError("Cannot verify modified score files")
    truth = official_scale({r["photo"] for r in rows})
    energy = {code:D(str(v["kcal_per_100g"]))/100 for code,v in food_table().items()}
    sub = set(read(OUT/"without_market_ids.json"))
    saved = read(OUT/"metrics.json")
    names = ("inclusive_g","inclusive_kcal","meal_mae_kcal","meal_mae_g")
    proof = {}
    for label in ("primary_98","excluding_prior_market_69"):
        target = saved[label]
        cases = [(r,p) for r,p in zip(rows,predicted,strict=True) if label=="primary_98" or r["photo"] in sub]
        groups = sorted({r["person"] for r,_ in cases})
        draw = np.random.default_rng(SEED).choice(groups,size=(RESAMPLES,len(groups)),replace=True)
        resampled = {}
        common_items = empty = 0
        for r,p in cases:
            left,right = ({c["food_id"]:c["estimated_g"] for c in p[k]} for k in ARMS)
            common_items += len(left.keys() & right.keys())
            if any(left[k] != right[k] for k in left.keys() & right.keys()):
                raise ValueError("Shared retrieval produces different grams for the same food and photograph")
            empty += not p["located"]
        for arm,threshold in zip(ARMS,(.55,.5),strict=True):
            counts = Counter()
            person = defaultdict(list)
            for r,p in cases:
                actual = truth[r["photo"]]
                guess = {item["food_id"]:item["estimated_g"] for item in p[arm]}
                scores = [item["score"] for item in p[arm]]
                if scores != sorted(scores,reverse=True) or any(s < threshold for s in scores) or len(guess) != len(scores):
                    raise ValueError("Threshold, score order or unique dish rule differs")
                counts.update({"portions":len(actual),"reported":len(guess),"matched":len(actual.keys() & guess.keys()),
                               "missed":len(actual.keys()-guess.keys()),"extra":len(guess.keys()-actual.keys()),
                               "complete":int(actual.keys()==guess.keys())})
                person[r["person"]].append(raw_pieces(actual,guess,energy))
            point = target["metrics"][arm]
            if any(point[k]!=v for k,v in counts.items()):
                raise ValueError("Dish or menu counts do not reproduce")
            sums = {g:np.sum(person[g],axis=0) for g in groups}
            close(ratios(sum(sums.values())),[point[k] for k in names])
            resampled[arm] = ratios(np.stack([sum(sums[s] for s in selection) for selection in draw]))
        cis = np.percentile(resampled[ARMS[1]] - resampled[ARMS[0]], [2.5,97.5],axis=0).T
        for i,k in enumerate(names):
            close(cis[i],target["paired_new_minus_incumbent"][k]["ci95"])
        proof[label] = {"meals":len(cases),"people":len(groups),"grams_equal_on_all_shared_forecasts":common_items,
                        "photos_without_a_localized_plate":empty,"paired_intervals_reproduced":list(names)}
    write_new(OUT/"independent_verification.json", {"utc":utc(),"verified":proof,"score_lock_sha256":digest(OUT/"score_lock.json"),
              "verifier_sha256":digest(Path(__file__))})
    print(json.dumps(proof,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    check()
