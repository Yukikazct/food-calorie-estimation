"""Publish dish-by-dish grams and derived kcal from the locked historical comparison."""

import json
from pathlib import Path

import numpy as np

from confirm_dfood_set_prediction_heldout import OUT, digest, read, utc, write_new
from prepare_chinese_portions import food_table
from score_dfood_set_prediction_heldout import ARMS, frozen_predictions, official_scale


def main():
    rows, predictions = frozen_predictions()
    scored = read(OUT / "metrics.json")
    if read(OUT/"score_lock.json")["metrics_sha256"] != digest(OUT/"metrics.json"):
        raise ValueError("Stored scores changed")
    scale = official_scale({r["photo"] for r in rows})
    menu = food_table()
    sub = set(read(OUT/"without_market_ids.json"))
    items = []
    for r,p in zip(rows,predictions,strict=True):
        photo = r["photo"]
        true = scale[photo]
        estimate = {arm:{part["food_id"]:part["estimated_g"] for part in p[arm]} for arm in ARMS}
        union = true.keys() | estimate[ARMS[0]].keys() | estimate[ARMS[1]].keys()
        for code in sorted(union):
            density = menu[code]["kcal_per_100g"]
            actual = float(true.get(code,0.))
            item = {"photo":photo,"person":r["person"],"meal":r["meal"],"in_without_market_69":photo in sub,
                    "food_id":code,"food_name":menu[code]["name"],"kcal_per_100g":density,
                    "measured_g":actual,"reference_kcal":actual*density/100}
            for arm in ARMS:
                predicted = estimate[arm].get(code,0.)
                state = ("hit" if predicted else "missed") if actual else ("extra" if predicted else "absent")
                item[arm] = {"state":state, "predicted_g":predicted, "predicted_kcal":predicted*density/100,
                             "absolute_g_error":abs(predicted-actual), "absolute_kcal_error":abs(predicted-actual)*density/100}
            items.append(item)
    for name in ("primary_98","excluding_prior_market_69"):
        selected = items if name=="primary_98" else [i for i in items if i["in_without_market_69"]]
        targets = scored[name]["metrics"]
        for arm in ARMS:
            n = targets[arm]["portions"]
            check = [sum(i[arm][key] for i in selected) / n for key in ("absolute_g_error","absolute_kcal_error")]
            if not np.allclose(check,[targets[arm]["inclusive_g"],targets[arm]["inclusive_kcal"]],rtol=1e-11):
                raise ValueError("Exported per-dish rows fail to reproduce the locked scores")
    output = OUT / "weighed_dish_comparison.jsonl"
    with output.open("x") as stream:
        for item in items:
            print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=stream)
    write_new(OUT/"dish_table_lock.json", {"utc":utc(),"rows_in_three_way_union":len(items),"meals":len(rows),
              "dish_table_sha256":digest(output),"score_lock_sha256":digest(OUT/"score_lock.json"),
              "script_sha256":digest(Path(__file__))})


if __name__ == "__main__":
    main()
