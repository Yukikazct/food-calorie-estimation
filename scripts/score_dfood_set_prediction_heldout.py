"""Score only the 98 sealed paired forecasts; verify portions against official workbook IDs/grams."""

from collections import defaultdict
from decimal import Decimal
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from confirm_dfood_set_prediction_heldout import (ROOT, OUT, MENU, RESAMPLES, SEED, check_protocol, digest, read,
                                                utc, write_new)
from audit_dfood_tj import NS, TRUTH_SHA256

ARMS = ("incumbent", "set_prediction")
WORKBOOK = ROOT / "data/raw/dfood_tj_v3/portion_food_v1/truth_raw_v3.xlsx"
COUNT_COLUMNS = ("meals", "portions", "reported", "matched", "missed", "extra", "complete")
SUM_COLUMNS = ("matched_abs_g", "missed_g", "extra_g", "matched_abs_kcal", "missed_kcal", "extra_kcal",
               "meal_abs_g", "meal_abs_kcal")
COLUMNS = COUNT_COLUMNS + SUM_COLUMNS


def frozen_predictions():
    check_protocol()
    rows = read(OUT / "images_only.json")
    receipt = read(OUT / "prediction_lock.json")
    journal = OUT / "predictions.jsonl"
    if (receipt["protocol_sha256"] != digest(OUT / "protocol.json")
            or receipt["images_sha256"] != digest(OUT / "images_only.json")
            or receipt["prediction_sha256"] != digest(journal) or receipt["arms"] != list(ARMS)
            or receipt["rows"] != len(rows)):
        raise ValueError("Full paired forecast lock is missing or broken")
    predictions = [json.loads(line) for line in journal.read_text().splitlines()]
    keys = lambda entries: [(r["photo"], r["image_sha256"]) for r in entries]
    if keys(predictions) != keys(rows):
        raise ValueError("Prediction pairs differ from the preselected inputs")
    return rows, predictions


def official_scale(wanted):
    """Decode only food IDs/grams of target photos from the fixed source workbook."""
    if digest(WORKBOOK) != TRUTH_SHA256:
        raise ValueError("Original scale workbook changed")
    results = {}
    with ZipFile(WORKBOOK) as source:
        strings = ET.fromstring(source.read("xl/sharedStrings.xml")).findall("x:si", NS)
        def get_value(cell):
            value = cell.findtext("x:v", "", NS)
            if cell.get("t") == "s":
                return "".join(item.text or "" for item in strings[int(value)].findall(".//x:t", NS))
            return value

        entries = ET.fromstring(source.read("xl/worksheets/sheet1.xml")).findall(".//x:sheetData/x:row",NS)
        current = None
        for row in entries:
            cells = {cell.attrib["r"].rstrip("0123456789"): cell for cell in row.findall("x:c", NS)}
            if "A" in cells and cells["A"].find("x:v", NS) is not None:
                candidate = get_value(cells["A"]).strip()
                current = candidate if candidate in wanted else None
                if current is not None:
                    if current in results:
                        raise ValueError("Duplicate source scale ID")
                    results[current] = defaultdict(Decimal)
            if current is not None:
                code = int(get_value(cells["E"]))
                grams = Decimal(get_value(cells["F"]))
                if not grams.is_finite() or grams <= 0:
                    raise ValueError("Invalid raw weighed item")
                results[current][code] += grams
    if set(results) != wanted:
        raise ValueError("Some registered photographs have no source gram rows")
    return results


def ground_truth(rows):
    from prepare_chinese_portions import food_table
    from prepare_dfood_single_dish_views import allowed_table_rows

    identity = {r["photo"]:r["person"] for r in rows}
    allowed = set(identity)
    official = official_scale(allowed)
    result = {}
    for row in allowed_table_rows(allowed):
        photo = row["id"]
        grams = {v["food_id"]:Decimal(str(v["grams"])) for v in row["portions"]}
        if (row["patient_group"] != identity[photo] or photo in result or grams != official[photo]
                or sum(grams.values()) != Decimal(str(row["grams"])) or len(grams) != len(row["portions"])):
            raise ValueError("Processed measured portions disagree with original scale records or identities")
        result[photo] = {code:float(g) for code, g in grams.items()}
    if set(result) != allowed:
        raise ValueError("Some registered photos lack matched processed weighed portions")
    menu = {r["id"]:r["kcal_per_100g"] for r in json.loads(MENU.read_text(encoding="utf-8"))}
    source = food_table()
    if any(abs(source[k]["kcal_per_100g"] - v) > 1e-10 or v <= 0 for k,v in menu.items()):
        raise ValueError("Processed and official kcal/100g densities disagree")
    return result, {k:v/100 for k,v in menu.items()}


def evaluate_photo(weighed, candidates, density):
    forecast = {item["food_id"]:item["estimated_g"] for item in candidates}
    if len(forecast) != len(candidates) or any(not math.isfinite(v) or v <= 0 for v in forecast.values()):
        raise ValueError("Invalid or repeated forecast portions")
    common = sorted(weighed.keys() & forecast.keys())
    missing = sorted(weighed.keys() - forecast.keys())
    extra = sorted(forecast.keys() - weighed.keys())
    errors = {k:forecast.get(k, 0.) - weighed.get(k, 0.) for k in sorted(weighed.keys() | forecast.keys())}
    piece = {
        "meals":1, "portions":len(weighed), "reported":len(forecast), "matched":len(common), "missed":len(missing),
        "extra":len(extra), "complete":int(not missing and not extra),
        "matched_abs_g":sum(abs(errors[c]) for c in common), "missed_g":sum(-errors[c] for c in missing),
        "extra_g":sum(errors[c] for c in extra), "matched_abs_kcal":sum(abs(errors[c])*density[c] for c in common),
        "missed_kcal":sum(-errors[c]*density[c] for c in missing), "extra_kcal":sum(errors[c]*density[c] for c in extra),
        "meal_abs_g":abs(sum(errors.values())), "meal_abs_kcal":abs(sum(errors[c]*density[c] for c in errors))}
    return piece


def divide(values, denom):
    with np.errstate(divide="ignore", invalid="ignore"):
        return values / denom


def quantities(totals):
    """Works on either point totals or person-cluster bootstrap draws."""
    q = {name:totals[...,i] for i,name in enumerate(COLUMNS)}
    portions, reported, hits, n_meals = q["portions"], q["reported"], q["matched"], q["meals"]
    return {
        "inclusive_g":divide(q["matched_abs_g"] + q["missed_g"] + q["extra_g"], portions),
        "inclusive_kcal":divide(q["matched_abs_kcal"] + q["missed_kcal"] + q["extra_kcal"], portions),
        "meal_mae_g":divide(q["meal_abs_g"],n_meals), "meal_mae_kcal":divide(q["meal_abs_kcal"],n_meals),
        "matched_mae_g":divide(q["matched_abs_g"], hits), "matched_mae_kcal":divide(q["matched_abs_kcal"],hits),
        "precision":divide(hits,reported), "recall":divide(hits,portions), "f1":divide(2*hits,portions+reported),
        "complete_menu_rate":divide(q["complete"],n_meals)}


def cohort(selection):
    persons = sorted({r["person"] for r in selection})
    stats, draws = {}, {}
    indices = np.random.default_rng(SEED).integers(0,len(persons),size=(RESAMPLES,len(persons)))
    for arm in ARMS:
        table = np.array([[r[arm][k] for k in COLUMNS] for r in selection], dtype=np.float64)
        total = table.sum(axis=0)
        point = {k:int(total[i]) if k in COUNT_COLUMNS else float(total[i]) for i,k in enumerate(COLUMNS)}
        stats[arm] = {**point, **{k:float(v) for k,v in quantities(total).items()}}
        person_totals = np.stack([table[[r["person"] == p for r in selection]].sum(axis=0) for p in persons])
        draws[arm] = quantities(person_totals[indices].sum(axis=1))
    paired = {}
    for metric in draws[ARMS[0]]:
        diffs = draws[ARMS[1]][metric] - draws[ARMS[0]][metric]
        finite = diffs[np.isfinite(diffs)]
        if not len(finite):
            raise ValueError(f"All cluster draws undefined for {metric}")
        paired[metric] = {"difference":stats[ARMS[1]][metric] - stats[ARMS[0]][metric],
                          "ci95":np.percentile(finite,[2.5,97.5]).tolist(), "valid_draws":len(finite)}
    return {"people":len(persons), "meals":len(selection), "metrics":stats, "paired_new_minus_incumbent":paired}


def main():
    rows, forecasts = frozen_predictions()
    weighed, density = ground_truth(rows)
    scored = []
    for ref, forecast in zip(rows, forecasts, strict=True):
        photo = ref["photo"]
        row = {"photo":photo, "person":ref["person"], "meal":ref["meal"]}
        for arm in ARMS:
            row[arm] = evaluate_photo(weighed[photo], forecast[arm], density)
        scored.append(row)
    subset = set(read(OUT / "without_market_ids.json"))
    result = {k:cohort(s) for k,s in (("primary_98",scored),("excluding_prior_market_69",[r for r in scored if r["photo"] in subset]))}
    write_new(OUT / "scored_meals.json", scored)
    write_new(OUT / "metrics.json", result)
    write_new(OUT / "score_lock.json", {"utc":utc(), "raw_workbook_sha256":TRUTH_SHA256,
              "scored_meals_sha256":digest(OUT / "scored_meals.json"),"metrics_sha256":digest(OUT / "metrics.json"),
              "prediction_lock_sha256":digest(OUT / "prediction_lock.json"),"scorer_sha256":digest(Path(__file__)),
              "verified_measured_meals_from_original_workbook":len(scored),
              "verified_measured_dishes_from_original_workbook":sum(len(v) for v in weighed.values()),
              "verified_density_entries_from_original_food_archive":len(density)})
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
