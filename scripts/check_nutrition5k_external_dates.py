"""Verify the cross-cafeteria time gap and repeat primary paired estimates with calendar-day clusters."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from prepare_named_rgb_mass import digest, read, write_new

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nutrition5k/dish_ids"
CAFE2 = ROOT / "runs/nutrition5k_cafe2_external_v1"
AUTOMATIC = ROOT / "runs/nutrition5k_cafe2_auto_vs_foodlmm_v1"
NAMED = ROOT / "runs/nutrition5k_cafe2_named_ensemble_v1"
SIDE = ROOT / "runs/nutrition5k_mixed_side_external_v1"
SIDE_NAMED = ROOT / "runs/nutrition5k_mixed_side_named_ensemble_v1"


def instant(photo):
    identifier = photo.removeprefix("dish_")
    if not identifier.isdigit():
        raise ValueError(f"Invalid Nutrition5k dish timestamp {photo}")
    return datetime.fromtimestamp(int(identifier),timezone.utc)


def inspect():
    cafeterias = {}
    for n in (1,2):
        times = sorted(map(instant,(RAW / f"dish_ids_cafe{n}.txt").read_text().split()))
        cafeterias[n] = {"scans":len(times),"start":times[0].isoformat(),"end":times[-1].isoformat()}
    days = {}
    for cohort in (CAFE2,SIDE):
        photos = read(cohort / "photos.json")
        counts = Counter(instant(r["photo"]).date().isoformat() for r in photos)
        days[cohort.name] = {"photos":len(photos), "dates":len(counts), "photos_per_utc_date":dict(sorted(counts.items()))}
    gap = (datetime.fromisoformat(cafeterias[2]["start"])-datetime.fromisoformat(cafeterias[1]["end"])).total_seconds()
    if gap <= 0:
        raise ValueError("Café 2 capture periods overlap Café 1")
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in
              (Path(__file__), RAW / "dish_ids_cafe1.txt", RAW / "dish_ids_cafe2.txt", CAFE2 / "photos.json", SIDE / "photos.json")}
    write_new(CAFE2 / "calendar_dates.json",{"cafeterias":cafeterias,"gap_seconds":gap,
              "cohorts":days, "source_hashes":hashes,"method":"Interpret official numeric ID suffix as Unix seconds in UTC. "
              "Inspect cross-café dates and number of UTC dates represented by each frozen sample. For sensitivity, pair complete calendar dates rather than scan sessions and repeat whole-date sampling 10,000 times with seed 20261126. The primary unit remains the planned scan session. UTC may divide local café days differently; participant and kitchen shift identifiers are not available."})


def paired(values):
    dates = defaultdict(list)
    for photo,delta,n in values:
        dates[instant(photo).date().isoformat()].append((delta,n))
    date_totals = np.asarray([np.sum(rows,axis=0) for _,rows in sorted(dates.items())])
    indexes = np.random.default_rng(20261126).integers(len(date_totals),size=(10000,len(date_totals)))
    samples = date_totals[indexes].sum(1)
    good = samples[:,1] > 0
    return {"dates":len(dates),"targets":int(date_totals[:,1].sum()),
            "point":float(date_totals[:,0].sum()/date_totals[:,1].sum()) if date_totals[:,1].sum() else None,
            "lo_hi":np.quantile(samples[good,0]/samples[good,1],[.025,.975]).tolist() if good.any() else None,
            "nonempty_draws":int(good.sum())}


def rescore(role):
    plan = read(CAFE2 / "calendar_dates.json")
    if any(digest(ROOT / p) != h for p,h in plan["source_hashes"].items()):
        raise ValueError("Calendar sensitivity recipe or cohort changed")
    if role == "auto":
        directory = AUTOMATIC
        s = read(directory / "automatic_score.json")
        path = directory / "automatic_per_photo.json"
        if digest(path) != s["per_photo_sha256"]:
            raise ValueError("Scored automatic output changed")
        per = read(path)["unambiguous_plural"]
        out = {}
        for label,key in (("inclusive_grams","inclusive_abs_g"),("true_item_weight_induced_kcal","true_abs_kcal")):
            terms = []
            for rec in per:
                a,b = (rec["metrics"][m] for m in (s["selected_local_method"],"foodlmm"))
                if a["n"] != b["n"]:
                    raise ValueError("Unequal true-item denominator")
                terms.append((rec["photo"],a[key]-b[key],a["n"]))
            out[label] = paired(terms)
    else:
        directory = NAMED if role=="cafe2" else SIDE_NAMED
        s = read(directory / "independent_named_score.json")
        path = directory / "independent_named_score_rows.json"
        if digest(path) != s["scored_rows_sha256"]:
            raise ValueError("Scored named output changed")
        rows = read(path)
        out = {}
        for m, base in (("ensemble","food_r1"),("local","food_r1"),("local","name_median")):
            terms = []
            food = []
            for r in rows:
                a,b = r["point"][m],r["point"][base]
                if a is None or b is None:
                    continue
                d = abs(a-r["grams"])-abs(b-r["grams"])
                terms.append((r["photo"], d, 1))
                food.append((r["photo"], d*r["kcal_per_g"], 1))
            if terms:
                out[m+"_minus_"+base] = {"grams":paired(terms),"kcal":paired(food)}
    write_new(directory / "calendar_day_sensitivity.json",{"plan_sha256":digest(CAFE2 / "calendar_dates.json"),
              "rows_sha256":digest(path),"differences":out})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dates","auto","cafe2","side"))
    phase = p.parse_args().phase
    if phase=="dates": inspect()
    else: rescore(phase)
