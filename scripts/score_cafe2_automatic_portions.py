"""Score the sealed photo-only Café 2 predictions against every weighed ingredient."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare_cafe2_automatic_portions import COHORT, LEARNED, META, OUT, ROOT, normalized, singular
from prepare_named_rgb_mass import digest, read, write_new

CSV = META.with_name("dish_metadata_cafe2.csv")
SEED = 20261126
DRAWS = 10_000


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")


def freeze():
    source = read(OUT / "protocol.json")
    for path, sha in source["artifacts_sha256"].items():
        require_hash(OUT / path, sha)
    for path, sha in source["hashes"].items():
        require_hash(ROOT / path, sha)
    plan = {
        "conditions": "Read the full held menu only after the image-only public responses, their complete-marker associations and local outputs are sealed. All 48 photos and their original session groups must be present exactly once.",
        "denominators": "Name P/R/F1 use sets of positive mass suggestions per photo. Report full L1 grams on the truth/prediction union per true item, absolute grams on matches alone and on a common true-positive intersection. Show missed and extra grams separately. A no-suggestion baseline remains included. All three local arms are displayed; the primary arm was already selected on Café1.",
        "energy": "Per-true-item weight-induced kcal includes missed true items and uses source ingredient-ID kcal/g. Separately give the full error including converted false positives with known density, and the total grams of unconvertible false positives. Reject ambiguous dictionary densities for extra items. Neither number estimates oil/recipe uncertainty.",
        "matching": "Normalize English by the frozen comparison code. Exact dictionary entries take precedence. In the primary analysis only, resolve the last word through the frozen unambiguous singular map. Preserve unmatched predictions under their own keys. Strict sensitivity uses only exact normalized text. Sum multiple predictions with the same canonical name on each plate.",
        "uncertainty": "Pair the same capture sessions across methods. Draw all session groups with replacement 10,000 times. Compute count or summed absolute error ratios with a pooled denominator for each draw, then take the percentile 95% interval. For a common-match mass comparison, drop draws with no common targets and count usable draws. The unit is a complete session/photograph.",
        "direction": "Differences are the selected local method minus public FoodLMM.",
        "bootstrap_seed": SEED,
        "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in
                          (Path(__file__), OUT / "protocol.json", COHORT / "full_menu_lock.json",
                           OUT / "local_lock.json", OUT / "foodlmm_inputs.json", OUT / "lexicon.json",
                           LEARNED / "model.json", META)}
    }
    write_new(OUT / "scoring_plan.json", plan)


def canonical_name(name, lex, strict):
    n = normalized(name)
    if not n:
        raise ValueError("Empty normalized ingredient name")
    if n in lex["exact"] or strict:
        return n
    words = n.split()
    words[-1] = singular(words[-1])
    return lex["singular_unique"].get(" ".join(words), n)


def amounts(items, lex, strict):
    merged = defaultdict(float)
    for item in items:
        grams = item["estimated_g"]
        if not math.isfinite(grams) or grams <= 0:
            raise ValueError("Bound output has a nonpositive mass")
        merged[canonical_name(item["name"], lex, strict)] += grams
    return dict(merged)


def verified_inputs():
    plan = read(OUT / "scoring_plan.json")
    local_lock = read(OUT / "local_lock.json")
    pub_lock = read(OUT / "public_bound_lock.json")
    key_lock = read(COHORT / "full_menu_lock.json")
    journal = OUT / "foodlmm_predictions.jsonl"
    response_receipt = read(OUT / "foodlmm_receipt.json")
    for path, sha in plan["source_hashes"].items():
        require_hash(ROOT / path, sha)
    require_hash(OUT / "local_predictions.json", local_lock["sha256"])
    require_hash(OUT / "public_bound.json", pub_lock["sha256"])
    require_hash(journal, pub_lock["source_journal"])
    require_hash(journal, response_receipt["sha256"])
    require_hash(OUT / "foodlmm_inputs.json", key_lock["image_only_sha256"])
    require_hash(META, key_lock["ingredient_dictionary_sha256"])
    require_hash(ROOT / "scripts/audit_foodlmm_q2_answer_formats.py", pub_lock["parser_sha256"])
    inputs = read(OUT / "foodlmm_inputs.json")
    ids = [r["photo"] for r in inputs]
    local = read(OUT / "local_predictions.json")
    public = read(OUT / "public_bound.json")
    raw = [json.loads(line) for line in journal.read_text().splitlines()]
    if len(set(ids)) != 48 or len({r["group"] for r in inputs}) != 48 or len(inputs) != 48:
        raise ValueError("The frozen one-photo-per-session cohort changed")
    if not all([r["photo"] for r in rows] == ids for rows in (local, public, raw)):
        raise ValueError("Prediction rows or order differ from the saved external image-only cohort")
    if not all(r["group"] == s["group"] and s["image_sha256"] == t["image_sha256"]
               for r,s,t in zip(local, inputs, raw, strict=True)):
        raise ValueError("Local session or public image identity changed")
    for item in inputs:
        require_hash(ROOT / item["path"], item["image_sha256"])
    key_path = COHORT / "answer_key/full_menus.json"
    require_hash(key_path, key_lock["full_menu_key_sha256"])
    answers = read(key_path)
    if set(answers) != set(ids):
        raise ValueError("Answer key misses or adds a photo")
    return inputs, local, public, answers, pub_lock


def check_source(answers):
    """Re-read original source rows by ID to validate the complete lists and densities."""
    with META.open(newline="") as stream:
        by_id = {int(row["id"]): row for row in csv.DictReader(stream)}
    d = defaultdict(set)
    for row in by_id.values():
        d[normalized(row["ingr"])].add(float(row["cal/g"]))
    known_density = {k: next(iter(v)) for k, v in d.items() if len(v) == 1}
    with CSV.open(newline="") as stream:
        rows = {row[0]: (line, row) for line, row in enumerate(csv.reader(stream), 1) if row[0] in answers}
    verified = {}
    for photo, receipt in answers.items():
        line, row = rows[photo]
        raw_hash = hashlib.sha256(json.dumps(row, separators=(",", ":")).encode()).hexdigest()
        if line != receipt["label_source_line"] or raw_hash != receipt["source_csv_row_sha256"]:
            raise ValueError(f"Changed CSV source row for {photo}")
        truth = {}
        for k in range(6, len(row), 7):
            ident = int(row[k].split("_")[1])
            grams = float(row[k+2])
            if grams == 0:
                continue
            source = by_id[ident]
            name = normalized(source["ingr"])
            if grams < 0 or not math.isfinite(grams) or name in truth:
                raise ValueError("Invalid or ambiguous measured portions")
            if row[k+1].strip() and normalized(row[k+1]) != name:
                raise ValueError("Source food name disagrees with ingredient dictionary")
            truth[name] = (grams, float(source["cal/g"]), ident)
        observed = {normalized(r["name"]): (r["grams"], r["kcal_per_g"], r["ingredient_id"])
                    for r in receipt["ingredients"]}
        if len(observed) != len(receipt["ingredients"]) or observed != truth:
            raise ValueError(f"Frozen full menu differs from official weighed entries in {photo}")
        if not math.isclose(sum(g*d for g,d,_ in truth.values()), receipt["reference_food_weighted_kcal"],
                            rel_tol=1.e-10) or float(row[2]) != receipt["published_total_grams"]:
            raise ValueError("Serving totals differ from source")
        verified[photo] = truth
    return verified, known_density


def photo_metrics(truth, pred, known_density):
    hits = sorted(truth.keys() & pred.keys())
    missed = sorted(truth.keys() - pred.keys())
    extra = sorted(pred.keys() - truth.keys())
    matched_error = sum(abs(pred[k]-truth[k][0]) for k in hits)
    missed_g = sum(truth[k][0] for k in missed)
    extra_g = sum(pred[k] for k in extra)
    true_energy = sum(abs(pred.get(k, 0.)-g)*d for k,(g,d,_) in truth.items())
    convertible = sum(pred[k]*known_density[k] for k in extra if k in known_density)
    unknown = [k for k in extra if k not in known_density]
    return {"n": len(truth), "pred": len(pred), "tp": len(hits), "fn": len(missed), "fp": len(extra),
            "exact": int(truth.keys() == pred.keys()), "no_prediction": int(not pred),
            "no_true_positive": int(not hits), "missed_g": missed_g, "extra_g": extra_g,
            "matched_abs_g": matched_error, "inclusive_abs_g": matched_error+missed_g+extra_g,
            "true_abs_kcal": true_energy, "known_union_abs_kcal": true_energy+convertible,
            "unconvertible_extra_g": sum(pred[k] for k in unknown), "unconvertible_extras": len(unknown)}


def ratio(num, den):
    return float(num/den) if den else None


def summary(rows):
    total = Counter()
    for r in rows:
        total.update(r)
    n, p, tp = total["n"], total["pred"], total["tp"]
    return dict(total) | {
        "photos": len(rows), "precision": ratio(tp,p), "recall": ratio(tp,n), "f1": ratio(2*tp,n+p),
        "inclusive_grams_per_true_item": ratio(total["inclusive_abs_g"],n),
        "conditional_true_positive_g_mae": ratio(total["matched_abs_g"],tp),
        "true_item_weight_induced_kcal_mae": ratio(total["true_abs_kcal"],n),
        "known_union_kcal_error_per_true_item": ratio(total["known_union_abs_kcal"],n),
    }


def draw_ratios(values, den, picks):
    den = np.asarray(den)
    totals = den[picks].sum(axis=1)
    valid = totals > 0
    samples = np.full(len(picks), np.nan)
    samples[valid] = np.asarray(values)[picks].sum(axis=1)[valid] / totals[valid]
    return samples


def paired_estimates(a, b, common, picks):
    pairs = {}
    def record(name, ax, ad, bx, bd):
        ad_total, bd_total = sum(ad), sum(bd)
        draws = draw_ratios(ax, ad, picks) - draw_ratios(bx, bd, picks)
        valid = np.isfinite(draws)
        pairs[name] = {"point": sum(ax)/ad_total - sum(bx)/bd_total if ad_total and bd_total else None,
                       "lo_hi": np.quantile(draws[valid], [.025,.975]).tolist() if valid.any() else None,
                       "valid_draws": int(valid.sum())}
    for key, num, den in (("inclusive_g_per_true_item","inclusive_abs_g","n"),
                         ("true_weight_induced_kcal","true_abs_kcal","n"),
                         ("known_union_kcal","known_union_abs_kcal","n"),
                         ("precision","tp","pred"), ("recall","tp","n"),
                         ("own_hit_mae_g","matched_abs_g","tp")):
        record(key, [r[num] for r in a], [r[den] for r in a], [r[num] for r in b], [r[den] for r in b])
    record("f1", [2*r["tp"] for r in a], [r["n"]+r["pred"] for r in a],
           [2*r["tp"] for r in b], [r["n"]+r["pred"] for r in b])
    for key, unit in (("common_hit_grams", "g"), ("common_hit_kcal", "kcal")):
        record(key, [r["local_"+unit] for r in common], [r["n"] for r in common],
               [r["foodlmm_"+unit] for r in common], [r["n"] for r in common])
    return pairs


def score_rule(inputs, local, public, truth, density, lex, primary, known_names, strict, picks):
    per_method = defaultdict(list)
    details, common_rows, shared, coverage = [], [], [], Counter()
    for img,loc,pub in zip(inputs, local, public, strict=True):
        photo = img["photo"]
        actual = truth[photo]
        predictions = {name: amounts(items,lex,strict) for name,items in loc["outputs"].items()}
        predictions["foodlmm"] = amounts(pub["items"],lex,strict)
        predictions["empty"] = {}
        for method, gram in predictions.items():
            per_method[method].append(photo_metrics(actual,gram,density))
        inside = set(actual) & known_names
        coverage.update({"in_local_lexicon_true":len(inside), "outside_local_lexicon_true":len(actual)-len(inside)})
        for group,s in (("in",inside), ("out",set(actual)-inside)):
            for method in (primary,"foodlmm"):
                coverage.update({group+"_"+method+"_hits":len(s & predictions[method].keys())})
        common = sorted(actual.keys() & predictions[primary].keys() & predictions["foodlmm"].keys())
        entry = {"n":len(common), "local_g":0., "local_kcal":0., "foodlmm_g":0., "foodlmm_kcal":0.}
        for k in common:
            g,d,_ = actual[k]
            a,b = predictions[primary][k], predictions["foodlmm"][k]
            ea,eb = abs(g-a), abs(g-b)
            entry["local_g"] += ea
            entry["foodlmm_g"] += eb
            entry["local_kcal"] += ea*d
            entry["foodlmm_kcal"] += eb*d
            common_rows.append({"photo":photo,"group":img["group"],"name":k,"true_g":g,
                                "local_g":a,"foodlmm_g":b,"kcal_per_g":d})
        shared.append(entry)
        details.append({"photo":photo, "group":img["group"], "positive_measured_names":len(actual),
                        "metrics":{m:per_method[m][-1] for m in predictions},
                        "predictions_by_normalized_name":predictions})
    methods = {m:summary(rows) for m,rows in per_method.items()}
    common_sum = Counter()
    for row in shared:
        common_sum.update(row)
    common = {"matches":common_sum["n"], "sessions":sum(bool(row["n"]) for row in shared),
              "local_g_mae":ratio(common_sum["local_g"],common_sum["n"]),
              "foodlmm_g_mae":ratio(common_sum["foodlmm_g"],common_sum["n"]),
              "local_kcal_mae":ratio(common_sum["local_kcal"],common_sum["n"]),
              "foodlmm_kcal_mae":ratio(common_sum["foodlmm_kcal"],common_sum["n"]), "rows":common_rows}
    result = {"methods":methods,"common_true_positives":common,"vocabulary":dict(coverage),
              "paired_local_minus_foodlmm":paired_estimates(per_method[primary],per_method["foodlmm"],shared,picks)}
    return result, details


def score():
    inputs, local, public, answer, pub_lock = verified_inputs()
    truth, density = check_source(answer)
    if any(answer[r["photo"]]["group"] != r["group"] for r in inputs):
        raise ValueError("Source groups do not match the frozen cohort")
    model = read(LEARNED / "model.json")
    primary = model["chosen"][0]
    if read(OUT / "local_lock.json")["selected"] != model["chosen"]:
        raise ValueError("Primary local model changed")
    lex = read(OUT / "lexicon.json")
    lex["exact"] = set(lex["exact"])
    names = {normalized(n) for n in model["names"]}
    picks = np.random.default_rng(SEED).integers(len(inputs), size=(DRAWS,len(inputs)))
    results = {"selected_local_method":primary, "photos":len(inputs), "capture_sessions":len({r["group"] for r in inputs}),
               "source_checked_positive_items":sum(map(len,truth.values())), "public_parsing":pub_lock["invalid_or_truncated"],
               "full_menu_key_sha256":digest(COHORT / "answer_key/full_menus.json"),
               "public_bound_sha256":digest(OUT / "public_bound.json"),"local_sha256":digest(OUT / "local_predictions.json"),
               "scoring_plan_sha256":digest(OUT / "scoring_plan.json")}
    per_photo = {}
    for rule, strict in (("unambiguous_plural",False),("strict_exact",True)):
        results[rule],per_photo[rule] = score_rule(inputs,local,public,truth,density,lex,primary,names,strict,picks)
    write_new(OUT / "automatic_per_photo.json", per_photo)
    results["per_photo_sha256"] = digest(OUT / "automatic_per_photo.json")
    write_new(OUT / "automatic_score.json", results)
    print(json.dumps({m:{k:v for k,v in summary.items() if k in ("tp","fp","fn","f1","inclusive_grams_per_true_item","true_item_weight_induced_kcal_mae")}
                      for m,summary in results["unambiguous_plural"]["methods"].items()},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","score"))
    (freeze if parser.parse_args().phase == "freeze" else score)()
