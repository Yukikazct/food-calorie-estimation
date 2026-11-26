"""Describe which measured portions the frozen automatic systems identify and which native names lack usable grams."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from audit_foodlmm_q2_answer_formats import named_items
from score_cafe2_automatic_portions import COHORT, OUT, ROOT, canonical_name, check_source, require_hash
from prepare_named_rgb_mass import digest, read, write_new

SEED = 20261126
BINS = ((5., "0_to_5g"),(25., "over5_to25g"),(100., "over25_to100g"),(math.inf, "over100g"))


def freeze():
    paths = (Path(__file__), ROOT / "scripts/score_cafe2_automatic_portions.py", OUT / "scoring_plan.json",
             ROOT / "scripts/audit_foodlmm_q2_answer_formats.py", COHORT / "full_menu_lock.json",OUT / "lexicon.json")
    write_new(OUT / "coverage_audit_plan.json",{
        "scope":"Secondary diagnosis only. First score the frozen full names-and-grams system. This audit decomposes recalls by every source-weighed ingredient's mass (0–5, >5–25, >25–100, >100 g) and within-photo rank (first, second, third, remainder). Report fraction of measured mass and source kcal belonging to ingredients identified by positive name-and-gram predictions. Accuracy of the gram value is evaluated in the separate primary report.",
        "name_only":"Separately test whether the native public model emitted a structured name with a parseable marker even if native mass is undefined, zero or negative. Keep the fixed author Q2/Q0 parser and the same primary and strict name rules. Do not infer missing names from prose or unassociated markers. The conditional gram metric continues to use only positive estimates.",
        "paired":"Per stratum, compare primary local minus FoodLMM recall on identical targets, sampling all complete scan sessions with replacement 10,000 times using seed 20261126. No tuning from this diagnosis.",
        "sources":{str(p.relative_to(ROOT)):digest(p) for p in paths}})


def precision_recall(tp, predicted, truth):
    return {"true_positive":tp,"false_positive":predicted-tp,"missed":truth-tp,
            "precision":tp/predicted if predicted else None,"recall":tp/truth if truth else None,
            "f1":2*tp/(predicted+truth) if predicted+truth else None}


def summarize_subset(series, picks):
    total, hits, mass, identified_mass, kcal, identified_kcal = np.asarray(series,dtype=float).sum(0)
    return {"targets":int(total),"identified":int(hits),"recall":hits/total if total else None,
            "measured_g":mass,"mass_recall":identified_mass/mass if mass else None,"reference_kcal":kcal,
            "reference_kcal_recall":identified_kcal/kcal if kcal else None}


def score():
    for p,h in read(OUT / "coverage_audit_plan.json")["sources"].items():
        require_hash(ROOT/p,h)
    primary_score = read(OUT / "automatic_score.json")
    details = OUT / "automatic_per_photo.json"
    require_hash(details,primary_score["per_photo_sha256"])
    full = COHORT / "answer_key/full_menus.json"
    require_hash(full,primary_score["full_menu_key_sha256"])
    source,_ = check_source(read(full))
    rows = read(details)
    primary = primary_score["selected_local_method"]
    raw_file = OUT / "foodlmm_predictions.jsonl"
    receipt = read(OUT / "public_bound_lock.json")
    require_hash(raw_file,receipt["source_journal"])
    raw = [json.loads(line) for line in raw_file.read_text().splitlines()]
    lex = read(OUT / "lexicon.json")
    lex["exact"] = set(lex["exact"])
    outcomes = {}
    for rule,strict in (("unambiguous_plural",False),("strict_exact",True)):
        observed = Counter()
        eligible = defaultdict(lambda:defaultdict(list))
        names_without_mass = []
        for record,original in zip(rows[rule],raw,strict=True):
            if record["photo"] != original["photo"]:
                raise ValueError("Scored vs native photo ID differs")
            truth = source[record["photo"]]
            usable = {k:set(record["predictions_by_normalized_name"][k]) for k in (primary,"foodlmm")}
            parsed,_,unbound = named_items(original)
            native = {canonical_name(r["source_class"],lex,strict) for r in parsed}
            if not usable["foodlmm"] <= native:
                raise ValueError("Positive mass suggestion lost its native name")
            diff = native-usable["foodlmm"]
            for k in sorted(diff):
                names_without_mass.append({"photo":record["photo"],"name":k,"matched_truth":k in truth})
            observed.update(pred=len(native),hit=len(native&truth.keys()),truth=len(truth),
                            unassociated_markers=len(unbound),extra_names_without_positive_mass=len(diff),
                            extra_true_names_without_positive_mass=len(diff&truth.keys()))
            ranked = sorted(truth,key=lambda k:(-truth[k][0],truth[k][2]))
            subsets = {"all":set(ranked)}
            for label in (b for _,b in BINS):
                subsets[label] = set()
            for number in (1,2,3):
                subsets[f"rank_{number}"] = set(ranked[number-1:number])
            subsets["rank_4_or_below"] = set(ranked[3:])
            for k,(g,_,_) in truth.items():
                subsets[next(label for cap,label in BINS if g<=cap)].add(k)
            for label,targets in subsets.items():
                total_g = sum(truth[k][0] for k in targets)
                total_kcal = sum(truth[k][0]*truth[k][1] for k in targets)
                for m,suggestions in usable.items():
                    detected = targets & suggestions
                    eligible[label][m].append((len(targets),len(detected),total_g,
                        sum(truth[k][0] for k in detected),total_kcal,sum(truth[k][0]*truth[k][1] for k in detected)))
        strata = {}
        picks = np.random.default_rng(SEED).integers(len(raw),size=(10000,len(raw)))
        for label,methods in eligible.items():
            a,b = (np.asarray(methods[m],dtype=float) for m in (primary,"foodlmm"))
            if not np.array_equal(a[:,0],b[:,0]):
                raise ValueError("False unmatched denominator")
            den = a[:,0][picks].sum(1)
            diff = (a[:,1]-b[:,1])[picks].sum(1)
            nz = den>0
            full_diff = (a[:,1]-b[:,1]).sum()
            strata[label] = {m:summarize_subset(v,picks) for m,v in methods.items()}
            strata[label]["local_minus_foodlmm_recall"] = {"point":float(full_diff/a[:,0].sum()) if a[:,0].sum() else None,
                "sessions_with_target":int(np.count_nonzero(a[:,0])),"lo_hi":np.quantile(diff[nz]/den[nz],[.025,.975]).tolist() if nz.any() else None,
                "valid_draws":int(nz.sum())}
        outcomes[rule] = {"mass_and_rank":strata, "public_structured_name_only":precision_recall(observed["hit"],observed["pred"],observed["truth"]),
                          "extra_names_without_positive_mass":names_without_mass,"parse_counts":dict(observed)}
    write_new(OUT / "coverage_audit.json",{"plan_sha256":digest(OUT / "coverage_audit_plan.json"),
              "main_results_sha256":digest(OUT / "automatic_score.json"),"scope":outcomes})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","score"))
    (freeze if cli.parse_args().phase=="freeze" else score)()
