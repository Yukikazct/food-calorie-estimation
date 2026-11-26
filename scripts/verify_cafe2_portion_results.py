"""Read-only recheck of released independent known-name, automatic and paired-camera Nutrition5k results."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        h=sha256()
        for data in iter(lambda:stream.read(1024**2),b""):h.update(data)
    return h.hexdigest()


def checkpath(path, expected):
    if sha(path)!=expected:raise ValueError(f"Recorded hash differs from {path}")


def equal(a,b,label):
    if a is None or b is None:
        if a is not b:raise ValueError(label)
    elif not math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-10):
        raise ValueError(f"{label}: {a} != {b}")


def verify_named(cafe2):
    stem="nutrition5k_cafe2" if cafe2 else "nutrition5k_mixed_side"
    held=RUNS/(stem+"_external_v1")
    out=RUNS/(stem+"_named_ensemble_v1")
    keypath=held/"answer_key/official.json"
    checkpath(out/"predictions.jsonl",read(out/"prediction_lock.json")["predictions_sha256"])
    checkpath(held/"local_predictions.json",read(held/"local_lock.json")["local_payload_sha256"])
    checkpath(keypath,read(held/"eligibility.json")["private_key_sha256" if cafe2 else "answer_key_sha256"])
    key=read(keypath)
    scored=read(out/"independent_named_score.json")
    raw=[json.loads(line) for line in (out/"predictions.jsonl").read_text().splitlines()]
    if {r["query_id"] for r in raw}!=set(key) or len(key)!=len(raw):raise ValueError("Incomplete known-name results")
    local={r["query_id"]:r for r in read(held/"local_predictions.json")}
    for name,select in (("all",lambda r:True),("supported",lambda r:r["local"] is not None),("unsupported",lambda r:r["local"] is None)):
        selected=[r for r in raw if select(r)]
        result=scored["metrics"][name]
        equal(len(selected),result["n"],name+" originals")
        for method in ("local","food_r1","ensemble","name_median"):
            grams=[];energy=[]
            for r in selected:
                k=r["query_id"]
                y=local[k]["name_median"] if method=="name_median" else r[method]
                if y is not None:
                    grams.append(abs(y-key[k]["grams"]))
                    energy.append(grams[-1]*key[k]["kcal_per_g"])
            m=result["methods"][method]
            equal(len(grams),m["covered"],name+"/"+method+" denominator")
            equal(sum(grams)/len(grams) if grams else None,m["mae_g"],name+"/"+method+" MAE")
            equal(sum(energy)/len(energy) if energy else None,m["weight_induced_kcal_mae"],name+"/"+method+" kcal")
    print(stem, len(raw), "named targets and independently recomputed complete/common-coverage metrics verified")


def lexname(text, lex, relaxed):
    plain=" ".join(re.findall("[a-z0-9]+",unicodedata.normalize("NFKC",text).casefold()))
    if not relaxed or plain in lex["exact"]:return plain
    words=plain.split()
    end=words[-1]
    if len(end)>4 and end.endswith("ies"):words[-1]=end[:-3]+"y"
    elif end.endswith(("atoes","ches","shes","xes")):words[-1]=end[:-2]
    elif len(end)>3 and end.endswith("s") and not end.endswith(("ss","us","as")):words[-1]=end[:-1]
    return lex["singular_unique"].get(" ".join(words),plain)


def verify_automatic():
    out=RUNS/"nutrition5k_cafe2_auto_vs_foodlmm_v1"
    held=RUNS/"nutrition5k_cafe2_external_v1"
    checkpath(out/"local_predictions.json",read(out/"local_lock.json")["sha256"])
    checkpath(out/"public_bound.json",read(out/"public_bound_lock.json")["sha256"])
    keypath=held/"answer_key/full_menus.json"
    checkpath(keypath,read(held/"full_menu_lock.json")["full_menu_key_sha256"])
    raw=read(keypath)
    lex=read(out/"lexicon.json")
    lex["exact"]=set(lex["exact"])
    saved=read(out/"automatic_score.json")
    local={r["photo"]:r["outputs"] for r in read(out/"local_predictions.json")}
    public={r["photo"]:r["items"] for r in read(out/"public_bound.json")}
    if not raw.keys()==local.keys()==public.keys():raise ValueError("Incomplete all-photo result")
    for relaxed in (True,False):
        rule="unambiguous_plural" if relaxed else "strict_exact"
        totals=defaultdict(lambda:defaultdict(float))
        for photo,target in raw.items():
            actual={lexname(v["name"],lex,False):(v["grams"],v["kcal_per_g"]) for v in target["ingredients"]}
            for method,listings in (local[photo]|{"foodlmm":public[photo],"empty":[]}).items():
                pred=defaultdict(float)
                for item in listings:pred[lexname(item["name"],lex,relaxed)]+=item["estimated_g"]
                common=pred.keys()&actual.keys()
                missing=actual.keys()-pred.keys()
                extra=pred.keys()-actual.keys()
                sums=totals[method]
                sums["tp"]+=len(common);sums["fp"]+=len(extra);sums["fn"]+=len(missing);sums["n"]+=len(actual)
                sums["matched_abs_g"]+=sum(abs(actual[k][0]-pred[k]) for k in common)
                sums["missed_g"]+=sum(actual[k][0] for k in missing)
                sums["extra_g"]+=sum(pred[k] for k in extra)
                sums["true_abs_kcal"]+=sum(abs(g-pred.get(k,0.))*d for k,(g,d) in actual.items())
        for method,t in totals.items():
            target=saved[rule]["methods"][method]
            for k,v in t.items():equal(v,target[k],rule+"/"+method+"/"+k)
            inclusive=(t["matched_abs_g"]+t["missed_g"]+t["extra_g"])/t["n"]
            equal(inclusive,target["inclusive_grams_per_true_item"],"independent inclusive loss")
            equal(t["true_abs_kcal"]/t["n"],target["true_item_weight_induced_kcal_mae"],"independent kcal loss")
    print(len(raw),"automatic photos and",sum(len(r["ingredients"]) for r in raw.values()),"weighed items verified using both naming rules")


def verify_angles():
    out=RUNS/"nutrition5k_cafe2_paired_angle_v1"
    summary=read(out/"paired_results.json")
    checkpath(out/"paired_rows.json",summary["paired_rows_sha256"])
    checkpath(out/"predictions.jsonl",read(out/"prediction_lock.json")["predictions_sha256"])
    rows=read(out/"paired_rows.json")
    for method in ("local","food_r1","ensemble"):
        changes=[];errors=[];energy=[]
        for r in rows:
            a,b=(r[v][method] for v in ("overhead","side"))
            if a is not None and b is not None:
                changes.append(abs(a-b))
                d=abs(b-r["grams"])-abs(a-r["grams"])
                errors.append(d);energy.append(d*r["density"])
        target=summary["results"]["all"]["methods"][method]
        for key,v in (("paired_absolute_change_g",changes),("side_minus_overhead_abs_g",errors),("side_minus_overhead_abs_kcal",energy)):
            equal(len(v),target[key]["n"],"camera denominator")
            equal(sum(v)/len(v),target[key]["point"],"paired camera "+key)
    print(len({r["photo"] for r in rows}),"meals and",len(rows),"paired camera queries verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("named","automatic","angles"))
    role=parser.parse_args().role
    if role=="named":
        verify_named(True)
        verify_named(False)
    elif role=="automatic":
        verify_automatic()
    else:
        verify_angles()
