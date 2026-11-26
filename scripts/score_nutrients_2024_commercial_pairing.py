"""Compare independently sealed, image-only local meal outputs with published paired commercial energies."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean,median

from prepare_nutrients_2024_commercial_photos import ROOT,OUT,sha,write
from prepare_nutrients_2024_commercial_values import APPS,TARGET


def read(path):
    return json.loads(path.read_text())


def output_stats(values, references):
    if len(values)!=len(references):
        raise ValueError("Unpaired energy target")
    if not values:
        return {"n":0,"mae":None,"median_absolute_error":None,"signed_bias":None}
    differences = [v-r for v,r in zip(values,references,strict=True)]
    return {"n":len(values),"mae":mean(abs(d) for d in differences),"median_absolute_error":median(abs(d) for d in differences),
            "signed_bias":mean(differences)}


def check_local(prediction_path,lock_path):
    lock = read(lock_path)
    digest = sha(prediction_path)
    if digest not in {lock.get(key) for key in ("predictions_sha256","results_sha256","rows_sha256","sha256") if isinstance(lock.get(key),str)}:
        raise ValueError("Provide a prior UTC receipt containing the exact predictions_sha256 for this file")
    if prediction_path.suffix==".jsonl":
        rows = [json.loads(line) for line in prediction_path.read_text().splitlines()]
    else:
        data = read(prediction_path)
        rows = data.get("rows") if isinstance(data,dict) else data
    registered = {r["photo"]:r["sha256"] for r in read(OUT/"images_only.json")}
    if not isinstance(rows,list) or len(rows)!=len(registered) or {r["photo"] for r in rows}!=set(registered):
        raise ValueError("All 22 registered photo IDs are required, including abstentions")
    methods = set(rows[0]["methods"])
    if not methods or methods & set(APPS):
        raise ValueError("Give every local method a non-commercial, unambiguous name")
    for r in rows:
        if "sha256" in r and r["sha256"]!=registered[r["photo"]]:
            raise ValueError("Local forecast source SHA differs from the registered RGB")
        if not isinstance(r["methods"],dict) or set(r["methods"])!=methods:
            raise ValueError("Every registered method must have predictions or explicit missing values for all 22 photos")
        for v in r["methods"].values():
            if not isinstance(v,dict) or not all(k in v for k in ("meal_g","meal_kcal")):
                raise ValueError("Each method must have meal_g and meal_kcal (or null)")
            if any(z is not None and (type(z) not in (int,float) or not math.isfinite(z) or z<0) for z in (v["meal_g"],v["meal_kcal"])):
                raise ValueError("Invalid negative or non-finite local quantity")
    return {r["photo"]:r["methods"] for r in rows},sorted(methods)


def energy_score(entries, systems, wanted):
    available = [r for r in entries if r["reference_kcal"] is not None]
    common = [r for r in available if all(r["energy"][k] is not None for k in wanted)]
    ref = [r["reference_kcal"] for r in common]
    stats = {s:output_stats([r["energy"][s] for r in common],ref) for s in systems}
    return {"photographs":len(entries),"published_energy_references":len(available),
            "available_by_system":{s:sum(r["energy"][s] is not None for r in available) for s in systems},
            "paired_n":len(common),"ids":[r["photo"] for r in common],"kcal":stats}


def paired(entries,local,app):
    result = energy_score(entries,(local,app),(local,app))
    subset = set(result["ids"])
    diffs = [abs(r["energy"][local]-r["reference_kcal"]) - abs(r["energy"][app]-r["reference_kcal"])
             for r in entries if r["photo"] in subset]
    return {**result,"local_minus_commercial_mae_kcal":mean(diffs) if diffs else None,
        "local_smaller":sum(d< -1.e-9 for d in diffs),"equal":sum(abs(d)<=1.e-9 for d in diffs),"commercial_smaller":sum(d>1.e-9 for d in diffs)}


def score(local,methods):
    receipt = read(TARGET/"source_receipt.json")
    if any(sha(ROOT/p)!=digest for p,digest in receipt["files_sha256"].items()):
        raise ValueError("Published source values or original assets changed")
    joined = []
    for r in read(TARGET/"reference_rows.json"):
        p = r["photo"]
        predictions = local[p]
        commercial = {app:r["products"][app]["reconstructed_app_kcal"] for app in APPS}
        joined.append({"photo":p,"case":r["printed_dish"],"panel":r["figure_slot"][0],"figure_slot":r["figure_slot"],
            "reference_kcal":r["source_reference_kcal"],"source_reference_kj":r["source_reference_kj"],
            "reference_g":r["reference_serving_g"],"serving_unit":r["s2_unit"],"serving_printed":r["s2_amount"],
            "energy":{**commercial,**{name:v["meal_kcal"] for name,v in predictions.items()}},
            "local_g":{name:v["meal_g"] for name,v in predictions.items()},
            "app_status":{app:r["products"][app]["status"] for app in APPS}})
    evaluation = {}
    for name,cases in (("all_22",joined),("single_panel_A",[r for r in joined if r["panel"]=="A"]),("mixed_panel_B",[r for r in joined if r["panel"]=="B"])):
        result = {"individual_energy_coverage":{s:energy_score(cases,(s,),(s,)) for s in (*APPS,*methods)},
            "each_local_vs_each_commercial":{m:{a:paired(cases,m,a) for a in APPS} for m in methods},
            "all_four_apps_plus_one_local":{m:energy_score(cases,(*APPS,m),(*APPS,m)) for m in methods},
            "all_four_apps_common":energy_score(cases,APPS,APPS)}
        evaluation[name]=result
    mass = {}
    for method in methods:
        mass[method] = {}
        for mode,rows in (("all_S2_gram_records",joined),("sensitivity_excluding_preparation_water_unspecified",[r for r in joined if r["figure_slot"]!="A21"])):
            valid_ref = [r for r in rows if r["reference_g"] is not None]
            valid = [r for r in valid_ref if r["local_g"][method] is not None]
            mass[method][mode] = {"photos":len(rows),"explicit_reference_g":len(valid_ref),"matched_n":len(valid),"ids":[r["photo"] for r in valid],
                "g":output_stats([r["local_g"][method] for r in valid],[r["reference_g"] for r in valid])}
    return joined,{"energy":evaluation,"local_mass_only":mass,"commercial_grams_available":False,
        "interpretation":"Unpublished cases and source N/A are excluded from the relevant numeric error and retained as explicit coverage. "
            "A published numeric zero remains zero. Paired errors use exactly each reported subset, one vote per source photo. "
            "This small, curated set does not support population or clinical accuracy claims; no population uncertainty interval is inferred."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--lock",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    local,methods = check_local(args.predictions,args.lock)
    joined,result = score(local,methods)
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/"paired_cases.json",joined)
    write(args.output/"metrics.json",result)
    write(args.output/"score_lock.json",{"image_lock_sha256":sha(OUT/"image_lock.json"),"source_receipt_sha256":sha(TARGET/"source_receipt.json"),
        "local_predictions_sha256":sha(args.predictions),"local_prediction_lock_sha256":sha(args.lock),"scoring_code_sha256":sha(Path(__file__)),
        "rows_sha256":sha(args.output/"paired_cases.json"),"metrics_sha256":sha(args.output/"metrics.json"),"images":len(joined),"local_methods":methods})
    print("Compared",len(joined),"registered photos for",len(methods),"local modes",flush=True)


if __name__=="__main__":
    main()
