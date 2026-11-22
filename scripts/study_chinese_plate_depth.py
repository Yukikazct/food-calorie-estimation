"""Choose a plate-size or monocular-depth correction on development before opening final data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_chinese_portion_menu import outputs, q80, report
from extract_chinese_plate_depth import EXPERIMENT
from foodcal.plate_correction import apply, fit
from prepare_chinese_portions import ROOT
from prepare_dishseg_pilot import digest_file, write_json
from train_chinese_portion_menu import STUDY, read, summarize

KINDS = ("geometry", "depth")
PENALTIES = (10, 100, 1000)


def protocol():
    return {"source_protocol":digest_file(STUDY / "protocol.json"), "features":digest_file(EXPERIMENT / "features.json"),
            "code":digest_file(Path(__file__)), "correction":digest_file(ROOT / "foodcal/plate_correction.py"),
            "scorer":digest_file(Path(__file__).with_name("evaluate_chinese_portion_menu.py")),
            "penalties":list(PENALTIES), "arms":["base",*KINDS],
            "fit":"Train only. Regress gram residual on log base grams plus (plate aspect, relative area) or 75 region/depth descriptors. One regressor per supported named food and one total regressor.",
            "select":"Development only. Prefer all-supported portions if any arm passes. Otherwise use the original development-selected subset. A correction must reduce base MAE by at least 5% with lower group-balanced MAE and pass all primary baseline gates. Choose qualifying correction with lowest MAE, else retain qualifying base. Presence is unchanged.",
            "final":"One preselected scope and arm per task. Use separate calibration participants for error radii. Final gate checks the same baseline gains and, if upgraded, the 5% gain over base. A failed task is withheld without switching models or dish lists."}


def load(key):
    data, out, stats, zero = outputs(STUDY, key)
    desc = np.stack([np.load(EXPERIMENT / "features" / (name+".npy")) for name in data["id"]])
    if desc.shape != (len(data["id"]), 75) or not np.isfinite(desc).all():
        raise ValueError("Invalid depth table")
    return data, out, stats, zero, desc


def fit_arm(train, kind, penalty):
    data, base, stats, _, descriptors = train
    labels = data["y"].numpy()
    total = fit(base[0], descriptors, data["total"], kind, penalty)
    parts = []
    for j, supported in enumerate(stats["supported"]):
        keep = labels[:, j] > 0
        correction = fit(base[1][keep,j], descriptors[keep], labels[keep,j], kind, penalty) if supported else None
        parts.append(correction)
    return {"total":total, "portion":parts}


def corrected(sample, arm):
    _, base, _, _, descriptors = sample
    total = apply(base[0], descriptors, arm.get("total"))
    grams = base[1].copy()
    if arm.get("portion"):
        for j, correction in enumerate(arm["portion"]):
            grams[:, j] = apply(base[1][:,j], descriptors, correction)
    return [total, grams, base[2]]


def improvement(model, other):
    return bool(model and other and model["mae"] <= .95*other["mae"] and model["patient_mae"] < other["patient_mae"])


def summary(sample, out, selected):
    data, _, stats, _, _ = sample
    overall = summarize(data, out, stats)
    subset = summarize(data, out, stats, selected)
    return {"total":overall["total"], "total_baselines":overall["total_baselines"],
            "all":overall["portion"], "all_baseline":overall["median_portion"],
            "selected":subset["portion"], "selected_baseline":subset["median_portion"]}


def eligible(scores, task):
    baselines = scores["total_baselines"].values() if task == "total" else [scores[task+"_baseline"]]
    return all(improvement(scores[task], other) for other in baselines)


def select_one(rows, scope):
    base = rows["base"]
    qualified = [name for name, scores in rows.items() if name != "base" and eligible(scores,scope)
                 and improvement(scores[scope],base[scope])]
    if qualified:
        return min(qualified, key=lambda name:rows[name][scope]["mae"])
    return "base" if eligible(base, scope) else None


def plan():
    write_json(EXPERIMENT / "protocol.json", protocol())


def calibrate():
    train = load("train")
    development = load("development")
    source_lock = read(STUDY / "locked.json")
    selected = source_lock["selected_dishes"]
    rows = {"base":summary(development, development[1], selected)}
    arms = {"base":{}}
    for kind in KINDS:
        for penalty in PENALTIES:
            name = f"{kind}_{penalty}"
            arms[name] = fit_arm(train, kind, penalty)
            rows[name] = summary(development, corrected(development,arms[name]), selected)
    choice = {"total":select_one(rows,"total"), "all":select_one(rows,"all")}
    scope = "all" if choice["all"] else "selected"
    portion = choice["all"] or select_one(rows,"selected")
    tasks = {"total":choice["total"],"portion":portion, "portion_scope":scope if portion else None,
             "presence":"base" if source_lock["development_gates"]["presence"] else None}
    model = {task:arms[arm][task] for task,arm in tasks.items() if task in ("total","portion") and arm not in (None,"base")}
    out = corrected(development,model)
    report(EXPERIMENT, "development", development[0],out,development[2],development[3],selected)
    calibration = load("calibration")
    total, grams, _ = corrected(calibration, model)
    data, _, stats, _, _ = calibration
    y = data["y"].numpy()
    good = (y>0)&np.asarray(stats["supported"])
    pooled = q80(np.abs(grams[good]-y[good]))
    radii = []
    for j in range(y.shape[1]):
        valid = y[:,j]>0
        specific = valid.sum() >= 20 and len(set(data["patient"][valid])) >= 3
        radii.append(q80(np.abs(grams[valid,j]-y[valid,j])) if specific else pooled)
    write_json(EXPERIMENT / "development_arms.json", rows)
    write_json(EXPERIMENT / "corrections.json", model)
    write_json(EXPERIMENT / "locked.json", {"tasks":tasks, "total_radius":q80(np.abs(data["total"]-total)),
               "portion_radius":radii,"selected_dishes":selected,"primary_lock":digest_file(STUDY/"locked.json"),
               "correction_sha256":digest_file(EXPERIMENT/"corrections.json"),"protocol_sha256":digest_file(EXPERIMENT/"protocol.json")})
    print(json.dumps(tasks))


def evaluate():
    locked = read(EXPERIMENT/"locked.json")
    if (digest_file(STUDY/"locked.json") != locked["primary_lock"]
            or digest_file(EXPERIMENT/"corrections.json") != locked["correction_sha256"]
            or digest_file(EXPERIMENT/"protocol.json") != locked["protocol_sha256"]):
        raise ValueError("Locked selection changed")
    sample = load("held_out")
    out = corrected(sample,read(EXPERIMENT/"corrections.json"))
    data, _, stats, zero, _ = sample
    results = report(EXPERIMENT,"held_out",data,out,stats,zero,locked["selected_dishes"],locked)
    scores = summary(sample,out,locked["selected_dishes"])
    base = summary(sample,sample[1],locked["selected_dishes"])
    tasks = locked["tasks"]
    passed = {}
    for task, scope in (("total","total"),("portion",tasks["portion_scope"])):
        arm = tasks[task]
        passed[task] = bool(arm and eligible(scores,scope) and (arm == "base" or improvement(scores[scope],base[scope])))
    passed["presence"] = bool(tasks["presence"] and results["gates"]["presence"])
    write_json(EXPERIMENT/"decision.json", {"development_choices":tasks, "passed":passed,
               "base":base,"chosen":scores,"lock_sha256":digest_file(EXPERIMENT/"locked.json")})
    print(json.dumps(passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","calibrate","evaluate"))
    args = parser.parse_args()
    features = EXPERIMENT / "features.json"
    if args.stage != "plan" and read(EXPERIMENT/"protocol.json") != protocol():
        parser.error("The depth study or sources changed")
    target = {"plan":"protocol.json","calibrate":"locked.json","evaluate":"held_out_metrics.json"}[args.stage]
    if (EXPERIMENT / target).exists():
        parser.error("This stage already exists")
    torch.set_num_threads(4)
    {"plan":plan,"calibrate":calibrate,"evaluate":evaluate}[args.stage]()
