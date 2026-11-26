"""Check sealed named portion estimates for independently sampled cafés and camera positions."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from prepare_named_rgb_mass import digest, read, write_new
from replay_referred_portion_prompt import parse
from study_named_mass_ensemble import OUT as FIT

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/raw/nutrition5k/metadata/ingredients_metadata.csv"
LOCAL = ROOT / "runs/nutrition5k_named_mass_single_rgb_v2"
ROLES = {
    "cafe2": ("nutrition5k_cafe2_external_v1","nutrition5k_cafe2_named_ensemble_v1",2),
    "side": ("nutrition5k_mixed_side_external_v1","nutrition5k_mixed_side_named_ensemble_v1",1),
}
BAND = ROOT / "runs/nutrition5k_named_ensemble_interval_v1"
SHARES = (0.,.25,.5,.75,1.)
SEED = 20261126
LEVEL = .80


def check(path, value):
    if digest(path) != value:
        raise ValueError(f"The recorded hash no longer matches {path}")


def fraction(a, b, w):
    if a is None:
        return b
    return a if b is None else (1.-w)*a+w*b


def combine_weight(rows):
    loss = {w:float(np.mean([abs(fraction(a,b,w)-y) for a,b,y,_ in rows])) for w in SHARES}
    best = min(loss, key=lambda k:(loss[k],-k))
    return best, loss


def freeze():
    BAND.mkdir(exist_ok=True)
    files = [Path(__file__), FIT / "protocol.json", FIT / "train_prompts.json", FIT / "train_oof_targets.json",
             META, LOCAL / "model.json", ROOT / "scripts/study_named_mass_ensemble.py", ROOT / "scripts/replay_referred_portion_prompt.py"]
    for data, run, _ in ROLES.values():
        files.extend(ROOT / "runs" / data / x for x in ("local_lock.json","eligibility.json","queries.json","independent_input_verification.json"))
        files.append(ROOT / "runs" / run / "protocol.json")
    write_new(BAND / "protocol.json",{
        "population":"Include every frozen known-name query, then report local-vocabulary intersection, unseen, and each of three weight-rank strata. An estimate can be absent; report its denominator separately, compare only paired predictions, and preserve the public-only fallback. Keep the two entirely new camera-A sessions separate for descriptive results.",
        "point":"Source-computed grams and same source ingredient kcal/g; no direct model-generated energy substituted. Errors/calibration summarized per named portion. Group bootstrap 10,000, fixed seed 20261126, unit capture session including all associated queries.",
        "interval":"Fixed 80% target for per-ingredient empirical coverage. Each method calibrates the absolute log error |log((g+1)/(prediction+1))| using at most 144 Cafe1 training-only examples in 48 connected groups, three per group. Use sorted residual rank ceil((n+1)*0.8) capped at n. For the ensemble only, estimate each calibration group's weight without that group, so its mass has no influence on its own weight. Report interval coverage and mean width in grams and kcal by multiplying bounds by the held ingredient's source kcal/g. Use the single public model interval on targets the local vocabulary does not cover and the local interval on a public refusal. These intervals have no guaranteed coverage under cross-cafeteria or camera shift.",
        "paired_differences":"For a pair keep rows where both estimates exist. Aggregate error numerators and target counts per session, resample all those sessions and redivide, rather than treating three targets as independent images. Report achieved 80% interval coverage with session intervals. Do not infer generality from the two fully unused camera-A sessions.",
        "input_hashes":{str(p.relative_to(ROOT)):digest(p) for p in files}
    })


def training():
    spec = read(BAND / "protocol.json")
    for p,h in spec["input_hashes"].items():
        check(ROOT / p,h)
    gen = read(FIT / "protocol.json")
    check(FIT / "train_prompts.json",gen["prompts"])
    check(FIT / "train_oof_targets.json",gen["targets"])
    selection = read(FIT / "selection.json")
    public_path = FIT / "train_public.jsonl"
    check(public_path,selection["training_predictions_sha256"])
    check(public_path,read(FIT / "train_public_lock.json")["journal"])
    responses = [json.loads(s) for s in public_path.read_text().splitlines()]
    jobs = read(FIT / "train_prompts.json")
    actual = read(FIT / "train_oof_targets.json")
    if [r["query_id"] for r in responses] != [j["query_id"] for j in jobs] or set(actual) != {j["query_id"] for j in jobs}:
        raise ValueError("Different training IDs across source files")
    rows = []
    for r in responses:
        key = actual[r["query_id"]]
        if parse(r["raw"]) != r["public_g"]:
            raise ValueError("Training Food-R1 grams disagree with its raw answer")
        rows.append((key["local"],r["public_g"],key["actual"],key["validation_group"]))
    weight, loss = combine_weight(rows)
    if weight != selection["public_fraction"] or not all(math.isclose(v,selection["train_portion_mae_g"][str(w)]) for w,v in loss.items()):
        raise ValueError("Independent weight selection differs from the frozen procedure")
    return weight, rows


def calibrate():
    weight, rows = training()
    groups = {g for _,_,_,g in rows}
    excluding = {g:combine_weight([row for row in rows if row[3] != g])[0] for g in sorted(groups)}
    radii = defaultdict(list)
    for local,pub,truth,g in rows:
        preds = {"local":local,"food_r1":pub,"ensemble":fraction(local,pub,excluding[g])}
        for m,value in preds.items():
            if value is not None:
                radii[m].append(abs(math.log((truth+1.)/(value+1.))))
    out = {}
    for m,values in radii.items():
        k = min(len(values),math.ceil((len(values)+1)*LEVEL))
        out[m] = {"eligible":len(values),"order_statistic":k,"log_radius":sorted(values)[k-1]}
    write_new(BAND / "calibration.json",{"fraction":weight,"training_groups":len(groups),"training_queries":len(rows),
              "leave_one_group_weight_counts":dict(Counter(excluding.values())),"bands":out,
              "selection_sha256":digest(FIT / "selection.json"),"public_train_sha256":digest(FIT / "train_public.jsonl"),
              "plan_sha256":digest(BAND / "protocol.json")})


def original_rows(key, number):
    with META.open(newline="") as stream:
        index = {int(r["id"]):r for r in csv.DictReader(stream)}
    needed = {v["photo"] for v in key.values()}
    source = META.with_name(f"dish_metadata_cafe{number}.csv")
    with source.open(newline="") as stream:
        matched = {r[0]:(line,r) for line,r in enumerate(csv.reader(stream),1) if r[0] in needed}
    records = {}
    for photo,(line,r) in matched.items():
        parts = []
        for start in range(6,len(r),7):
            code = int(r[start].split("_")[1])
            g = float(r[start+2])
            if g > 0:
                name = index[code]["ingr"].strip().casefold()
                if r[start+1].strip() and r[start+1].strip().casefold() != name:
                    raise ValueError("Conflicting source food name")
                parts.append((g,code,name,float(index[code]["cal/g"])))
        ordered = sorted(parts,key=lambda x:(-x[0],x[1]))[:3]
        if len({x[2] for x in ordered}) != 3:
            raise ValueError("Incomplete or repeated known-name truth")
        records[photo] = {n:(g,code,d,rank) for rank,(g,code,n,d) in enumerate(ordered,1)}
        checksum = sha256(json.dumps(r,separators=(",",":")).encode()).hexdigest()
        for v in (v for v in key.values() if v["photo"] == photo):
            if (v["grams"],v["ingredient_id"],v["kcal_per_g"],v["rank"]) != records[photo][v["name"]]:
                raise ValueError("Wrong source grams, rank, density, or ingredient ID")
            if number == 2:
                if v["row_sha256"] != checksum or v["label_source_line"] != line:
                    raise ValueError("Café 2 source row differs")
            elif v["label_cafe1_csv_line"] != line:
                raise ValueError("Camera-A source row differs")
    if set(records) != needed:
        raise ValueError("Missing official weighed row")


def locked_rows(role):
    data_name, output_name, cafe = ROLES[role]
    data, result = (ROOT / "runs" / x for x in (data_name,output_name))
    lock = read(result / "prediction_lock.json")
    local_lock = read(data / "local_lock.json")
    calib = read(BAND / "calibration.json")
    check(BAND / "protocol.json",calib["plan_sha256"])
    check(FIT / "selection.json",calib["selection_sha256"])
    check(FIT / "train_public.jsonl",calib["public_train_sha256"])
    check(data / "local_predictions.json",local_lock["local_payload_sha256"])
    check(result / "predictions.jsonl",lock["predictions_sha256"])
    check(result / "generation_plan.json",lock["plan_sha256"])
    plan = read(result / "generation_plan.json")
    if plan["public_fraction"] != calib["fraction"]:
        raise ValueError("Externally used mix differs from training-only selection")
    check(data / "queries.json",plan["cohort_sha256"])
    check(FIT / "selection.json",plan["selection_sha256"])
    jobs = read(data / "queries.json")
    predicted = [json.loads(s) for s in (result / "predictions.jsonl").read_text().splitlines()]
    local = {r["query_id"]:r for r in read(data / "local_predictions.json")}
    if [r["query_id"] for r in predicted] != [q["query_id"] for q in jobs] or len(predicted) != lock["queries"]:
        raise ValueError("Missing or out-of-order external predictions")
    if len(local) != len(jobs) or not set(local) == {q["query_id"] for q in jobs}:
        raise ValueError("Missing local predictions")
    spec = read(data / "eligibility.json")
    keypath = data / "answer_key/official.json"
    check(keypath,spec["private_key_sha256" if cafe==2 else "answer_key_sha256"])
    key = read(keypath)
    original_rows(key,cafe)
    if key.keys() != local.keys():
        raise ValueError("Answer key disagrees with photo and name targets")
    names = set(read(LOCAL / "model.json")["names"])
    rows = []
    for job,estimate in zip(jobs,predicted,strict=True):
        qid = job["query_id"]
        raw = local[qid]
        actual = key[qid]
        if any(estimate[k] != job[k] or raw[k] != job[k] for k in ("photo","group","target_name")):
            raise ValueError("Estimator rows have different targets")
        if (actual["photo"],actual["group"],actual["name"]) != (job["photo"],job["group"],job["target_name"]):
            raise ValueError("Source row has different target")
        g,h = estimate["local"],estimate["food_r1"]
        if g != raw["candidate"] or (g is not None) != (job["target_name"] in names):
            raise ValueError("Local estimate changed or coverage mismatch")
        if parse(estimate["raw"]) != h or fraction(g,h,calib["fraction"]) != estimate["ensemble"]:
            raise ValueError("Published or combined estimate disagrees with its raw source")
        record = {"query_id":qid, "photo":job["photo"],"group":job["group"], "name":actual["name"],
                  "rank":actual["rank"],"grams":actual["grams"],"kcal_per_g":actual["kcal_per_g"],
                  "known":g is not None, "strict_session":actual.get("strict_session",True),
                  "point":{"local":g,"name_median":raw["name_median"],"food_r1":h,"ensemble":estimate["ensemble"]},
                  "interval":{}}
        for method in ("local","food_r1","ensemble"):
            value = record["point"][method]
            if value is None:
                continue
            source = method
            if method == "ensemble":
                if g is None: source = "food_r1"
                elif h is None: source = "local"
            radius = calib["bands"][source]["log_radius"]
            record["interval"][method] = [max(0.,(value+1.)*math.exp(-radius)-1.),(value+1.)*math.exp(radius)-1.]
        rows.append(record)
    return rows, result, lock


def clustered(values, repeats=10_000):
    if not values:
        return {"n":0,"sessions":0,"point":None,"lo_hi":None}
    groups = defaultdict(list)
    for group,value in values:
        groups[group].append(value)
    ordered = [groups[g] for g in sorted(groups)]
    sums = np.array([sum(v) for v in ordered])
    sizes = np.array([len(v) for v in ordered])
    point = float(sums.sum()/sizes.sum())
    if len(ordered)<3:
        return {"n":int(sizes.sum()),"sessions":len(ordered),"point":point,"lo_hi":None}
    sampled = np.random.default_rng(SEED).integers(len(ordered),size=(repeats,len(ordered)))
    boot = sums[sampled].sum(1) / sizes[sampled].sum(1)
    return {"n":int(sizes.sum()),"sessions":len(ordered),"point":point,"lo_hi":np.quantile(boot,[.025,.975]).tolist()}


def summary(rows):
    methods = {}
    for m in ("local","name_median","food_r1","ensemble"):
        covered = [r for r in rows if r["point"][m] is not None]
        error = [(r["group"],r["point"][m]-r["grams"],r["kcal_per_g"]) for r in covered]
        absg = [abs(g) for _,g,_ in error]
        scores = {"covered":len(covered),"abstained":len(rows)-len(covered),
                  "mae_g":float(np.mean(absg)) if absg else None,
                  "bias_g":float(np.mean([g for _,g,_ in error])) if error else None,
                  "p90_abs_g":float(np.quantile(absg,.9)) if absg else None,
                  "weight_induced_kcal_mae":float(np.mean([abs(g)*d for _,g,d in error])) if error else None}
        interval = [r for r in covered if m in r["interval"]]
        if interval:
            widths = [r["interval"][m][1]-r["interval"][m][0] for r in interval]
            scores["band80"] = {"coverage":clustered([(r["group"],r["interval"][m][0] <= r["grams"] <= r["interval"][m][1]) for r in interval]),
                                "mean_width_g":float(np.mean(widths)),"mean_width_kcal":float(np.mean([w*r["kcal_per_g"] for w,r in zip(widths,interval)]))}
        methods[m] = scores
    paired = {}
    for a,b in (("ensemble","food_r1"),("local","food_r1"),("local","name_median"),("ensemble","local")):
        dgrams,dkcal = [], []
        for r in rows:
            x,y = r["point"][a],r["point"][b]
            if x is None or y is None:
                continue
            delta = abs(x-r["grams"])-abs(y-r["grams"])
            dgrams.append((r["group"],delta))
            dkcal.append((r["group"],delta*r["kcal_per_g"]))
        paired[a+"_minus_"+b] = {"abs_g":clustered(dgrams),"weight_induced_abs_kcal":clustered(dkcal)}
    return {"n":len(rows),"groups":len({r["group"] for r in rows}),"methods":methods,"pairs":paired}


def score(role):
    rows, out, lock = locked_rows(role)
    bins = {"all":rows,"supported":[r for r in rows if r["known"]],"unsupported":[r for r in rows if not r["known"]]}
    for rank in (1,2,3):
        bins[f"rank_{rank}"] = [r for r in rows if r["rank"] == rank]
        bins[f"supported_rank_{rank}"] = [r for r in bins[f"rank_{rank}"] if r["known"]]
    if role=="side":
        bins["strict_two_sessions"] = [r for r in rows if r["strict_session"]]
    metrics = {label:summary(group) for label,group in bins.items()}
    write_new(out / "independent_named_score_rows.json",rows)
    components = Counter("both" if r["point"]["local"] is not None and r["point"]["food_r1"] is not None
                         else "public_only" if r["point"]["food_r1"] is not None else "local_only" if r["point"]["local"] is not None
                         else "neither" for r in rows)
    write_new(out / "independent_named_score.json",{"prediction_sha256":lock["predictions_sha256"],
              "source_validated_targets":len(rows),"mix_component_counts":dict(components),
              "scored_rows_sha256":digest(out / "independent_named_score_rows.json"),
              "calibration_sha256":digest(BAND / "calibration.json"),"metrics":metrics})
    print(json.dumps(metrics["all"]["methods"],indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","calibrate","score"))
    cli.add_argument("role",nargs="?",choices=tuple(ROLES))
    cliargs = cli.parse_args()
    if cliargs.phase=="score":
        if not cliargs.role: cli.error("score requires a role")
        score(cliargs.role)
    elif cliargs.phase=="freeze":
        freeze()
    else:
        calibrate()
