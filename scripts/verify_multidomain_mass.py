"""Verify frozen group partitions, weight usage, paired error metrics and trial predictions."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from prepare_dishseg_pilot import digest_file, write_json
from prepare_multidomain_mass import OUT, check_protocol, feature_path, read


def score(rows, masses):
    absolute_errors=[]
    groups=defaultdict(list)
    for row, estimate in zip(rows,masses,strict=True):
        error=abs(row["weighed"]-estimate)
        absolute_errors.append(error)
        groups[row["group"]].append(error)
    return (len(rows),len(groups),sum(absolute_errors)/len(rows),
            sum(sum(v)/len(v) for v in groups.values())/len(groups))


def compare_stats(rows, predicted, reported):
    independently=score(rows,predicted)
    expected=[reported[n] for n in ("n","patients","mae","patient_mae")]
    if not np.allclose(independently,expected,rtol=1e-10,atol=1e-10):
        raise ValueError("Recomputed held-out errors differ")


def has_plate(row):
    with np.load(feature_path(row),allow_pickle=False) as image:
        return bool(image["plate"].size)


def paired_group_changes(rows, field, seed):
    differences=defaultdict(list)
    for row in rows:
        target=row["weighed"]
        differences[row["group"]].append(abs(target-row["models"]["all"])-abs(target-row[field]))
    deltas=np.asarray([np.mean(v) for v in differences.values()])
    draws=np.random.default_rng(seed).choice(deltas,size=(2000,len(deltas)),replace=True).mean(axis=1)
    return {"baseline":field,"mean_change":float(deltas.mean()),
            "group_percentile_interval_95":np.quantile(draws,[.025,.975]).tolist(),
            "groups_with_lower_error":int(np.sum(deltas<0)),"group_count":len(deltas)}


def main(output):
    source=check_protocol()
    seen={}
    exact_files=set()
    by_key={}
    for photo in source:
        key=photo["key"]
        if photo["sha256"] in exact_files or seen.setdefault(photo["group"],photo["role"]) != photo["role"]:
            raise ValueError("Duplicate photo or split group")
        by_key[key]=photo
        exact_files.add(photo["sha256"])
    run,choice,calibration,final=(read(OUT/file) for file in ("model_protocol.json","selection.json",
            "calibration.json","held_out_metrics.json"))
    candidates=read(OUT/"development_metrics.json")["sweep"]
    best=min(candidates,key=lambda r:(not r["gate"],r["equal_domain_ratio"]))
    if best != choice["recipe"]:
        raise ValueError("Final coefficients did not originate from frozen development choice")
    for consumer,label,asset in ((choice,"development","development_metrics.json"),(choice,"protocol","model_protocol.json"),
                        (calibration,"selection","selection.json"),(final,"selection","selection.json"),(final,"calibration","calibration.json")):
        if consumer[label] != digest_file(OUT/asset):
            raise ValueError("Experiment stages have inconsistent signatures")
    rows=read(OUT/"held_out_predictions.json")
    located={r["key"] for r in source if r["role"] == "held_out" and has_plate(r)}
    if {r["key"] for r in rows} != located or len(rows) != len(located):
        raise ValueError("Paired hold-out predictions have missing or extra photos")
    held_out_counts=Counter()
    replay=[]
    changes={}
    for domain,reference in final["baselines"]["released_dfood_ellipse"].items():
        photos=[r for r in rows if r["domain"] == domain]
        held_out_counts[domain]=len(photos)
        for row in photos:
            meta=by_key[row["key"]]
            if row["weighed"]!=meta["grams"] or row["sha256"]!=meta["sha256"] or row["group"]!=meta["group"]:
                raise ValueError("Held-out reference label does not match source")
        compare_stats(photos,[r["prior"] for r in photos],reference)
        compare_stats(photos,[r["whole"] for r in photos],final["baselines"]["deployed_whole_paired"][domain])
        for arm,records in final["arms"].items():
            compare_stats(photos,[r["models"][arm] for r in photos],records[domain])
        changes[domain]=paired_group_changes(photos,"whole" if domain=="n5k" else "prior",42)
        covered=[]
        for row in photos:
            grams=row["models"]["all"]
            radius=calibration["radius"]*grams**.5
            expected=[max(0.,grams-radius),grams+radius]
            if not np.allclose(row["range"],expected,rtol=1e-11,atol=1e-11):
                raise ValueError("Empirical range differs from frozen calibration")
            covered.append(row["range"][0]<=row["weighed"]<=row["range"][1])
        if abs(sum(covered)/len(covered)-final["ranges"][domain]["coverage"])>1e-12:
            raise ValueError("Empirical coverage differs")
        replay.extend(sorted(photos,key=lambda r:sha256(r["sha256"].encode()).hexdigest())[:6])
    rep,power=run["kernels"][best["kernel"]]
    maximum=0.
    training={r["key"]:r["domain"] for r in source if r["role"] == "train" and has_plate(r)}
    for arm,domains in run["pools"].items():
        path=OUT/(arm+".npz")
        if digest_file(path)!=choice["models"][arm]:
            raise ValueError("Frozen weight file changed")
        with np.load(path,allow_pickle=False) as data:
            basis,coef,offset=data["basis"].astype(np.float64), data["alpha"], float(data["offset"])
            ids=data["ids"].tolist()
        expected={key for key,domain in training.items() if domain in domains}
        if set(ids)!=expected or len(ids)!=len(expected):
            raise ValueError("Wrong fit samples in model basis")
        for row in replay:
            with np.load(feature_path(by_key[row["key"]]),allow_pickle=False) as item:
                clip=item["clip"].astype(np.float64)
                blocks=[clip[0]]
                if rep == "dual":
                    dino=item["dino"].astype(np.float64)
                    blocks.extend([clip[1:].sum(axis=0)/16,dino[0],dino[1:].sum(axis=0)/16])
            unit=np.concatenate([block/np.linalg.norm(block) for block in blocks])/len(blocks)**.5
            similarity=np.asarray(basis @ unit).clip(-1,1)
            value=float(((1+similarity)/2)**power @ coef)
            value+=row["prior"]**.5 if best["target"]=="residual_sqrt" else offset
            estimate=np.clip(value,1.,5000.**.5)**2
            difference=abs(estimate-row["models"][arm])
            maximum=max(maximum,float(difference))
    # Replay matrix products in float64 independently of the original float32 encoder
    # similarity. Their roundoff can accumulate in the fitted kernel; keep tolerance
    # well below the one-gram display precision.
    if maximum>.10:
        raise ValueError(f"Independent predicted grams disagree: {maximum}")
    write_json(output,{"passed":True,"training_photos":len(training),"held_out_located":held_out_counts,
        "compared_weight_predictions":len(replay)*len(run["pools"]),"maximum_model_difference_grams":maximum,
        "descriptive_paired_group_bootstrap":changes,"decision":final["decision"],
        "held_out_metrics":digest_file(OUT/"held_out_metrics.json")})
    print("Verified", len(rows), "paired photos,",len(replay)*len(run["pools"]),
          "independent predictions, max grams difference",maximum,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"verification.json")
    main(parser.parse_args().output)
