"""Score the locked corrected singleton predictions and audit them against original weighed records."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from rebuild_nutrition5k_single_rgb_features import OUT, ROOT, SRC, stamp, digest, read, write_new
from score_nutrition5k_named_mass_share import compute, paired
from verify_nutrition5k_named_mass_share import verify_gold

ANSWERS = ROOT / "runs/food_r1_referred_ingredients_v1/nutrition5k_answers.json"
REFERENCE = ROOT / "runs/food_r1_official_mlx_bf16_v1"
METHODS = ("candidate","pool_24","food_r1","name_median","weighted_name_prior")


def score():
    lock = read(OUT / "single_rgb_lock.json")
    assert digest(OUT/"single_rgb_predictions.json") == lock["predictions_sha256"]
    assert digest(OUT/"prediction_lock.json") == lock["fit_lock_sha256"]
    cases = read(OUT / "single_rgb_predictions.json")
    answer = read(ANSWERS)
    assert digest(ANSWERS)==read(ANSWERS.parent/"protocol.json")["outputs_sha256"][ANSWERS.name]
    sources = REFERENCE/"predictions.jsonl"
    assert digest(sources)==read(REFERENCE/"result.json")["predictions_sha256"]
    r1 = {r["query_id"]:r for line in sources.read_text().splitlines() if (r:=json.loads(line))["query_id"] in answer}
    assert set(answer)==set(r1)=={r["query_id"] for r in cases}
    rows = []
    for r in cases:
        gold = answer[r["query_id"]]
        assert (r["name"],r["photo"])==(gold["name"].casefold(),gold["photo"])
        rows.append(r | {"food_r1":r1[r["query_id"]]["grams"],"grams":gold["grams"],"rank":gold["truth_mass_rank"],
                         "kcal_per_g":gold["kcal"]/gold["grams"]})
    report = {}
    for rank in (0,1,2,3):
        subset = [r for r in rows if rank in (0,r["rank"])]
        report[str(rank)] = {"queries":len(subset),"photos":len({r["photo"] for r in subset}),"sessions":len({r["group"] for r in subset}),
                             "metrics":compute(subset,METHODS),"paired_session_bootstrap":paired(subset,METHODS[1:])}
    write_new(OUT/"scored.json",rows)
    write_new(OUT/"result.json",{"scored_utc":stamp(),"model":lock["model"],"source_scope":"30 previously scored Nutrition5k official test photos; true singleton photo plus one designated name. Selection from corrected training folds only, correction undertaken after discovering batch contamination and seeing historical scores.",
              "ranked":report,"singleton_lock_sha256":digest(OUT/"single_rgb_lock.json"),
              "answers_sha256":digest(ANSWERS),"scored_sha256":digest(OUT/"scored.json"),"food_r1_sha256":digest(sources)})
    return rows


def audit():
    spec = read(OUT/"protocol.json")
    assert all(digest(ROOT/p)==h for p,h in spec["source_sha256"].items())
    fold_spec = read(SRC/"protocol.json")
    train = read(SRC/"train.json")
    answers = read(ANSWERS)
    verify_gold(train,answers)
    selection=read(OUT/"selection.json")
    ix_by_session={r["photo"]:r["group"] for r in read(SRC/"query.json")["photos"]}
    assert set(ix_by_session.values()).isdisjoint(r["group"] for r in train)
    oof=[]
    validation_sets=[]
    for i,components in enumerate(fold_spec["folds"]):
        path=OUT/f"fold_{i}.json"
        assert digest(path)==selection["fold_sha256"][i]
        f=read(path)
        fit={j for j,r in enumerate(train) if r["validation_group"] not in components}
        held=set(range(len(train)))-fit
        assert len(fit)==f["fit_n"] and len(held)==f["held_n"]
        validation_sets.append(held)
        assert set(f["fit_sessions"])=={train[j]["group"] for j in fit}
        assert set(f["held_sessions"])=={train[j]["group"] for j in held}
        assert set(f["fit_sessions"]).isdisjoint(f["held_sessions"])
        expected={(j,name,rank) for j in held if len(labels:=train[j]["grams"])>=3
                  for rank,name in enumerate(sorted(labels,key=lambda n:(-labels[n],n))[:3],1)}
        assert len(expected)==len(f["records"]) and expected=={(r["idx"],r["name"],r["rank"]) for r in f["records"]}
        for r in f["records"]:
            assert r["grams"]==train[r["idx"]]["grams"][r["name"]] and r["group"]==train[r["idx"]]["group"]
        oof+=f["records"]
    assert set.union(*validation_sets)==set(range(len(train))) and sum(map(len,validation_sets))==len(train)
    crit={}
    for m,statistics in selection["training_oof"].items():
        dual=[]
        for rank in (0,1,2,3):
            data=defaultdict(list)
            for r in oof:
                if rank in (0,r["rank"]):
                    data[r["group"]].append(abs(r[m]-r["grams"]) if m in r else abs(r["values"][m]-r["grams"]))
            group_avg = sum(sum(v)/len(v) for v in data.values())/len(data)
            flat_avg = sum(map(sum,data.values()))/sum(map(len,data.values()))
            stats=statistics["rank"][str(rank)]
            np.testing.assert_allclose([group_avg,flat_avg],[stats["session_mae"],stats["mae"]],rtol=0,atol=1e-9)
            if rank in (0,1):
                dual.append(group_avg)
            if rank==0:
                micro=flat_avg
        crit[m]=(sum(dual)/2,micro,m)
    assert min(crit,key=crit.get)==selection["best"]
    rows = read(OUT/"scored.json")
    result = read(OUT/"result.json")
    assert result["scored_sha256"]==digest(OUT/"scored.json") and result["singleton_lock_sha256"]==digest(OUT/"single_rgb_lock.json")
    sessions=sorted(set(ix_by_session.values()))
    assert len(sessions)==30
    rng=np.random.default_rng(261127)
    draws=rng.integers(0,len(sessions),(10000,len(sessions)))
    for position,report in result["ranked"].items():
        rank=int(position)
        ordered=[sorted((r for r in rows if r["group"]==g and rank in (0,r["rank"])),key=lambda r:r["rank"]) for g in sessions]
        assert all(len(items)==(1 if rank else 3) for items in ordered)
        matrix={}
        for method in METHODS:
            errors=np.array([[r[method]-r["grams"] for r in items] for items in ordered])
            kcal=np.array([[r["kcal_per_g"] for r in items] for items in ordered])
            matrix[method]=np.abs(errors)
            stat=report["metrics"][method]
            np.testing.assert_allclose([stat["mae_g"],stat["bias_g"],stat["p90_absolute_error_g"],stat["grams_induced_mae_kcal"]],
                [abs(errors).mean(),errors.mean(),np.percentile(abs(errors),90),(abs(errors)*kcal).mean()],rtol=0,atol=1e-10)
        for method,comparison in report["paired_session_bootstrap"].items():
            differences=(matrix["candidate"]-matrix[method]).mean(axis=1)
            ci=np.percentile(differences[draws].mean(axis=1),[2.5,97.5])
            np.testing.assert_allclose(comparison["ci95_g"],ci,rtol=0,atol=1e-10)
            np.testing.assert_allclose(comparison["candidate_minus_control_mae_g"],differences.mean(),rtol=0,atol=1e-10)
    verified={"verified_utc":stamp(),"selected":selection["best"],"source_weighed_train_rows":len(train),
              "original_weighed_query_targets":len(answers),"corrected_oof_combinations_checked":len(crit),
              "training_roles_rebuilt":4,"held_queries_scored":len(rows),"singleton_raw_photos":len(sessions),
              "recalculated_rank_reports":4,"recalculated_paired_bootstrap_intervals":16,"scoring_code_sha256":digest(Path(__file__)),
              "per_image_feature_receipt":read(OUT/"features.json"),"prediction_sha256":digest(OUT/"single_rgb_predictions.json")}
    write_new(OUT/"verification.json",verified)
    print(json.dumps({rank:{m:round(v["mae_g"],2) for m,v in r["metrics"].items()} for rank,r in result["ranked"].items()},ensure_ascii=False))


if __name__=="__main__":
    score()
    audit()
