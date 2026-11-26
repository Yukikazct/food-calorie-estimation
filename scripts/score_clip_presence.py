"""Score abstentions on actual ingredient additions, complete inventories, and similar absent names."""
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

from prepare_clip_named_portions import OUT as MASS, TRAIN, digest, read, write
from prepare_clip_presence import METHODS, OUT, RETENTIONS
from study_clip_presence import make_examples


def fraction(mask):
    return float(np.mean(mask)) if len(mask) else None


def area(positive,negative):
    a,b=len(positive),len(negative)
    if not a or not b:
        return None
    ranks=rankdata(np.r_[positive,negative],method="average")[:a]
    return float((ranks.sum()-a*(a+1)/2)/(a*b))


def class_rates(records,method,retention):
    positives=[r for r in records if r["kind"]=="positive"]
    result={"positive_count":len(positives),
            "declined_present":sum(r["decline"][retention][method] for r in positives)}
    result["false_decline_rate"]=result["declined_present"]/len(positives) if positives else None
    for kind in ("hard","random"):
        absent=[r for r in records if r["kind"]==kind]
        count=sum(r["decline"][retention][method] for r in absent)
        result[kind]={"absent_count":len(absent),"correct_decline":count,"missed_absence":len(absent)-count,
                      "correct_decline_rate":count/len(absent) if absent else None,
                      "auc":area([r["score"][method] for r in positives],[r["score"][method] for r in absent])}
    return result


def interval(records,retention,method):
    clusters=defaultdict(lambda:[0,0])
    for r in records:
        counts=clusters[r["component"]]
        counts[0]+=r["decline"][retention][method]
        counts[1]+=1
    if not clusters:
        return None
    by=np.array(list(clusters.values()))
    random=np.random.default_rng(3818).integers(0,len(by),(5000,len(by)))
    sums=by[random].sum(axis=1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist()


def added_stats(pairs):
    result={}
    for method in METHODS:
        before=np.array([r["before"]["score"][method] for r in pairs])
        after=np.array([r["after"]["score"][method] for r in pairs])
        branches={}
        for retention in map(str,RETENTIONS):
            absent=np.array([r["before"]["decline"][retention][method] for r in pairs],dtype=bool)
            present=np.array([r["after"]["decline"][retention][method] for r in pairs],dtype=bool)
            branches[retention]={"pairs":len(pairs),"earlier_absence_declined":int(absent.sum()),
                                 "later_present_wrongly_declined":int(present.sum()),
                                 "both_ends_correct":int((absent&~present).sum()),"both_ends_correct_rate":fraction(absent&~present)}
        result[method]={"after_score_increases":int((after>before).sum()),"identical_scores":int((after==before).sum()),
                        "thresholds":branches}
    return result


def collect(mode,rows,spec,training_text,pairs):
    all_names=spec["names"]
    records=[]; recon={}; fit_stats=[]; linked={r["photo"]:i for i,r in enumerate(rows)}
    names_index={n:i for i,n in enumerate(all_names)}
    lock=read(OUT/"predictions_lock.json")
    for tag,h in lock["fold_hashes"].items():
        if ("ordinary" in tag) != (mode=="ordinary"):
            continue
        notes=OUT/(tag+".json"); cfg=read(notes)
        path=OUT/(tag+".npz")
        assert digest(notes)==h and digest(path)==cfg["matrix_sha256"]
        with np.load(path,allow_pickle=False) as f:
            matrix=dict(f)
        indices=matrix["test"]; names=[all_names[i] for i in matrix["test_names"]]
        named={n:i for i,n in enumerate(names)}
        pairs_ix={int(index):j for j,index in enumerate(indices)}
        calnames=[all_names[i] for i in matrix["cal_names"]]
        fit_groups={rows[i]["validation_group"] for i in cfg["fit_photos"]}
        cal_groups={rows[i]["validation_group"] for i in matrix["cal"]}
        seen_groups={rows[i]["validation_group"] for i in indices}
        assert fit_groups.isdisjoint(cal_groups|seen_groups) and cal_groups.isdisjoint(seen_groups)
        if mode=="unseen":
            assert set(cfg["fit_names"]).isdisjoint(set(calnames)|set(names)) and set(calnames).isdisjoint(names)
        assert all(matrix[m].shape==(len(indices),len(names)) for m in METHODS)
        calibration=np.array([[n in rows[i]["grams"] for n in calnames] for i in matrix["cal"]])
        for retention in RETENTIONS:
            for m in METHODS:
                threshold=float(np.quantile(matrix["cal_"+m][calibration],1-retention,method="lower"))
                assert threshold==cfg["thresholds"][str(retention)][m]
        def lookup(j,n):
            scores={m:float(matrix[m][j,n]) for m in METHODS}
            decline={r:{m:scores[m]<thresholds[m] for m in METHODS} for r,thresholds in cfg["thresholds"].items()}
            return {"score":scores,"decline":decline}
        positive,hard,random=make_examples(rows,indices,names,training_text[matrix["test_names"]])
        for kind,jobs in (("positive",positive),("hard",hard),("random",random)):
            for j,n,matched in jobs:
                name=names[n]; ref=rows[indices[j]]
                assert (name in ref["grams"])==(kind=="positive")
                stats=lookup(j,n)
                grams=ref["grams"].get(name)
                adjacent=training_text[names_index[name]]@training_text[names_index[names[matched]]]
                ranks=sorted(ref["grams"],key=lambda c:(-ref["grams"][c],c))
                records.append(stats|{"kind":kind,"name":name,"photo":ref["photo"],"component":ref["validation_group"],
                                      "grams":grams,"rank":ranks.index(name)+1 if grams is not None else None,
                                      "cos_to_true":float(adjacent),"paired_name":names[matched]})
        for p in pairs:
            a,b=linked[p["before"]],linked[p["after"]]
            if a in pairs_ix and p["ingredient"] in named:
                assert b in pairs_ix and p["id"] not in recon
                n=named[p["ingredient"]]
                recon[p["id"]]=p|{"before":lookup(pairs_ix[a],n),"after":lookup(pairs_ix[b],n)}
        fit_stats.append({"tag":tag,"fit_positive_negative":cfg["n_positive_negative"],
                          "cal_positives":int(calibration.sum()),"thresholds":cfg["thresholds"]})
    assert set(recon)=={p["id"] for p in pairs}
    return records,list(recon.values()),fit_stats


def report(mode,records,added,calibration,visual):
    primary="0.95"
    positives=[r for r in records if r["kind"]=="positive"]
    assert len({(r["photo"],r["name"]) for r in positives})==len(positives)
    counts=Counter(r["name"] for r in positives)
    sources={name:[r for r in positives if r["name"]==name] for name in counts}
    ordinary=sorted(counts,key=lambda n:(-counts[n],n))[:10]
    per_name=[{"name":n,"positive_n":len(rs),"declined_while_present":sum(r["decline"][primary]["shared_logistic"] for r in rs),
               "false_decline_rate":fraction([r["decline"][primary]["shared_logistic"] for r in rs])}
              for n,rs in sources.items()]
    difficult=[r for r in records if r["kind"]=="hard" and r["cos_to_true"]>=.85]
    strata={"at_least_100g":[r for r in positives if r["grams"]>=100],
            "three_heaviest":[r for r in positives if r["rank"]<=3],
            "ten_most_frequent_recorded_names":[r for r in positives if r["name"] in ordinary],
            "high_semantic_similarity_absent_queries":difficult}
    details={k:{"queries":len(rs),"declined":sum(r["decline"][primary]["shared_logistic"] for r in rs),
                "decline_rate":fraction([r["decline"][primary]["shared_logistic"] for r in rs])}
             for k,rs in strata.items()}
    rp={ret:{m:class_rates(records,m,ret) for m in METHODS} for ret in map(str,RETENTIONS)}
    bands={kind:interval([r for r in records if r["kind"]==kind],primary,"shared_logistic") for kind in ("positive","hard","random")}
    reviews=read(OUT/"blind_review"/"observations.json")["reviews"]
    reviewed={r["id"]:r for r in reviews}
    clear=[r for r in added if reviewed.get(r["id"],{}).get("status")=="clearly_new_portion"]
    return {"query_population":dict(Counter(r["kind"] for r in records)),"results":rp,
        "shared_logistic_primary_cluster95_on_decline_rate":bands,
        "same_plate_addition_pairs":added_stats(added),"visually_clear_same_plate_pairs":added_stats(clear),
        "blind_review_count":len(reviewed),"visually_clear_count":len(clear),"positive_strata_and_similar_absence":details,
        "most_frequent_names":ordinary,"all_positive_names":sorted(per_name,key=lambda r:(-r["positive_n"],r["name"])),
        "threshold_calibrations":calibration}


def main():
    spec=read(OUT/"protocol.json"); rows=read(TRAIN/"train.json")
    pairs=read(OUT/"addition_pairs.json")["pairs"]
    em=np.load(MASS/"clip_text.npy",allow_pickle=False)
    modes={}
    for mode in ("ordinary","unseen"):
        records,adds,cal=collect(mode,rows,spec,em,pairs)
        modes[mode]=report(mode,records,adds,cal,True)
        write(OUT/(mode+"_addition_predictions.json"),adds)
        m=modes[mode]["results"]["0.95"]["shared_logistic"]
        print(mode,m,modes[mode]["same_plate_addition_pairs"]["shared_logistic"],flush=True)
    write(OUT/"results.json",{"protocol_sha256":digest(OUT/"protocol.json"),"predictions_lock":digest(OUT/"predictions_lock.json"),
                             "modes":modes})


if __name__=="__main__":
    main()
