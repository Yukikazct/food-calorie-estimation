"""Re-read original photographs and independently audit the frozen held-family outputs on CPU."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from transformers import AutoModel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.clip_named_mass import encode_names, predict_batch, scene_signature
from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_clip_named_portions import OUT, RGB, TRAIN, digest, read, write
from study_clip_named_portions import fit
from verify_nutrition5k_named_mass_share import check_folds


def check_queries(spec,train):
    names=set(spec["vocabulary"])
    folded=[set(g) for g in spec["name_folds"]]
    assert set.union(*folded)==names and sum(map(len,folded))==len(names)
    assert all(any(set(family)<=group for group in folded) for family in spec["lexical_families"])
    expected={(r["photo"],n) for r in train for n in r["grams"] if n in names}
    seen=set(); errors=defaultdict(list)
    clusters=defaultdict(list); absent=0
    by_photo={r["photo"]:r for r in train}
    for k,validation in enumerate(spec["photo_folds"]):
        fit_indices=[i for i,r in enumerate(train) if r["validation_group"] not in validation]
        for j,held_names in enumerate(folded):
            rec=read(OUT/f"scene{k}_unseen{j}.json")
            counted=Counter(n for i in fit_indices for n in train[i]["grams"] if n in names-held_names)
            assert sum(counted.values())==rec["n_fit_observations"]
            assert set(counted)==set(rec["fitted_names"]) and set(counted).isdisjoint(held_names)
            for q in rec["queries"]:
                photo,name=q["photo"],q["name"]
                ref=by_photo[photo]
                key=(photo,name)
                assert key in expected and key not in seen and name in held_names
                assert ref["validation_group"] in validation and q["presence"]=="recorded"
                assert all(x["name"] in counted for x in q["nearest"]) and name not in counted
                assert q["predictions"]["closed_name_median"] is None and len(q["nearest"])==4
                seen.add(key)
                actual=ref["grams"][name]
                for m,v in q["predictions"].items():
                    if v is not None:
                        errors[m].append(abs(v-actual))
                diff=abs(q["predictions"]["fixed_blend"]-actual)-abs(q["predictions"]["semantic_prior"]-actual)
                clusters[ref["validation_group"]].append(diff)
        absent+=sum(q["presence"]=="known_absent" and q["name"] not in by_photo[q["photo"]]["grams"]
                    for q in read(OUT/f"scene{k}_ordinary.json")["queries"])
    assert seen==expected and absent==len(train)
    report=read(OUT/"results.json")["modes"]["unseen"]["all"]
    for m,e in errors.items():
        assert abs(np.mean(e)-report["methods"][m]["mae_g"])<1e-8
    # Resample component indices in their first-observed prediction order to reproduce the fixed seed interval.
    groups=list(clusters)
    rng=np.random.default_rng(30402)
    means=[]
    totals={g:sum(v) for g,v in clusters.items()}
    lengths={g:len(v) for g,v in clusters.items()}
    for indices in rng.integers(len(groups),size=(5000,len(groups))):
        selected=[groups[i] for i in indices]
        means.append(sum(totals[g] for g in selected)/sum(lengths[g] for g in selected))
    ci=np.quantile(means,[.025,.975])
    np.testing.assert_allclose(ci,report["fixed_minus_reference"]["semantic_prior"]["component_resampling_95"],atol=1e-8)
    return {"positive_queries_uniquely_scored":len(seen),"eligible_ingredient_names":len(names),"masked_fold_fits":16,
            "weight_known_absent_audits":absent,"independent_mae_recalculations":len(errors),
            "paired_fixed_minus_text_component_resample_95":ci.tolist()}


def raw_photo_scenes(rows, encoder):
    features=[]
    for row in rows:
        path=ROOT/row["path"]
        assert digest(path)==row["image_sha256"]
        with Image.open(path) as img:
            with torch.inference_mode():
                tokens=encode_single_rgb_batch([img.convert("RGB")],encoder,"cpu",validate=True)
        features.append(scene_signature(tokens)[0])
    return np.stack(features)


def main():
    torch.set_num_threads(2)
    spec=read(OUT/"protocol.json")
    train=read(TRAIN/"train.json"); query=read(TRAIN/"query.json")
    _,split=check_folds(train,query["photos"],read(TRAIN/"protocol.json"))
    checked=check_queries(spec,train)
    names=spec["vocabulary"]
    table=np.load(OUT/"clip_text.npy",allow_pickle=False)
    sample=[0,len(names)//2,len(names)-1]
    fresh=encode_names([names[i] for i in sample])
    np.testing.assert_allclose(fresh,table[sample],atol=2e-5)
    model=dict(np.load(OUT/"model.npz",allow_pickle=False))
    encoder=AutoModel.from_pretrained(ROOT/"models/dinov2-small",local_files_only=True).eval()
    raw=raw_photo_scenes(query["photos"],encoder)
    cached=scene_signature(np.load(RGB/"query_tokens.npy",allow_pickle=False))
    max_feature=float(np.max(np.abs(raw-cached)))
    np.testing.assert_allclose(raw,cached,atol=.0003,rtol=0.)
    ids={r["photo"]:i for i,r in enumerate(query["photos"])}
    historical=read(OUT/"historical_predictions.json")
    pairs=[(ids[r["photo"]],names.index(r["name"])) for r in historical]
    vals=predict_batch(model,raw,names,table,pairs)
    differences=np.abs(vals["fixed_blend"]-[r["predictions"]["fixed_blend"] for r in historical])
    assert np.max(differences)<.1
    # Earlier outputs never provided a channel for this held name: refit one crossed fold from the legal triples.
    fold=read(OUT/"scene0_unseen0.json")
    chosen=fold["queries"][0]
    row=next(r for r in train if r["photo"]==chosen["photo"])
    training=np.array([i for i,r in enumerate(train) if r["validation_group"] not in spec["photo_folds"][0]])
    allowed=set(names)-set(spec["name_folds"][0])
    assert chosen["name"] not in allowed
    training_scenes=scene_signature(np.load(RGB/"train_tokens.npy",mmap_mode="r"))
    # Poison *every* withheld-name weight. A fitting step reading any would reject the non-finite value.
    poisoned=deepcopy(train); count=0
    for i in training:
        for target in poisoned[i]["grams"]:
            if target not in allowed:
                poisoned[i]["grams"][target]=float("nan")
                count+=1
    replay,n_fit=fit(poisoned,training_scenes,training,names,table,allowed)
    assert n_fit==fold["n_fit_observations"] and chosen["name"] not in replay["names"]
    actual_scene=raw_photo_scenes([row],encoder)
    result=predict_batch(replay,actual_scene,names,table,[(0,names.index(chosen["name"]))])
    assert abs(result["fixed_blend"][0]-chosen["predictions"]["fixed_blend"])<.1
    write(OUT/"verification.json",{"split":split,"held_family":checked,"known_name_text_reruns":len(sample),
        "max_clip_text_difference":float(np.max(np.abs(fresh-table[sample]))),"raw_historical_photos":len(raw),
        "raw_historical_queries":len(pairs),"max_cpu_vs_cached_scene_feature_difference":max_feature,
        "max_cpu_vs_cached_grams_difference":float(differences.max()),
        "one_strict_held_family_raw_image":{"photo":row["photo"],"name":chosen["name"],"masked_or_marker_training_weights_replaced_with_nan":count,
        "refit_legal_observations":n_fit,"sealed_prediction_g":chosen["predictions"]["fixed_blend"],
        "raw_cpu_prediction_g":float(result["fixed_blend"][0]),"source_measured_g":row["grams"][chosen["name"]]}})
    print("Verified",len(raw),"fresh images,",len(pairs),"historical queries;",len(training),"training scenes in poisoned-label replay.")


if __name__=="__main__":
    main()
