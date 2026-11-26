"""Compare the fixed author's native raw grams with production HTTP grams on identical FPB truth rows."""

import argparse
import ast
from collections import Counter
from pathlib import Path

import numpy as np

from audit_direct_vlm_fpb_test import label_blobs, signature
from prepare_fpb_instance_mass import source_group
from prepare_fpb_official_test_replay import OUT as NATIVE, ROOT, read, rows_by_role, seal, sha256
from score_fpb_official_test_native import annotations, bootstrap_groups
from study_fpb_detected_mass import match

OUT = ROOT / "runs/fpb_official_test_paired_v1"
WEB = ROOT / "runs/fpb_official_test_web_v1"
PROTOCOL_SHA = "7fc8c005924fedf7f1fc4bcf671564c3df64489cb8f2a39ddef20321f8a34ba2"
PROJECT_MANIFEST = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"


def digest(path):
    return sha256(path.read_bytes())


def protocol(out):
    path = out/"protocol.json"
    if digest(path) != PROTOCOL_SHA:
        raise ValueError("The prospective comparison protocol changed")
    scope = out/"dependency_scope.json"
    if digest(scope) != "ec7bd4b784603d95826b5e034b2566ee5fcc0621c9025b057f239a698754b778":
        raise ValueError("Helper metadata changed")
    helpers = read(scope)["helper_sha256"]
    for key,expected in read(path)["prior_hashes"].items():
        if digest(ROOT/key) == expected:
            continue
        if key not in helpers:
            raise ValueError(f"Registered file differs from before scoring: {key}")
        src = (ROOT/key).read_text()
        actual = {n.name:sha256(ast.get_source_segment(src,n).encode()) for n in ast.parse(src).body
                  if isinstance(n,ast.FunctionDef) and n.name in helpers[key]}
        if actual != helpers[key]:
            raise ValueError(f"Registered calculation helpers changed: {key}")


def membership(out):
    import json
    protocol(out)
    files,_ = rows_by_role()
    labels = label_blobs(row[2] for records in files.values() for row in records)
    pointers = label_blobs(row[1] for records in files.values() for row in records)
    sampled = {Path(r["image_source"]).name for line in PROJECT_MANIFEST.read_text().splitlines()
               if (r:=json.loads(line))["split"] in {"train","val"}}
    keys = {}
    for role,rows in files.items():
        for name,blob,annotation in rows:
            pointer = pointers[blob].decode("ascii").splitlines()
            prefix = "oid sha256:"
            if len(pointer)!=3 or not pointer[1].startswith(prefix):
                raise ValueError("Invalid original LFS identity")
            keys[role,name] = (source_group(name),pointer[1][len(prefix):],signature(labels[annotation]))
    def lookup(keyset):
        return [{t[i] for t in keyset if t[i] is not None} for i in range(3)]
    priors = {
        "project_train_val":lookup([t for (r,n),t in keys.items() if r=="train" and n in sampled]),
        "official_train":lookup([t for (r,_),t in keys.items() if r=="train"]),
        "official_train_val":lookup([t for (r,_),t in keys.items() if r in {"train","val"}])}
    if not sampled <= {n for (r,n) in keys if r=="train"}:
        raise ValueError("Project image did not originate in the official training split")
    targets = {r["photo"]:r for r in read(NATIVE/"targets.json")}
    images = read(NATIVE/"images.json")
    cons = bootstrap_groups(images, targets, labels)
    membership_rows = []
    totals = Counter()
    for photo in images:
        name = photo["photo"]
        tier,rgb,vector = keys["test",name]
        if rgb!=photo["lfs_sha256"] or tier!=targets[name]["group"]:
            raise ValueError("Rebuilt source identity differs from the manifest")
        identity=(tier,rgb,vector)
        hits = {k:[v is not None and v in column for v,column in zip(identity,library,strict=True)] for k,library in priors.items()}
        linked = {k:any(v) for k,v in hits.items()}
        subsets = ["all_official"]
        if tier is None:
            subsets.append("missing_portion_tier_all")
        if linked["official_train"]:
            subsets.append("official_train_link_all")
        if not linked["project_train_val"]:
            subsets.extend(["project_train_val_unlinked","project_unlinked_missing_tier" if tier is None else "project_unlinked_known_portion_tier",
                "project_unlinked_hits_official_train" if linked["official_train"] else "project_unlinked_no_official_train_link",
                "project_unlinked_hits_official_train_or_val" if linked["official_train_val"] else "project_unlinked_no_official_train_or_val_link"])
        totals.update(subsets)
        membership_rows.append({"photo":name,"rgb":rgb,"source_tier":tier,"has_complete_weight_vector":vector is not None,
                                "bootstrap_group":list(cons[name]) if cons[name][0]!="weights" else ["weights",str(cons[name][1])],
                                "hits_group_rgb_vector":hits,"strata":subsets})
    if totals["all_official"]!=2196 or totals["project_train_val_unlinked"]!=413 or totals["project_unlinked_no_official_train_or_val_link"]!=18:
        raise ValueError("Reconstructed identity strata differ from the prior inventory")
    seal(out/"identity_rows.json",membership_rows)
    seal(out/"identity_lock.json",{"protocol":PROTOCOL_SHA,"rows_sha256":digest(out/"identity_rows.json"),
                                  "paths_by_stratum":dict(totals),"group_rule":"bootstrap_groups from registered scorer"})
    print(dict(totals),flush=True)


def sealed_predictions(folder, rgb):
    lock = read(folder/"prediction_lock.json")
    idx = folder/"prediction_digests.json"
    if digest(idx)!=lock["index_sha256"] or lock["photos"]!=2196 or lock["unique_images"]!=len(rgb):
        raise ValueError(f"Missing or incomplete prediction seal: {folder}")
    keys=read(idx)
    if set(keys)!=rgb:
        raise ValueError("An RGB is missing or unexpected")
    if folder==NATIVE:
        if digest(folder/"predictor_lock.json")!=lock["predictor_sha256"]:
            raise ValueError("Wrong upstream predictor revision")
    else:
        for key,field in (("official_paths","paths_sha256"),("plan","plan_sha256"),("response_digests","responses_sha256")):
            if digest(folder/(key+".json"))!=lock[field]:
                raise ValueError("Invalid HTTP source or response lock")
    return keys


def score_one(truth, records, field):
    boxes=records["regions"]
    grams=[r[field] for r in boxes]
    if any(value is not None and (type(value) not in (float,int) or not np.isfinite(value)) for value in grams):
        raise ValueError("Non-finite model output")
    center_fit={}
    center_seen=set()
    wrong=reused=0
    centers=np.array([r["bbox_xyxy"] for r in boxes],dtype=float).reshape(-1,2,2).mean(axis=1)
    for i,t in enumerate(truth):
        if t["raw_g"]==-1 or not len(centers):
            continue
        distance=np.linalg.norm(centers-t["center"],axis=1)
        j=int(distance.argmin())
        if distance[j]<50 and grams[j] is not None:
            center_fit[i] = (j,grams[j],abs(grams[j]-t["raw_g"]))
            reused+=int(j in center_seen)
            wrong+=int(boxes[j]["source_class_id"]!=t["source_class_id"])
            center_seen.add(j)
    strict_fit={}
    pairs=match(truth,boxes)
    assigned={p["guess"] for p in pairs}
    unknown=0
    for p in pairs:
        i,j=p["truth"],p["guess"]
        if truth[i]["raw_g"]>0 and grams[j] is not None:
            strict_fit[i]=(j,grams[j],abs(grams[j]-truth[i]["raw_g"]))
        elif truth[i]["raw_g"]<=0 and grams[j] is not None:
            unknown+=1
    missed=[t["raw_g"] for i,t in enumerate(truth) if t["raw_g"]>0 and i not in strict_fit]
    spurious=[abs(g) for j,g in enumerate(grams) if g is not None and j not in assigned]
    parts={"matches_abs_g":sum(v[2] for v in strict_fit.values()),"missed_grams":sum(missed),"spurious_grams":sum(spurious)}
    return {"center":center_fit,"strict":strict_fit,"abs_inclusive":sum(parts.values()),"error_parts":parts,"counts":{
        "detections":len(grams),"with_grams":sum(g is not None for g in grams),"no_detections":int(not boxes),
        "wrong_class_center_hits":wrong,"reused_center_predictions":reused,"strict_missed_positive":len(missed),
        "strict_spurious_estimates":len(spurious),"strict_match_to_unknown_grams":unknown,
        "strict_geometry_only_missing_grams":sum(grams[p["guess"]] is None for p in pairs)}}


def metric(totals,draws,den,a,b):
    g=totals[:,den]>0
    n,ra,rb=totals[:,[den,a,b]].sum(axis=0)
    rows=draws[:,den]>0
    result={"denominator":int(n),"contributing_groups":int(g.sum()),"cohort_groups":len(g),"unscorable_draws":int((~rows).sum())}
    if n:
        result.update(native_raw_g=ra/n,web_fused_g=rb/n,web_minus_native_g=(rb-ra)/n)
        result["paired_group_ci95_g"]=(np.quantile((draws[rows,b]-draws[rows,a])/draws[rows,den],[.025,.975]).tolist() if g.sum()>1 else None)
    return result


def results(rows):
    # Records always refer to the full physical grouping, even in a restricted stratum.
    keys=sorted(set(r["group"] for r in rows))
    index={k:i for i,k in enumerate(keys)}
    sums=np.zeros((len(keys),12))
    totals=Counter()
    arms={mode:Counter() for mode in ("native_raw","web_fused")}
    pairs_by_measure={"center":[],"strict":[]}
    for r in rows:
        data=sums[index[r["group"]]]
        totals.update({"files":1,"positive_portions":r["positive"],"unknown_portions":len(r["truth"])-r["positive"],
                       "all_portions_weighed_files":int(r["complete"])})
        for arm in arms:
            arms[arm].update(r[arm]["counts"])
            arms[arm].update(r[arm]["error_parts"])
            arms[arm]["total_center_cost"]+=sum(v[2] for v in r[arm]["center"].values())
            arms[arm]["total_strict_cost"]+=sum(v[2] for v in r[arm]["strict"].values())
        for which,(score,offset) in enumerate((("center",0),("strict",3))):
            a,b=[r[arm][score] for arm in arms]
            shared=sorted(a.keys()&b.keys())
            legal=sum(t!=-1 if score=="center" else t>0 for t in r["truth"])
            totals.update({score+"_common":len(shared),score+"_native_only":len(a)-len(shared),score+"_web_only":len(b)-len(shared),
                           score+"_neither":legal-len(a.keys()|b.keys())})
            for arm,count in zip(arms,(len(a),len(b)),strict=True):
                arms[arm][score+"_hits"]+=count
            data[offset:offset+3] += [len(shared),sum(a[i][2] for i in shared),sum(b[i][2] for i in shared)]
            pairs_by_measure[score].extend(r["truth"][i] for i in shared)
        costs=[r["positive"],r["native_raw"]["abs_inclusive"],r["web_fused"]["abs_inclusive"]]
        data[6:9]+=costs
        if r["complete"]:
            data[9:12]+=costs
    rng=np.random.default_rng(20261126)
    # Chunk the paired group bootstrap to avoid allocating the cohort x all draws x 12 array at once.
    draws=np.concatenate([sums[rng.integers(len(keys),size=(250,len(keys)))].sum(1) for _ in range(40)])
    metrics={k:metric(sums,draws,o,o+1,o+2) for k,o in (("common_center",0),("common_strict",3),
        ("all_positive_including_misses_and_extras",6),("only_fully_weighed_files_including_misses_and_extras",9))}
    y=pairs_by_measure["center"]
    if y:
        t=metrics["common_center"]
        t.update(truth_min_g=min(y),truth_max_g=max(y),truth_span_g=max(y)-min(y))
        if max(y)>min(y):
            t.update(native_normalized=t["native_raw_g"]/(max(y)-min(y)),web_normalized=t["web_fused_g"]/(max(y)-min(y)))
    for v in arms.values():
        for k in ("center","strict"):
            hits=v[k+"_hits"]
            v[k+"_coverage"]=hits/totals["positive_portions"] if totals["positive_portions"] else None
            v[k+"_own_hits_mae_g"]=v["total_"+k+"_cost"]/hits if hits else None
    return {"counts":dict(totals),"own_coverage":{k:dict(v) for k,v in arms.items()},"metrics":metrics}


def score(out):
    protocol(out)
    if digest(out/"identity_rows.json")!=read(out/"identity_lock.json")["rows_sha256"]:
        raise ValueError("Cohort identities were not frozen independently")
    images=read(NATIVE/"images.json")
    tgt={r["photo"]:r for r in read(NATIVE/"targets.json")}
    ids={r["photo"]:r for r in read(out/"identity_rows.json")}
    rgb={r["lfs_sha256"] for r in images}
    seals=[sealed_predictions(p,rgb) for p in (NATIVE,WEB)]
    blobs=label_blobs(t["label_blob"] for t in tgt.values())
    group=bootstrap_groups(images,tgt,blobs)
    outputs=[]
    for im in images:
        name,key=im["photo"],im["lfs_sha256"]
        forecast=[]
        for folder,receipt in zip((NATIVE,WEB),seals,strict=True):
            file=folder/"predictions_by_sha256"/(key+".json")
            if digest(file)!=receipt[key]:
                raise ValueError("Sealed output was modified")
            f=read(file)
            if f["rgb_sha256"]!=key:
                raise ValueError("Prediction attached to wrong RGB")
            forecast.append(f)
        a,b=forecast
        if (a["width"],a["height"])!=(b["width"],b["height"]):
            raise ValueError(f"Dimensions differ between pipelines for {name}")
        raw=blobs[tgt[name]["label_blob"]]
        if sha256(raw)!=tgt[name]["label_sha256"]:
            raise ValueError("Original source labels changed")
        truth=annotations(raw,a["width"],a["height"])
        actual=[t["raw_g"] for t in truth]
        if any(v!= -1 and v<=0 for v in actual):
            raise ValueError("Annotation no longer suits both fixed denominators")
        outputs.append({"photo":name,"sha":key,"group":str(group[name]),"strata":ids[name]["strata"],"truth":actual,
                        "positive":sum(g>0 for g in actual),"complete":all(g>0 for g in actual),
                        "native_raw":score_one(truth,a,"raw_g"),"web_fused":score_one(truth,b,"fused_g")})
    categories=[k for k in read(out/"identity_lock.json")["paths_by_stratum"]]
    scores={k:results([r for r in outputs if k in r["strata"]]) for k in categories}
    # JSON object IDs are strings on disk; convert for idempotent per-truth-row evidence.
    for r in outputs:
        for arm in ("native_raw","web_fused"):
            for method in ("center","strict"):
                r[arm][method]={str(i):list(v) for i,v in r[arm][method].items()}
    seal(out/"per_file_outcomes.json",outputs)
    seal(out/"results.json",scores)
    seal(out/"score_lock.json",{"source_script":digest(Path(__file__)),"protocol":PROTOCOL_SHA,
                               "native_prediction_lock":digest(NATIVE/"prediction_lock.json"),
                               "web_prediction_lock":digest(WEB/"prediction_lock.json"),
                               "identities":digest(out/"identity_rows.json"),
                               "per_file":digest(out/"per_file_outcomes.json"),"results":digest(out/"results.json")})
    for k,s in scores.items():
        print(k,s["counts"]["files"],s["metrics"]["common_center"].get("web_minus_native_g"),
              s["metrics"]["common_strict"].get("web_minus_native_g"),s["metrics"]["all_positive_including_misses_and_extras"].get("web_minus_native_g"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("membership","score"))
    cli.add_argument("--output",type=Path,default=OUT)
    args=cli.parse_args()
    (membership if args.step=="membership" else score)(args.output)
