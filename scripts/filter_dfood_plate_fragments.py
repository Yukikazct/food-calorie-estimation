"""Filter model representatives by connected components of repeated food foregrounds."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from audit_dfood_plate_reuse import CLEAN, FEATURES, OUT, digest, read, save_json
from prepare_dfood_weighed_masks import OUT as RICE

PRIORITY = ("held_out", "calibration", "development", "train")


def filter_components(preview, *, primary_only=False, apparatus_sensitivity=False):
    if sum((preview,primary_only,apparatus_sensitivity))>1:
        raise ValueError("Choose one interim summary")
    info = read(OUT/"source.json")
    ext = read(OUT/"exhaustive_extension.json")
    if digest((OUT/"protocol.json").read_bytes()) != ext["parent_protocol_sha256"]:
        raise ValueError("Extended source selection changed")
    if info["script_sha256"] != digest((Path(__file__).with_name("audit_dfood_plate_reuse.py")).read_bytes()):
        raise ValueError("Foreground matching source differs")
    selected = info["allocated"]
    broad_only=preview or primary_only or apparatus_sensitivity
    names = sorted(set(info["valid"]) | set(info["missing"]))
    if set(selected)-set(info["valid"]) or set(selected.values()) != set(PRIORITY):
        raise ValueError("Representatives are missing or invalid")
    parent = {k:k for k in names}
    kinds = Counter()
    def root(k):
        while parent[k]!=k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def connect(a,b,kind):
        ra,rb = root(a),root(b)
        if ra!=rb:
            parent[max(ra,rb)] = min(ra,rb)
        kinds[kind] += 1
    exact = {}
    for n in names:
        path = FEATURES/(n+".npz")
        if path.exists():
            with np.load(path) as payload:
                sha = str(payload["source_sha"])
            if sha in exact:
                connect(n,exact[sha],"identical_source_sha")
            else:
                exact[sha] = n
    for a,b in info["preverified_fragment_pairs"]:
        connect(a,b,"prior_silhouette_manual")
    decisions = read(OUT/"direct_visual_checks/decisions.json")
    if decisions["hit_file_sha256"] != digest((OUT/"allocated_hits.jsonl").read_bytes()):
        raise ValueError("Manual crop review differs from direct evidence")
    direct = {tuple(v["ids"]):v["status"] for v in decisions["pairs"].values()}
    reported = {}
    stages = ("allocated","global") if preview else ("allocated","global","remainder")
    for stage in stages:
        path = OUT/(stage+"_hits.jsonl")
        counters = Counter()
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                a,b=r["ids"]
                counters["matches_retrieved"]+=1
                corr=r["median_patch_correlation"]
                good=r["patches_above_0.65"]
                if stage == "allocated":
                    classification=direct[a,b]
                    if classification!="distinct":
                        connect(a,b,"direct_"+classification)
                        counters[classification]+=1
                elif r["strong"] and corr>=.75 and good>=9:
                    if broad_only:connect(a,b,stage+"_provisional_registration")
                    counters["geometric_and_photometric"]+=1
                elif corr>=.60 and good>=5:
                    if broad_only:connect(a,b,stage+"_provisional_quarantine")
                    counters["quarantined"]+=1
        reported[stage] = {"hit_sha256":digest(path.read_bytes()), **counters}
    if reported["allocated"]["matches_retrieved"] != len(direct):
        raise ValueError("Some direct candidate pairs lack visual decisions")
    extra_counts = {}
    if not preview and not primary_only:
        extra_dir=OUT/"higher_resolution"
        extra_plan=read(extra_dir/"protocol.json")
        if extra_plan["original_protocol_sha256"]!=ext["parent_protocol_sha256"]:
            raise ValueError("Supplementary audit uses another set of inputs")
        for stage in extra_plan["stages"]:
            path=extra_dir/(stage+"_hits.jsonl")
            cov=read(extra_dir/(stage+"_coverage.json"))
            if cov["hit_file_sha256"]!=digest(path.read_bytes()):
                raise ValueError("Incomplete higher-resolution audit")
            additions=0
            for ln in path.read_text().splitlines():
                r=json.loads(ln)
                a,b=r["ids"]
                if (r["median_patch_correlation"]>=.60 and r["patches_above_0.65"]>=5
                        and direct.get((a,b))!="distinct"):
                    if broad_only:connect(a,b,"higher_resolution_provisional_quarantine")
                    additions+=1
            extra_counts[stage]={**cov,"qualifying_or_quarantined_links":additions}
    food_evidence={}
    if not broad_only:
        codes={r["id"]:{p["food_id"] for p in r["portions"]} for r in read(CLEAN)}
        verified={read(path)["nutr"] for path in (RICE/"verified").glob("*.json")}
        mask_dir=OUT/"foreground_only"
        foreground_candidates={}
        for px in (480,700):
            path=mask_dir/(str(px)+"_food_hits.jsonl")
            cov=read(mask_dir/(str(px)+"_coverage.json"))
            if cov["matched_file_sha256"]!=digest(path.read_bytes()):
                raise ValueError("Food-only match receipt changed")
            food_evidence[str(px)]=cov
            for ln in path.read_text().splitlines():
                r=json.loads(ln);pair=tuple(r["ids"])
                foreground_candidates[pair]=foreground_candidates.get(pair,False) or r["strong"]
        for (a,b),strong in sorted(foreground_candidates.items()):
            if direct.get((a,b))=="distinct" or not codes[a].intersection(codes[b]):
                continue
            # Unannotated single dishes sometimes sit directly on decorated scale pans.
            # They cannot mediate mixed-meal identities from a color mask alone.
            if any(len(codes[k])==1 and k not in verified for k in (a,b)):
                continue
            connect(a,b,"food_patch_strong" if strong else "food_patch_quarantined")
        food_evidence["mask_audit_sha256"]=digest((mask_dir/"food_mask_audit.json").read_bytes())
        food_evidence["foreground_protocol_sha256"]=digest((mask_dir/"protocol.json").read_bytes())
        food_evidence["final_policy_sha256"]=digest((mask_dir/"join_policy.json").read_bytes())
        food_evidence["matched_unique_pairs_before_source_eligibility"]=len(foreground_candidates)
    all_clusters=defaultdict(list)
    for n in names:
        all_clusters[root(n)].append(n)
    components = defaultdict(list)
    for n in selected:
        components[root(n)].append(n)
    surviving={role:[] for role in PRIORITY}
    overlap_rows=[]
    touched=Counter()
    for label, cluster in sorted(components.items()):
        keep = min(cluster,key=lambda k:(PRIORITY.index(selected[k]),k))
        surviving[selected[keep]].append(keep)
        if len(cluster)>1:
            roles = {selected[k] for k in cluster}
            touched["multiple_representatives"]+=1
            touched["mixed_roles"]+=len(roles)>1
            overlap_rows.append({"source_component":label,"kept":keep,"excluded":sorted(set(cluster)-{keep}),"roles":sorted(roles)})
    for role in PRIORITY:
        surviving[role].sort()
    kept = sum((surviving[r] for r in PRIORITY),[])
    if len({root(k) for k in kept})!=len(kept):
        raise ValueError("A visual component entered the model twice")
    result={
        "method":"dfood_plate_fragment_components_v1","component_disjoint":True,
        "preview":broad_only,"original_clean_photos":len(names),"verified_dishware_crops":len(info["valid"]),
        "original_representatives":len(selected),"retained_representatives":len(kept),
        "checked_pairs":sum([info["planned_global_pairs"],info["planned_exhaustive_allocation_pairs"]] + ([] if preview else [ext["additional_exhaustive_pairs"]])),
        "original_role_counts":dict(Counter(selected.values())), "retained_role_counts":{k:len(v) for k,v in surviving.items()},
        "scope":"Apparatus-sensitive comparisons are retrieval proposals. Final mixed-meal graph uses reviewed direct food links and food-masked local registration in both images with shared source food identities. Color-only unannotated single-dish photos cannot bridge mixed meals. Finite feature checks may miss other repeated servings.",
        "all_source_components":len(all_clusters),"largest_source_component_images":max(map(len,all_clusters.values())),
        "source_components_with_a_representative":len(components),"component_counts":dict(touched),
        "evidence":reported,"higher_resolution_evidence":extra_counts,"food_only_evidence":food_evidence,"link_types":dict(kinds),
        "direct_decisions_sha256":digest((OUT/"direct_visual_checks/decisions.json").read_bytes()),
        "source_index_sha256":digest((OUT/"source.json").read_bytes()),
        "protocol_sha256":digest((OUT/"protocol.json").read_bytes()),
        "extension_sha256":digest((OUT/"exhaustive_extension.json").read_bytes()),
        "retained":surviving, "conflicting_representative_groups":overlap_rows,
    }
    if not preview and result["checked_pairs"] != ext["all_pairs"]:
        raise ValueError("Incomplete all-pairs scan")
    filename = ("component_preview.json" if preview else "component_primary_only.json" if primary_only else
                "apparatus_sensitivity.json" if apparatus_sensitivity else "component_audit.json")
    target = OUT/filename
    if target.exists() and read(target)!=result:
        raise ValueError("Existing evidence disagrees")
    save_json(target,result)
    if not broad_only:
        save_json(OUT/"source_components.json",{k:sorted(v) for k,v in sorted(all_clusters.items())})
    print({k:result[k] for k in ("preview","checked_pairs","original_role_counts","retained_role_counts","component_counts")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--primary-only",action="store_true")
    parser.add_argument("--apparatus-sensitivity",action="store_true")
    args=parser.parse_args()
    filter_components(args.preview,primary_only=args.primary_only,apparatus_sensitivity=args.apparatus_sensitivity)
