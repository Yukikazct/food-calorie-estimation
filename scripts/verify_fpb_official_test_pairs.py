"""Independently replay the common FPB truth-row identities and absolute errors from both inference locks."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from audit_direct_vlm_fpb_test import label_blobs
from compare_fpb_official_test_paired import OUT, WEB, digest
from foodcal.instance_mass import box_iou
from prepare_fpb_official_test_replay import OUT as NATIVE, read, seal
from score_fpb_official_test_native import original_center_match


def independent_points(raw, pred, field, upstream):
    width,height=pred["width"],pred["height"]
    rows=[list(map(float,line.split())) for line in raw.decode().splitlines()]
    ids=np.asarray([int(r[0]) for r in rows])
    grams=np.asarray([r[-1] for r in rows])
    truth_centers=[[[r[1]*width,r[2]*height]] for r in rows]
    truth_boxes=[[cx-dx/2,cy-dy/2,cx+dx/2,cy+dy/2] for _,cx,cy,dx,dy,_ in rows]
    boxes=pred["regions"]
    centers=[]
    for r in boxes:
        x0,y0,x1,y1=r["bbox_xyxy"]
        centers.append([[x0+.5*(x1-x0),y0+.5*(y1-y0)]])
    _,_,actual,chosen=upstream(truth_centers,centers)
    center={i:(j,abs(grams[i]-boxes[j][field])) for i,j in zip(actual,chosen,strict=True)
            if grams[i]!=-1 and boxes[j][field] is not None}
    options=[[(i,overlap) for i,b in enumerate(truth_boxes)
              if ids[i]==r["source_class_id"] and (overlap:=box_iou(b,r["bbox"]))>=.5] for r in boxes]

    @lru_cache(maxsize=None)
    def best(j,used):
        if j==len(boxes):
            return (0,0.,())
        alternatives=[best(j+1,used)]
        for i,overlap in options[j]:
            if (1<<i)&used:
                continue
            count,total,pairs=best(j+1,used | (1<<i))
            alternatives.append((count+1,total+overlap,((i,j),)+pairs))
        return max(alternatives)

    _,_,assignment=best(0,0)
    strict={i:(j,abs(grams[i]-boxes[j][field])) for i,j in assignment if grams[i]>0 and boxes[j][field] is not None}
    assigned={j for i,j in assignment}
    inclusive=sum(v[1] for v in strict.values())+sum(g for i,g in enumerate(grams) if g>0 and i not in strict)
    inclusive+=sum(abs(b[field]) for j,b in enumerate(boxes) if j not in assigned and b[field] is not None)
    return center,strict,inclusive


def verify():
    locks=read(OUT/"score_lock.json")
    if (locks["source_script"]!=digest(OUT.parents[1]/"scripts/compare_fpb_official_test_paired.py")
            or locks["per_file"]!=digest(OUT/"per_file_outcomes.json") or locks["results"]!=digest(OUT/"results.json")):
        raise ValueError("Paired readout changed")
    truth={r["photo"]:r for r in read(NATIVE/"targets.json")}
    blobs=label_blobs(r["label_blob"] for r in truth.values())
    source_match=original_center_match()
    total=defaultdict(lambda:np.zeros((4,3),dtype=float))
    refs={k:0 for k in ("official_paths","arm_files","center_pairs","strict_pairs")}
    for r in read(OUT/"per_file_outcomes.json"):
        raw=blobs[truth[r["photo"]]["label_blob"]]
        got={}
        costs=[]
        for arm,folder,field in (("native_raw",NATIVE,"raw_g"),("web_fused",WEB,"fused_g")):
            pred=read(folder/"predictions_by_sha256"/(r["sha"]+".json"))
            c,s,inc=independent_points(raw,pred,field,source_match)
            for which,values in (("center",c),("strict",s)):
                baseline={int(i):(j,err) for i,(j,g,err) in r[arm][which].items()}
                if values!=baseline:
                    raise ValueError(f"Source matching differs at {r['photo']}, {arm}, {which}")
                refs[which+"_pairs"]+=len(values)
            if not np.isclose(inc,r[arm]["abs_inclusive"],rtol=1.e-12,atol=1.e-12):
                raise ValueError("Full-image gram loss differs")
            got[arm]=(c,s)
            costs.append(inc)
            refs["arm_files"]+=1
        refs["official_paths"]+=1
        sums=np.zeros((4,3))
        for i in range(2):
            a,b=got["native_raw"][i],got["web_fused"][i]
            jointly=a.keys()&b.keys()
            sums[i]=[len(jointly),sum(a[j][1] for j in jointly),sum(b[j][1] for j in jointly)]
        sums[2]=[r["positive"],*costs]
        sums[3]=sums[2] if r["complete"] else 0
        for stratum in r["strata"]:
            total[stratum]+=sums
    report=read(OUT/"results.json")
    for stratum,values in total.items():
        for (n,ra,rb),key in zip(values,("common_center","common_strict","all_positive_including_misses_and_extras",
                                          "only_fully_weighed_files_including_misses_and_extras"),strict=True):
            result=report[stratum]["metrics"][key]
            if n!=result["denominator"]:
                raise ValueError("Pair denominator differs")
            if n and not np.allclose([ra/n,rb/n], [result["native_raw_g"],result["web_fused_g"]],rtol=1.e-12):
                raise ValueError("Stratum point estimates differ")
    seal(OUT/"independent_pair_verification.json",{"counts":refs,"all_strata":list(total),
        "method":"Original author's center matching plus independent one-to-one maximum-cardinality/IoU dynamic program. "
            "Matched every (truth row, predicted box) pair, its gram error, full-file gram losses and stratum point estimates.",
        "score_lock_sha256":digest(OUT/"score_lock.json")})
    print(refs,flush=True)


if __name__=="__main__":
    verify()
