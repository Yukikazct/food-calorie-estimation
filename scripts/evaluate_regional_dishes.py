"""Evaluate broader Chinese dish suggestions on unseen photographers with out-of-menu controls."""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np
from PIL import Image
import torch

from foodcal.regional import CLIP, GRAPH, LABEL_SHA, MENU, RegionalScorer, rank
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_regional_dish_photos import DATA, read

OUT=ROOT/"runs/chinese_portion_study_v1/regional"
STRENGTHS=(0.,1.,3.)
MARGINS=(0.,1.,2.,3.,4.)


def protocol():
    return {"menu":digest_file(MENU),"architecture":digest_file(ROOT/"foodcal/regional.py"),"code":digest_file(__file_path()),
            "clip_processor":digest_file(CLIP/"preprocessor_config.json"),"clip_vocab":digest_file(CLIP/"vocab.txt"),
            "specialist_sha":GRAPH,"specialist_labels_sha":LABEL_SHA,"strengths":list(STRENGTHS),"margins":list(MARGINS),
            "tasks":"One dominant dish, up to three candidate menu searches. Source-label photo tags, group by credited photographer. Compare ChineseCLIP, aligned 202-way Taiwanese specialist, and fixed late fusion. No ground-truth dish list during recognition.",
            "gate":"At least 24 in-menu photos and 8 distinct dishes, 8 out-of-menu controls per split. Precision of top-three suggestions among all accepted images >=70%, in-menu coverage >=40%, false suggestions on out-of-menu controls <=40%. Choose qualifying development arm with highest in-menu recall at three, then precision, then lower complexity. Confirm once on held-out. If none qualify, report the best descriptive arm only."}


def __file_path():
    from pathlib import Path
    return Path(__file__)


def rankings(rows,strength,margin):
    folds=[]
    for r in rows:
        ids,score=rank(r["clip"],r["specialist"],strength)
        folds.append((r["dish"],ids,score>=margin))
    return summarize(folds)


def summarize(folds):
    rows=[r for r in folds if r[0] is not None]
    negatives=[r for r in folds if r[0] is None]
    hits=sum(label in predictions and active for label,predictions,active in rows)
    n=len(rows);shown=sum(active for _,_,active in folds)
    precision=hits/shown if shown else 0
    coverage=sum(active for _,_,active in rows)/n if n else 0
    false=sum(active for _,_,active in negatives)/len(negatives) if negatives else None
    per=defaultdict(list)
    for label,predictions,active in rows:
        per[label].append(int(active and label in predictions))
    return {"photos":len(folds),"in_menu":n,"dishes":len(per),"controls":len(negatives),"suggested":shown,
            "correct_suggestions":hits,"precision3_given_suggestion":precision,"coverage":coverage,
            "recall3":hits/n if n else 0,"macro_recall3":float(np.mean([np.mean(v) for v in per.values()])) if per else 0,
            "top1":sum(active and guesses[0]==label for label,guesses,active in rows)/n if n else 0,
            "out_of_menu_accept":false,"gate":bool(n>=24 and len(per)>=8 and len(negatives)>=8 and
                                                    precision>=.70 and coverage>=.4 and false is not None and false<=.4)}


def score_role(role):
    if read(OUT/"protocol.json")!=protocol():
        raise ValueError("Regional model protocol has changed")
    manifest=DATA/"photos.json"
    if read(DATA/"source.json")["photos_sha256"]!=digest_file(manifest):
        raise ValueError("Regional source manifest changed")
    if role=="held_out":
        locked=read(OUT/"locked.json")
        if locked["manifest_sha256"]!=digest_file(manifest) or locked["protocol_sha256"]!=digest_file(OUT/"protocol.json"):
            raise ValueError("Regional lock changed")
    dishes=[r["name"] for r in read(MENU)]
    rows=[]
    scorer=RegionalScorer("mps" if torch.backends.mps.is_available() else "cpu")
    for r in read(manifest):
        if r["split"]!=role:
            continue
        path=ROOT/r["path"]
        if digest_file(path)!=r["sha256"]:
            raise ValueError("Source photo changed")
        with Image.open(path) as im:
            clip,tw=scorer.scores(im)
        rows.append({"page":r["page"],"dish":dishes.index(r["dish"]) if r["dish"] else None,"clip":clip.tolist(),"specialist":tw.tolist()})
    if not rows:
        raise ValueError("No photos in split")
    write_json(OUT/(role+"_scores.json"),rows)
    direct=[]
    for r in rows:
        ids=np.argsort(-np.array(r["specialist"]),kind="stable")[:3]
        # Only aligned labels receive a score; the native model has 202 outputs.
        direct.append((r["dish"],[int(i) for i in ids if r["specialist"][i]>0],True))
    baseline={"clip_all_images":rankings(rows,0,0),"specialist_aligned_all_images":summarize(direct)}
    if role=="development":
        arms=[]
        for s in STRENGTHS:
            for m in MARGINS:
                arms.append({"strength":s,"margin":m,"metrics":rankings(rows,s,m)})
        eligible=[a for a in arms if a["metrics"]["gate"]]
        best=max(eligible or arms,key=lambda a:(a["metrics"]["recall3"],a["metrics"]["precision3_given_suggestion"],-a["strength"]))
        write_json(OUT/"development.json",{"baselines":baseline,"arms":arms})
        write_json(OUT/"locked.json",{**best,"development_passed":bool(eligible),
                   "protocol_sha256":digest_file(OUT/"protocol.json"),"manifest_sha256":digest_file(manifest)})
        print(best)
    else:
        result=rankings(rows,locked["strength"],locked["margin"])
        write_json(OUT/"held_out.json",{"metrics":result,"baselines":baseline,"released":bool(result["gate"] and locked["development_passed"]),
                   "lock_sha256":digest_file(OUT/"locked.json")})
        print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","development","held_out"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="plan":
        write_json(OUT/"protocol.json",protocol())
    else:
        score_role(args.stage)
