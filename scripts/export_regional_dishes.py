"""Recalculate release metrics against source photo labels before installing the regional lookup."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from evaluate_regional_dishes import OUT, protocol
from foodcal.regional import MENU
from prepare_dishseg_pilot import ROOT, digest_file
from prepare_regional_dish_photos import DATA, read


def build():
    plan, lock, final = (read(OUT/name) for name in ("protocol.json","locked.json","held_out.json"))
    if (plan != protocol() or lock["protocol_sha256"] != digest_file(OUT/"protocol.json")
            or lock["manifest_sha256"] != digest_file(DATA/"photos.json") or final["lock_sha256"] != digest_file(OUT/"locked.json")
            or not (lock["development_passed"] and final["released"])):
        raise ValueError("Regional dish evaluation did not qualify for release")
    labels=[r["name"] for r in read(MENU)]
    photos=read(DATA/"photos.json")
    groups=[{r["artist"].casefold() for r in photos if r["split"]==role} for role in ("development","held_out")]
    if groups[0] & groups[1]:
        raise ValueError("Photographer crosses evaluation splits")
    for role,report in (("development",lock["metrics"]),("held_out",final["metrics"])):
        source={r["page"]:r for r in photos if r["split"]==role}
        predictions=read(OUT/(role+"_scores.json"))
        if len(predictions)!=len(source) or {p["page"] for p in predictions}!=set(source):
            raise ValueError("Regional evaluation does not cover the frozen photos")
        correct, shown, known, false_accept, offered_in_menu = 0,0,0,0,0
        for p in predictions:
            item=source[p["page"]]
            if digest_file(ROOT/item["path"])!=item["sha256"]:
                raise ValueError("Evaluation photo changed")
            truth=item["dish"]
            if (labels.index(truth) if truth else None)!=p["dish"]:
                raise ValueError("Prediction record has the wrong source category")
            scores=[x+lock["strength"]*np.log1p(10*y) for x,y in zip(p["clip"],p["specialist"],strict=True)]
            if len(scores)!=len(labels) or not np.isfinite(scores).all():
                raise ValueError("Invalid prediction vector")
            order=sorted(range(len(scores)),key=lambda i:-scores[i])[:3]
            returns=scores[order[0]]-scores[order[1]]>=lock["margin"]
            known+=bool(truth)
            shown+=returns
            offered_in_menu+=returns and truth is not None
            correct+=returns and truth in [labels[i] for i in order]
            false_accept+=returns and truth is None
        controls=len(source)-known
        if (not report["gate"] or (correct,shown,known,controls)!=(report["correct_suggestions"],report["suggested"],report["in_menu"],report["controls"])
                or not np.isclose(offered_in_menu/known,report["coverage"])
                or not np.isclose(false_accept/controls,report["out_of_menu_accept"])):
            raise ValueError("Cannot reproduce regional release metrics")
    return {"version":1,"strength":lock["strength"],"margin":lock["margin"],"menu_sha256":plan["menu"],
            "architecture_sha256":plan["architecture"],"vocab_sha256":plan["clip_vocab"],"graph_sha256":plan["specialist_sha"],
            "release_sha256":digest_file(OUT/"held_out.json"),"held_out":final["metrics"],"names":len(labels)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"models/regional-menu/config.json")
    args=parser.parse_args()
    config=build()
    if args.output.exists():
        parser.error("Choose a new export path")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",dir=args.output.parent,delete=False) as f:
        json.dump(config,f,indent=2,allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
    print(config["held_out"])
