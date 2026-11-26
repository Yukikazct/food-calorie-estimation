"""Extend the existing FPB transfer table with the frozen optional retrieval model."""
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from prepare_fpb_known_ingredient_web import OUT as FIRST, ROOT, digest, read, write

OUT = FIRST/"retrieval"
MODEL = ROOT/"models/ingredient-retrieval-portion/estimator.npz"
STUDY = ROOT/"runs/confirmed_ingredient_retrieval_v1"


def freeze():
    rows = read(FIRST/"scored.json")
    inputs = {r["photo"]:r for r in read(FIRST/"image_inputs.json")}
    jobs = [{k:r[k] for k in ("photo","image_sha256","class_name","target")} | {"path":inputs[r["photo"]]["path"]} for r in rows]
    assert len(jobs)==len({(r["photo"],r["target"]) for r in jobs})==14
    OUT.mkdir(exist_ok=True)
    write(OUT/"queries.json",jobs)
    files = [MODEL,ROOT/"foodcal/ingredient_retrieval_portion.py",STUDY/"selection.json",
             ROOT/"runs/confirmed_ingredient_retrieval_deploy_v1/asset_lock.json",
             FIRST/"protocol.json",FIRST/"scored.json",FIRST/"results.json",OUT/"queries.json",Path(__file__)]
    path = OUT/"protocol.json"
    write(path,{"created_utc":read(path)["created_utc"] if path.exists() else datetime.now(timezone.utc).isoformat(),
        "scope":"Retrospective addition of one pre-trained optional web estimator to the same published-in-project FPB comparison. All 14 prior source-positive conditions, including the 8 mixed fettuccine dish proxies, already known. No alteration to mappings, model/recipe settings, exclusions, portions or denominators.",
        "inference":"One actual request to /api/ingredient-retrieval-portion per sealed query using only the source image and existing USDA class ID. Compare the one-decimal UI adoption mass; retain raw output and failures. Rebuild the same estimate independently from original RGB and the fixed Cafe1 selected training procedure.",
        "scoring":"Keep the exact previous base-food/proxy split and all, FPB available, and FPB localization-complete subsets. Paired difference in absolute gram error, new minus previous estimator; resample the pre-existing source groups 10000 times, seed 20261126. All food names supplied. No independent kcal ground truth.",
        "hashes":{str(p.relative_to(ROOT)):digest(p) for p in files}})
    print("Locked retrieval extension",digest(path))


def read_jobs():
    spec = read(OUT/"protocol.json")
    assert all(digest(ROOT/k)==v for k,v in spec["hashes"].items())
    return read(OUT/"queries.json")


def web(url):
    jobs = read_jobs()
    with urlopen(url+"/api/info",timeout=20) as stream:
        info = json.load(stream)
    assert info["ingredient_retrieval_portion"]["ready"]
    path = OUT/"http.jsonl"
    previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    assert [(r["image_sha256"],r["class_name"]) for r in previous] == [(r["image_sha256"],r["class_name"]) for r in jobs[:len(previous)]]
    with path.open("a") as journal:
        for job in jobs[len(previous):]:
            p = ROOT/job["path"]
            assert digest(p)==job["image_sha256"] and job["class_name"] in info["ingredient_retrieval_portion"]["foods"]
            payload = {"image":base64.b64encode(p.read_bytes()).decode("ascii"),"class_name":job["class_name"]}
            query = Request(url+"/api/ingredient-retrieval-portion",json.dumps(payload).encode(),
                            headers={"Content-Type":"application/json","X-Food-Token":info["token"]})
            event = {"image_sha256":job["image_sha256"],"class_name":job["class_name"]}
            try:
                with urlopen(query,timeout=90) as stream:
                    event["status"] = stream.status
                    data = json.load(stream)
                g = data["estimated_g"]
                assert math.isfinite(g) and 0<g<=5000 and data["class_name"]==job["class_name"]
                assert data["target_name"]==job["target"] and data["confirmation_required"] is True
                event["response"] = data
            except HTTPError as exc:
                event.update(status=exc.code,error=exc.read().decode(errors="replace"))
            except (URLError,TimeoutError) as exc:
                event["error"] = str(exc)
            journal.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+"\n")
            journal.flush()
    write(OUT/"http_lock.json",{"protocol":digest(OUT/"protocol.json"),"http":digest(path),"rows":len(jobs)})


def summarize(part):
    shared = [r for r in part if r["retrieval"] is not None]
    metrics = {}
    for kind,group in (("all_weighed",shared),("common_fpb",[r for r in shared if r["fpb"] is not None]),
                       ("common_fpb_localized",[r for r in shared if r["fpb"] is not None and r["localized"]])):
        groups = sorted({r["group"] for r in group})
        methods = ["retrieval","web","median"] + ([] if kind=="all_weighed" else ["fpb"])
        mae = {m:mean(abs(r[m]-r["truth_g"]) for r in group) for m in methods} if group else {}
        gaps = {m:mae["retrieval"]-mae[m] for m in methods[1:]} if group else {}
        bands = {}
        if len(groups) > 1:
            count = np.array([sum(r["group"]==g for r in group) for g in groups])
            draw = np.random.default_rng(20261126).integers(len(groups),size=(10000,len(groups)))
            for m in methods[1:]:
                delta = np.array([sum(abs(r["retrieval"]-r["truth_g"])-abs(r[m]-r["truth_g"])
                                      for r in group if r["group"]==g) for g in groups])
                bands[m] = np.quantile(delta[draw].sum(1)/count[draw].sum(1),[.025,.975]).tolist()
        metrics[kind] = {"n":len(group),"groups":len(groups),"mae_g":mae,"retrieval_minus_others_g":gaps,
                         "group_paired_95_g":bands,"retrieval_signed_g":mean(r["retrieval"]-r["truth_g"] for r in group) if group else None}
    return {"n_source":len(part),"n_retrieval":len(shared),"scopes":metrics}


def score():
    jobs = read_jobs()
    lock = read(OUT/"http_lock.json")
    assert lock["protocol"]==digest(OUT/"protocol.json") and lock["http"]==digest(OUT/"http.jsonl")
    web = [json.loads(line) for line in (OUT/"http.jsonl").read_text().splitlines()]
    original = read(FIRST/"scored.json")
    rows = []
    for job,event,old in zip(jobs,web,original,strict=True):
        assert job["image_sha256"]==event["image_sha256"]==old["image_sha256"] and job["class_name"]==event["class_name"]==old["class_name"]
        raw = event.get("response",{}).get("estimated_g")
        gram = float(Decimal.from_float(raw).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)) if raw is not None else None
        rows.append({k:old[k] for k in ("photo","image_sha256","group","source_name","target","class_name","scope","truth_g","fpb","web","median")}
                    | {"localized":old["fpb_evidence"]["complete_box_matching"],"retrieval_raw":raw,"retrieval":gram})
    write(OUT/"scored.json",rows)
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["target"]].append(r)
    report = {name:summarize(part) for name,part in by_name.items()}
    write(OUT/"results.json",{"http_lock":digest(OUT/"http_lock.json"),"per_name":report})
    print({n:r["scopes"]["all_weighed"]["mae_g"] for n,r in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","web","score"))
    parser.add_argument("--url",default="http://127.0.0.1:8803")
    args = parser.parse_args()
    if args.phase=="freeze": freeze()
    elif args.phase=="web": web(args.url.rstrip("/"))
    else: score()
