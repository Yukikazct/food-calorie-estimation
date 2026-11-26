"""Replay 158 historical RGB photos over HTTP against prelocked candidates, nine-person ranges and single questions."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import time
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np

from study_dfood_candidate_ranges import CAL_WORK,DEV_WORK,OUT as RANGES,ROOT,digest,put,read,utc
from study_dfood_one_presence_question import OUT as QUESTIONS

OUT = ROOT/"runs/dfood_presence_question_web_v1"
OLD = ROOT/"runs/dfood_set_web_replay_v1"


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def strip_range(row):
    return {k:v for k,v in row.items() if k!="reference_range_g"}


def run(port):
    OUT.mkdir(exist_ok=True)
    inputs = {r["photo"]:r for work in (DEV_WORK,CAL_WORK) for r in read(work)}
    old = read_lines(OLD/"responses.jsonl")
    ranges = {r["photo"]:r for r in read_lines(RANGES/"rgb/responses.jsonl")}
    questions = {r["photo"]:r for r in read(QUESTIONS/"questions_before_answers.json")}
    if (digest(OLD/"responses.jsonl")!=read(OLD/"verification.json")["journal_sha256"]
            or digest(RANGES/"rgb/responses.jsonl")!=read(RANGES/"rgb/verification.json")["responses_sha256"]
            or digest(QUESTIONS/"questions_before_answers.json")!=read(QUESTIONS/"question_lock.json")["questions_sha256"]
            or set(inputs)!=set(questions) or set(inputs)!=set(ranges) or len(old)!=len(inputs) or len(inputs)!=158):
        raise ValueError("Frozen RGB, question or source-photo references differ")
    menu = {r["id"]:r["name"] for r in read(ROOT/"data/processed/chinese_portions_v2/menu.json")}
    deps = [Path(__file__),ROOT/"foodcal/region_bag_preview.py",ROOT/"scripts/predict_dfood_web_preview.py",
            OLD/"verification.json",RANGES/"rgb/verification.json",QUESTIONS/"question_lock.json",DEV_WORK,CAL_WORK]
    protocol = {"paths":{str(p.relative_to(ROOT)):digest(p) for p in deps},"photos":158,"port":port,
        "checks":"Old ordered names, grams and donor counts unchanged. Nine-person bounds match separate serving-path raw replay. "
            "One optional below-threshold food matches the training-selected, answer-blind order and quantity; never appears in "
            "automatic candidates. No kcal before confirmation. Old clients receive the original shape. Development/calibration only."}
    if (OUT/"http_protocol.json").exists():
        if read(OUT/"http_protocol.json")!=protocol:
            raise ValueError("HTTP replay protocol changed")
    else:
        put(OUT/"http_protocol.json",protocol)
    base = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    with opener.open(base+"/api/info",timeout=20) as stream:
        info = json.load(stream)
    if (info["region_bag_preview"].get("model")!="set_prediction"
            or info["region_bag_preview"].get("presence_review")!={"questions":69,"present":16,"absent":53}):
        raise ValueError("Wrong server or selected research mode")
    def request(row,detail):
        path = ROOT/row["path"]
        if digest(path)!=row["image_sha256"]:
            raise ValueError("Original RGB file changed")
        payload = {"image":base64.b64encode(path.read_bytes()).decode("ascii")}
        if detail:
            payload["include_review"] = True
        req = Request(base+"/api/preview-plate-dishes",data=json.dumps(payload).encode(),headers={
            "Content-Type":"application/json","X-Food-Token":info["token"]})
        with opener.open(req,timeout=100) as resp:
            return json.load(resp)
    journal = OUT/"http_responses.jsonl"
    past = read_lines(journal) if journal.exists() else []
    if [r["photo"] for r in past] != [r["photo"] for r in old[:len(past)]]:
        raise ValueError("HTTP journal order differs")
    if not (OUT/"old_client.json").exists():
        control = request(inputs[old[0]["photo"]],False)
        if control!=old[0]["response"]:
            raise ValueError("Old-client default shape/values changed")
        put(OUT/"old_client.json",{"photo":old[0]["photo"],"response":control})
    with journal.open("a") as stream:
        for i,prev in enumerate(old[len(past):],len(past)+1):
            photo = prev["photo"]
            start = time.monotonic()
            result = request(inputs[photo],True)
            plain = {k:result[k] for k in ("located","confirmation_required")}
            plain["candidates"] = [strip_range(c) for c in result["candidates"]]
            same_candidates = plain==prev["response"]
            exemplars = ranges[photo]["ranges"]
            valid_ranges = True
            for dish in result["candidates"]:
                code = str(int(dish["class_name"].split("_")[1]))
                if dish["reference_people"]==9:
                    correct = exemplars[code]
                    valid_ranges &= [dish["estimated_g"],*dish.get("reference_range_g",[])]==correct
                else:
                    valid_ranges &= "reference_range_g" not in dish
            frozen = questions[photo]
            code = frozen["selected"]["missing_weighted_kcal"]
            candidate = None
            if code is not None:
                r = next(x for x in frozen["candidates"] if x["food"]==code)
                if r["reported"] or r["people"]!=9 or str(code) in frozen["menu"]:
                    raise ValueError("Locked question violates the ask-one rule")
                candidate = {"class_name":f"dfood_{code:03d}","name":menu[code],"estimated_g":r["g"],"reference_people":9,
                             "reference_range_g":exemplars[str(code)][1:]}
            correct_question = result.get("presence_question")==candidate
            if any("kcal" in repr(v).lower() for v in (result["candidates"],result.get("presence_question"))) or not result["confirmation_required"]:
                raise ValueError("Unconfirmed preview returned energy")
            saved = {"photo":photo,"role":prev["role"],"sha256":inputs[photo]["image_sha256"],"seconds":time.monotonic()-start,
                     "same_candidates":same_candidates,"same_ranges":bool(valid_ranges),"same_question":correct_question,"response":result}
            print(json.dumps(saved,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
            if i==1 or i%20==0 or i==len(old):
                print("HTTP original photos",i,"/",len(old),flush=True)
    done = read_lines(journal)
    differences = [r["photo"] for r in done if not all(r[k] for k in ("same_candidates","same_ranges","same_question"))]
    summary = {"utc":utc(),"protocol_sha256":digest(OUT/"http_protocol.json"),"journal_sha256":digest(journal),
               "meals":len(done),"roles":dict(Counter(r["role"] for r in done)),"exact_all":len(done)-len(differences),
               "mismatches":differences,"automatic_candidates":sum(len(r["response"]["candidates"]) for r in done),
               "automatic_nine_person_ranges":sum("reference_range_g" in c for r in done for c in r["response"]["candidates"]),
               "one_question":sum(r["response"].get("presence_question") is not None for r in done),"default_client_shape_preserved":True,
               "seconds_p50_p90":np.percentile([r["seconds"] for r in done],[50,90]).tolist()}
    put(OUT/"http_verification.json",summary)
    if differences:
        raise ValueError("Some original-RGB HTTP outputs differ; inspect journal")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8801)
    run(parser.parse_args().port)
