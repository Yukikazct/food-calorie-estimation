"""Replay original development and calibration photos against the locally served set model."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_named_rgb_mass import digest, read, write_new

OUT = ROOT / "runs/dfood_set_web_replay_v1"
STUDY = ROOT / "runs/dfood_set_prediction_v1/rgb"
WORKLISTS = (ROOT / "runs/dfood_photo_to_meal_v1/images_only.json", ROOT / "runs/dfood_region_bags_calibration_v1/worklist.json")


def run(port):
    OUT.mkdir(exist_ok=True)
    jobs = [r for path in WORKLISTS for r in read(path)]
    images = {r["photo"]: r for r in jobs}
    expected_path = STUDY / "responses.jsonl"
    if len(images) != 158 or digest(expected_path) != read(STUDY / "verification.json")["responses_sha256"]:
        raise ValueError("The two original reference cohorts changed")
    expected = [json.loads(line) for line in expected_path.read_text().splitlines()]
    with np.load(ROOT/"runs/dfood_region_bag_cli_v1/references.npz", allow_pickle=False) as data:
        grams, people = data["grams"], data["people"]
        support = {int(k):min(9,len(np.unique(people[grams[:,j]>0]))) for j,k in enumerate(data["codes"])}
    deps = (Path(__file__), expected_path, *WORKLISTS, ROOT/"foodcal/region_bag_preview.py", ROOT/"scripts/predict_dfood_web_preview.py",
            ROOT/"scripts/infer_dfood_set_prediction.py", ROOT/"runs/dfood_set_prediction_v1/model.json")
    protocol = {"samples":len(jobs), "paths":{str(p.relative_to(ROOT)):digest(p) for p in deps},
                "checks":"Exact ordered names, grams, distinct reference people, no kcal before confirmation, abstentions, all 89 development + 69 calibration originals. No final-role data."}
    plan = OUT/"protocol.json"
    if not plan.exists():
        write_new(plan, protocol)
    elif read(plan) != protocol:
        raise ValueError("HTTP evaluation configuration changed")
    endpoint = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    with opener.open(endpoint+"/api/info", timeout=15) as stream:
        info = json.load(stream)
    if info.get("region_bag_preview",{}).get("model") != "set_prediction":
        raise ValueError("Wrong local serving model")
    journal = OUT/"responses.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r["photo"] for r in previous] != [r["photo"] for r in expected[:len(previous)]]:
        raise ValueError("Unexpected request journal order")
    with journal.open("a") as stream:
        for i, ref in enumerate(expected[len(previous):], len(previous)+1):
            row = images[ref["photo"]]
            path = ROOT/row["path"]
            if row["image_sha256"] != ref["input_sha256"] or digest(path) != row["image_sha256"]:
                raise ValueError("Input photo differs")
            body = json.dumps({"image":base64.b64encode(path.read_bytes()).decode()}).encode()
            request = Request(endpoint+"/api/preview-plate-dishes", data=body,
                              headers={"Content-Type":"application/json","X-Food-Token":info["token"]})
            started = time.monotonic()
            with opener.open(request, timeout=100) as response:
                result = json.load(response)
            wanted = [{"class_name":f"dfood_{p['food_id']:03d}", "name":p["name"], "estimated_g":p["estimated_g"],
                       "reference_people":support[p["food_id"]]} for p in ref["candidates"]]
            correct = result == {"located":ref["located"],"confirmation_required":True,"candidates":wanted}
            entry = {"photo":ref["photo"],"role":ref["role"],"image_sha256":row["image_sha256"],"seconds":time.monotonic()-started,"matches":correct,"response":result}
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False)+"\n")
            stream.flush()
            if i%20 == 0 or i == len(expected):
                print(i, "/", len(expected), flush=True)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    write_new(OUT/"verification.json", {"journal_sha256":digest(journal),"roles":dict(Counter(r["role"] for r in rows)),
              "ordered_exact":sum(r["matches"] for r in rows), "mismatches":[r["photo"] for r in rows if not r["matches"]],
              "returned_items":sum(len(r["response"]["candidates"]) for r in rows),"empty":sum(not r["response"]["candidates"] for r in rows),
              "latency_seconds_p50_p90":np.quantile([r["seconds"] for r in rows],[.5,.9]).tolist()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port",default=8799,type=int)
    run(cli.parse_args().port)
