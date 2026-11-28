"""Verify the advisory is the only change on frozen source photos."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from benchmark_commercial_meal_photos import OUT as MARKET, inputs
from prepare_named_rgb_mass import ROOT, digest, read, write_new
from study_dfood_candidate_ranges import CAL_WORK, DEV_WORK


HISTORICAL = ROOT / "runs/dfood_presence_question_web_v1"
OUT = ROOT / "runs/dfood_accuracy_progress_20261128/scene_http"


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def want_market(row):
    return {
        "located": row["located"], "confirmation_required": True,
        "candidates": [(f"dfood_{item['food_id']:03d}", item["name"], item["estimated_g"]) for item in row["items"]],
    }


def main(port, output):
    rgb = {r["photo"]: r for source in (DEV_WORK, CAL_WORK) for r in read(source)}
    old_http, old_market = HISTORICAL / "http_responses.jsonl", MARKET / "dfood.jsonl"
    if (digest(old_http) != read(HISTORICAL / "http_verification.json")["journal_sha256"]
            or digest(old_market) != read(MARKET / "dfood_lock.json")["sha256"]):
        raise ValueError("Frozen comparison responses changed")
    historical = lines(old_http)
    market = dict((r["photo"], r) for r in lines(old_market))
    if len(historical) != 158 or len(market) != 22:
        raise ValueError("Unexpected historical photograph count")
    # Market first so the application checks are available while old meal replay continues.
    plan = [
        {"photo": r["photo"], "role": "market", "path": r["path"], "sha256": r["sha256"], "expected": want_market(market[r["photo"]])}
        for r in inputs()
    ] + [
        {"photo": r["photo"], "role": r["role"], "path": rgb[r["photo"]]["path"],
         "sha256": r["sha256"], "expected": r["response"]}
        for r in historical
    ]
    base = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    with opener.open(base + "/api/info", timeout=15) as response:
        info = json.load(response)
    if (info["region_bag_preview"].get("model") != "set_prediction"
            or not info["open_food_recognizer"].get("ready")):
        raise ValueError("The current service requires local DFood and the existing open model")
    output.mkdir(parents=True, exist_ok=True)
    specification = {
        "instance": info["instance"], "code_sha256": digest(Path(__file__)),
        "reference_receipts": [digest(old_http), digest(old_market)],
        "photos": [x["photo"] for x in plan],
    }
    protocol = output / "protocol.json"
    if protocol.exists():
        if read(protocol) != specification:
            raise ValueError("Resume would use another implementation or comparison")
    else:
        write_new(protocol, specification)
    journal = output / "http_results.jsonl"
    previous = lines(journal) if journal.exists() else []
    if [(x["photo"], x["sha256"]) for x in previous] != [(x["photo"], x["sha256"]) for x in plan[:len(previous)]]:
        raise ValueError("Resume journal has unmatched photographs")

    with journal.open("a") as stream:
        for i, row in enumerate(plan[len(previous):], len(previous) + 1):
            path = ROOT / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Original photograph changed: {row['photo']}")
            payload = json.dumps({
                "image": base64.b64encode(path.read_bytes()).decode("ascii"),
                "include_review": row["role"] != "market", "include_scene": True,
            }).encode()
            request = Request(base + "/api/preview-plate-dishes", data=payload, headers={
                "Content-Type": "application/json", "X-Food-Token": info["token"],
            })
            start = time.monotonic()
            with opener.open(request, timeout=100) as connection:
                response = json.load(connection)
            advisory = response.pop("possible_drink_only", False)
            if type(advisory) is not bool:
                raise ValueError("The advisory should contain a boolean only")
            if row["role"] == "market":
                response["candidates"] = [(r["class_name"], r["name"], r["estimated_g"]) for r in response["candidates"]]
            same = response == row["expected"]
            saved = {key: row[key] for key in ("photo", "role", "sha256")}
            saved.update(advisory=advisory, same_preview=same, seconds=time.monotonic()-start)
            print(json.dumps(saved, allow_nan=False), file=stream, flush=True)
            if i in (1, 22) or i % 20 == 0 or i == len(plan):
                print(f"Checked {i}/{len(plan)} original RGB photos", flush=True)
    all_rows = lines(journal)
    groups = {}
    for role in sorted({row["role"] for row in all_rows}):
        members = [row for row in all_rows if row["role"] == role]
        groups[role] = {
            "photos": len(members),
            "advisories": [row["photo"] for row in members if row["advisory"]],
            "exact_preview": sum(row["same_preview"] for row in members),
            "seconds_p50_p90": np.percentile([row["seconds"] for row in members], [50, 90]).tolist(),
        }
    mismatch = [row["photo"] for row in all_rows if not row["same_preview"]]
    write_new(output / "verification.json", {
        "rows": len(all_rows), "groups": groups, "mismatches": mismatch,
        "journal_sha256": digest(journal),
    })
    if mismatch:
        raise ValueError("Allowing an advisory changed the underlying model result")
    print(dict(Counter(row["role"] for row in all_rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.port, args.output)
