"""Replay the frozen 22 unlabelled market-study photos through the live FPB menu."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import urllib.request

from replay_market_open_web import OUT as PREVIOUS, ROOT, RULES, digest, make_meal, meal_summary, passed, post, read, references, write

OUT = ROOT / "runs/market_fpb_menu_v1"


def run(port, out):
    original = read(PREVIOUS / "lock.json")
    if digest(PREVIOUS / "blind_inputs.json") != original["inputs_sha256"]:
        raise ValueError("Changed blind image cohort")
    cohort = read(PREVIOUS / "blind_inputs.json")["photos"]
    if len(cohort) != 22 or any(set(r) != {"path", "sha256", "case_id"} for r in cohort):
        raise ValueError("Expected the 22 original opaque study cases")
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=15) as response:
        info = json.load(response)
    version = info["instance"]["implementation_sha256"]
    if not info["instance_mass_model"]["fused_portion_available"]:
        raise ValueError("Fusion weights unavailable")
    dest = out / "cases"
    dest.mkdir(parents=True, exist_ok=True)
    write(out / "plan.json", {
        "cohort_sha256": original["inputs_sha256"], "previous_protocol": digest(PREVIOUS / "protocol.json"),
        "implementation_sha256": version, "nutrition_matcher_sha256": digest(ROOT / "scripts/replay_fpb_open_web.py"),
        "runner_sha256": digest(Path(__file__)), "payload": "Real /api/detect image bytes with profile=open_food, "
        "method=fpb_portions. Query with no food name, weight, energy, annotated regions or commercial answers.",
        "rules": "Use the frozen commercial evaluation's existing exact-name nutrition matches: primary unique "
        "entry, secondary first displayed. Adopt the displayed one-decimal fused grams under simulated confirmation. "
        "Only calculate energy through the real meal endpoint for a nonempty choice. Preserve all 22 cases and "
        "record no-output/partial/candidate-complete separately. No diary writes. Interpret ground truths only "
        "after locking receipts; actual-plate score requires matching target and comparable entire plate/nutrient."})
    cases = {}
    for r in cohort:
        path = dest / (r["case_id"] + ".json")
        if not path.exists():
            image = ROOT / r["path"]
            if digest(image) != r["sha256"]:
                raise ValueError("Changed pixels")
            payload = {"profile":"open_food", "method":"fpb_portions", "image":base64.b64encode(image.read_bytes()).decode()}
            detection = post(url, "/api/detect", payload, info["token"])
            body = detection["data"]
            if passed(detection) and body["detector"]["method"] != "fpb_portions":
                raise ValueError("Unexpected method")
            observed = []
            for region in body.get("regions", []):
                portion = region["mass_estimate"]
                if portion and (portion["confirmed"] or portion["grams_estimate"] != portion["estimated_g"]):
                    raise ValueError("Unexpected default portion")
                ids = list(dict.fromkeys(references(region["detected_name"], info)))
                observed.append({"detection":region, "candidate_entry_ids":ids})
            meals = {}
            cache = {}
            for rule in RULES:
                # Field grams_estimate contains the menu's adopted fusion, as checked above.
                items = make_meal(observed, "original", rule)
                key = json.dumps(items, sort_keys=True)
                if key not in cache:
                    cache[key] = (post(url, "/api/estimate-meal", {"items":items}, info["token"])
                                  if passed(detection) and any(i.get("confirmed") for i in items) else None)
                response = cache[key]
                meals[rule] = {"summary":meal_summary(response, len(observed), body.get("selection",{}).get("truncated")),
                               "submitted":items if response else [], "response":response}
            write(path, {"photo":r["case_id"], "sha256":r["sha256"], "detection":detection,
                         "observed":observed, "meals":meals})
        if read(path)["sha256"] != r["sha256"]:
            raise ValueError("Mismatched case")
        cases[r["case_id"]] = digest(path)
    write(out / "lock.json", {"plan_sha256":digest(out / "plan.json"), "cases":cases})
    results = [read(dest / (name + ".json")) for name in cases]
    stats = {rule:dict(Counter(r["meals"][rule]["summary"]["state"] for r in results)) for rule in RULES}
    write(out / "coverage.json", {"cases":len(results), "successful_requests":sum(passed(r["detection"]) for r in results),
         "images_with_weights":sum(any(p["detection"]["mass_estimate"] for p in r["observed"]) for r in results),
         "regions":sum(len(r["observed"]) for r in results),
         "weighed":sum(bool(p["detection"]["mass_estimate"]) for r in results for p in r["observed"]),
         "menu_states":stats, "case_lock":digest(out / "lock.json")})
    print(read(out / "coverage.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8814)
    parser.add_argument("--output", type=Path, default=OUT)
    opts = parser.parse_args()
    run(opts.port, opts.output)
