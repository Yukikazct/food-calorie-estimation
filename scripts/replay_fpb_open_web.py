"""Replay the open-food HTTP chain on the preselected external FPB photographs."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "runs/fpb_fusion_web_v1/cpu_external/plan.json"
EXPECTED = "ad1d38c5d75153f000b1d72e1013bdf5d8346f2db620a1fd5992a48c3867512b"
DEFAULT = ROOT / "runs/fpb_fusion_web_v1/open_external"
# Exact names accepted by the browser's nutritionReferenceNames for FPB aliases.
NAMES = {"白米饭":"米饭", "白饭":"米饭", "比萨":"披萨", "汉堡包":"汉堡", "煎饺子":"煎饺", "冰激凌":"冰淇淋"}


def digest(blob):
    return sha256(blob).hexdigest()


def dump(path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if content != path.read_text():
            raise ValueError(f"Existing record changed: {path}")
        return
    path.with_suffix(".tmp").write_text(content)
    path.with_suffix(".tmp").replace(path)


def references(name, info):
    names = {name, NAMES.get(name, name)}
    matched_menu = [r for r in info["chinese_reference_foods"]
                    if r["nutrition_ready"] and names.intersection([r["name"],r["name"].removesuffix("（香港参考）"),*r.get("search_names",[])])]
    course = [r for r in info["classes"] if r["nutrition_ready"] and r["name"] in names]
    return [r["id"] for r in matched_menu + course]


def replay(url, output):
    cohort_bytes = COHORT.read_bytes()
    if digest(cohort_bytes) != EXPECTED:
        raise ValueError("External source cohort changed")
    sources = [{k:r[k] for k in ("path", "sha256")} for r in json.loads(cohort_bytes)["cohort"]]
    output.mkdir(parents=True,exist_ok=True)
    dump(output/"plan.json", {"cohort_sha256":EXPECTED, "photos":sources,
        "decision":"All 85 frozen source images in order. For each live one-to-one match, the test operator selects "
        "the first exact same-name verified menu option, then same-name course entry if needed. Choose the fixed "
        "fusion, round to one decimal place and simulate user confirmation; no source labels enter inference. "
        "For coverage scoring both displayed and source boxes must overlap the same named ground truth at IoU >= 0.5. "
        "Retain unknown or unconfirmed regions as excluded. Compare calories only under identical reference density."})
    info = json.load(urllib.request.urlopen(url+"/api/info",timeout=10))
    assert info["instance_mass_model"]["fused_portion_available"] and info["open_food_recognizer"]["ready"]

    def post(route, data):
        request=urllib.request.Request(url+route,data=json.dumps(data).encode(),headers={
            "Content-Type":"application/json","X-Food-Token":info["token"]})
        try:
            with urllib.request.urlopen(request,timeout=115) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in (400,503):
                raise
            return {"error":json.load(exc)["error"],"http_status":exc.code}

    signatures = {}
    for i, row in enumerate(sources,1):
        source = ROOT/row["path"]
        record = output/(row["sha256"]+".json")
        if not record.exists():
            begin = time.monotonic()
            raw = source.read_bytes()
            if digest(raw) != row["sha256"]:
                raise ValueError("Source pixels changed")
            image = base64.b64encode(raw).decode()
            detection = post("/api/detect", {"image":image,"profile":"open_food"})
            observed, meal = [], []
            for region in detection.get("regions",[]):
                rid = region["id"]
                candidates = references(region["detected_name"],info)
                item = {"id":rid,"region_ids":[rid],"status":"excluded","reason":"pending_weighing"}
                key = region.pop("fused_match_key",None)
                obs = {"region":region,"eligible":bool(key),"same_named_references":candidates}
                if key and candidates:
                    fused = post("/api/compare-fused-portion", {"image":image,"match_key":key,"region_id":rid,"class_name":candidates[0]})
                    obs["fusion"] = fused
                    if "error" not in fused:
                        assert fused["region_id"] == rid and fused["class_name"] == candidates[0]
                        item = {"id":rid,"region_ids":[rid],"class_name":candidates[0],
                                "grams":round(fused["estimated_g"],1),"confirmed":True}
                meal.append(item)
                observed.append(obs)
            kcal = post("/api/estimate-meal",{"items":meal}) if any(r.get("confirmed") for r in meal) else None
            if kcal is not None and "error" in kcal:
                raise RuntimeError(kcal)
            dump(record, {"image_sha256":row["sha256"],"elapsed_seconds":time.monotonic()-begin,
                          "selection":detection.get("selection"),"detection_error":detection.get("error"),
                          "instance_state":detection.get("instance_mass",{}).get("state"),
                          "regions":observed,"simulated_confirmation_meal":kcal})
        signatures[row["sha256"]] = digest(record.read_bytes())
        if i == 1 or i%10 == 0:
            print(i,len(sources),"photographs",flush=True)
    dump(output/"lock.json",{"plan_sha256":digest((output/"plan.json").read_bytes()),"records":signatures})
    print("Complete",len(sources),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",required=True)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args()
    replay(args.url.rstrip("/"),args.output)
