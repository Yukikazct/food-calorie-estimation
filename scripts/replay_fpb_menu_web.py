"""Replay the complete FPB menu on the frozen external image list through the live app."""
import argparse
import base64
import json
from pathlib import Path
import sys
import urllib.request

from replay_fpb_open_web import COHORT, EXPECTED, ROOT, digest, dump

sys.path.insert(0, str(ROOT))
from foodcal.runtime import implementation_hash


def replay(port, output):
    if digest(COHORT.read_bytes()) != EXPECTED:
        raise ValueError("The external image list has changed")
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=30) as response:
        info = json.load(response)
    version = info["instance"]["implementation_sha256"]
    if version != implementation_hash() or not info["instance_mass_model"]["fused_portion_available"]:
        raise RuntimeError("Start the current food app with the frozen fusion model")
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "plan.json", {"cohort_sha256": EXPECTED, "implementation_sha256": version,
         "input": "RGB only. Request fpb_portions for every image in the fixed 85-photo validation cohort."})
    records = []
    for row in json.loads(COHORT.read_bytes())["cohort"]:
        raw = (ROOT / row["path"]).read_bytes()
        if digest(raw) != row["sha256"]:
            raise ValueError("Photo content changed")
        body = {"image": base64.b64encode(raw).decode("ascii"), "profile": "open_food", "method": "fpb_portions"}
        request = urllib.request.Request(url + "/api/detect", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Food-Token": info["token"]})
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        if result["detector"]["method"] != "fpb_portions":
            raise ValueError("Unexpected inference method")
        regions = []
        for part in result["regions"]:
            mass = part["mass_estimate"]
            if mass and (mass["confirmed"] or mass["mass_source"] != "fpb_context_fusion"
                    or mass["estimated_g"] != .25 * part["upstream_g"] + .75 * mass["context_g"]):
                raise ValueError("Unexpected per-dish estimate")
            regions.append({k: part[k] for k in ("bbox", "source_class_id", "upstream_g", "detected_name")}
                           | {"estimated_g": mass["estimated_g"] if mass else None})
        records.append({"photo": row["photo"], "sha256": row["sha256"], "regions": regions,
                        "selection": result["selection"]})
    dump(output / "predictions.json", records)
    dump(output / "lock.json", {name + "_sha256": digest((output / (name + ".json")).read_bytes())
                                for name in ("plan", "predictions")})
    print(f"Verified {len(records)} live responses, {sum(len(r['regions']) for r in records)} regions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/fpb_menu_web_v1/http")
    args = parser.parse_args()
    replay(args.port, args.output)
