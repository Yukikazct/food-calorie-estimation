"""Replay the fixed 85 FPB validation photos through live detection and verify reference hints."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import urllib.request

from audit_fpb_menu_energy_coverage import HTTP
from foodcal.instance_mass import FPB_PREPARATION_REFERENCES
from foodcal.runtime import implementation_hash
from replay_fpb_open_web import COHORT, EXPECTED, ROOT
from score_fpb_all_dishes import checked_predictions, indexed
from study_fpb_detected_mass import DETECTOR


DEFAULT = ROOT / "runs/fpb_preparation_references_v1/real_detector"


def fetch(url, payload=None, token=None):
    headers = {"Content-Type": "application/json", "X-Food-Token": token} if payload is not None else {}
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def collect(port, out):
    baseline_plan, frozen = checked_predictions(HTTP)
    if sha256(COHORT.read_bytes()).hexdigest() != EXPECTED or baseline_plan["cohort_sha256"] != EXPECTED:
        raise ValueError("The validated RGB population changed")
    cohort = json.loads(COHORT.read_text())["cohort"]
    baseline = indexed(frozen, {row["photo"]: row for row in cohort})
    class_names = json.loads((DETECTOR / "config.json").read_text())["id2label"]
    url = f"http://127.0.0.1:{port}"
    info = fetch(url + "/api/info")
    live_hash = info["instance"]["implementation_sha256"]
    if live_hash != implementation_hash() or not info["instance_mass_model"]["fpb_menu_available"]:
        raise ValueError("Start the current implementation with the frozen FPB menu models")
    entries = {item["id"]: item for item in info["recipe_ingredient_foods"]}
    if not all(entries[key]["nutrition_ready"] for key in FPB_PREPARATION_REFERENCES.values()):
        raise ValueError("The live app is missing a sourced preparation")

    out.mkdir(parents=True, exist_ok=False)
    counts, hints = Counter(), Counter()
    differences = []
    with (out / "records.jsonl").open("x", encoding="utf-8") as archive:
        for index, row in enumerate(cohort, 1):
            photo = row["photo"]
            raw = (ROOT / row["path"]).read_bytes()
            older = baseline[photo]
            if sha256(raw).hexdigest() != row["sha256"] or older["sha256"] != row["sha256"]:
                raise ValueError(f"RGB identity mismatch: {photo}")
            result = fetch(url + "/api/detect", {"image": base64.b64encode(raw).decode(),
                                                 "profile": "open_food", "method": "fpb_portions"}, info["token"])
            if result["profile"] != "open_food" or result["detector"]["method"] != "fpb_portions" or not result["needs_review"]:
                raise ValueError(f"Unexpected detection mode: {photo}")
            menu = {item["id"]: item for item in result["catalog"]}
            observed = []
            for part in result["regions"]:
                box, original = part["bbox"], part["upstream_g"]
                code, source = part["source_class_id"], part["source_class"]
                mass = part["mass_estimate"]
                if class_names[str(code)] != source or not part["needs_review"] or menu[part["detected_class"]]["nutrition_ready"]:
                    raise ValueError(f"Class identity or approval contract differs: {photo}")
                if part["detected_class"] != part["suggested_class"] or part["detected_class"] in FPB_PREPARATION_REFERENCES.values():
                    raise ValueError(f"A nutrition choice was adopted automatically: {photo}")
                expected = FPB_PREPARATION_REFERENCES.get(source) if mass is not None else None
                hint = mass.get("preparation_reference_id") if mass is not None else None
                if hint != expected or mass is not None and mass.get("confirmed") is not False:
                    raise ValueError(f"Invalid or confirmed preparation hint: {photo}")
                if mass is not None and (mass["source_class"] != source or mass["source_bbox"] != box
                                         or mass["estimated_g"] != .25 * original + .75 * mass["context_g"]):
                    raise ValueError(f"FPB fusion rule changed: {photo}")
                if hint is not None:
                    hints[source] += 1
                observed.append({"source_class_id": code, "detected_name": part["detected_name"], "bbox": box,
                                 "upstream_g": original, "estimated_g": mass["estimated_g"] if mass else None})
            expected_regions = older["regions"]
            exact = observed == expected_regions and result["selection"] == older["selection"]
            if not exact:
                changed = [i for i, (old, new) in enumerate(zip(expected_regions, observed)) if old != new]
                differences.append({"photo": photo, "old_regions": len(expected_regions), "new_regions": len(observed),
                                    "changed_indices": changed, "selection_equal": result["selection"] == older["selection"]})
            counts.update(photos=1, regions=len(observed), exact_photos=int(exact),
                          photos_with_hint=int(any(part["mass_estimate"] and
                                                   part["mass_estimate"].get("preparation_reference_id") for part in result["regions"])))
            archive.write(json.dumps({"photo": photo, "sha256": row["sha256"], "exact": exact,
                                      "regions": observed, "selection": result["selection"],
                                      "preparations": [part["mass_estimate"].get("preparation_reference_id")
                                                       if part["mass_estimate"] else None for part in result["regions"]]},
                                     ensure_ascii=False) + "\n")
            archive.flush()
            if index % 10 == 0 or index == len(cohort):
                print(f"{index}/{len(cohort)} photos, {counts['exact_photos']} exact archived detections", flush=True)
    summary = {"photos_and_boxes": dict(counts), "hint_counts_by_source_class": dict(hints),
               "differences": differences, "baseline_implementation_sha256": baseline_plan["implementation_sha256"],
               "live_implementation_sha256": live_hash, "cohort_sha256": EXPECTED,
               "records_sha256": sha256((out / "records.jsonl").read_bytes()).hexdigest(),
               "contract": "Detector boxes, names and original/fused grams compared unchanged. New metadata offers an optional sourced choice. No nutrient estimate or user confirmation is emitted by detection."}
    (out / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if counts["photos"] != 85 or counts["regions"] != 246 or differences:
        raise ValueError("Live detection does not reproduce the entire archived cohort")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    collect(args.port, args.output)
