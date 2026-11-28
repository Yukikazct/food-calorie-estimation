"""Audit conditional FPB preparation references on the unchanged 85-picture cohort."""

import argparse
import base64
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_fpb_menu_energy_coverage import DEFAULT as BASELINE, HTTP
from foodcal.instance_mass import FPB_PREPARATION_REFERENCES, box_iou
from foodcal.runtime import file_sha256
from replay_fpb_open_web import COHORT, EXPECTED
from replay_market_open_web import displayed_grams, post
from score_fpb_all_dishes import checked, checked_predictions, indexed
from study_fpb_detected_mass import DETECTOR, external_rows, match, read
from verify_fpb_web_fusion import checked_archive, store


DEFAULT = ROOT / "runs/fpb_preparation_references_v1"
CATALOG = ROOT / "data/recipe_ingredients.json"
KCAL_TOLERANCE = Decimal(".005001")


def independent_match(truth, guesses):
    """Optimize cardinality and IoU separately within the same published FPB class."""
    by_class = defaultdict(list)
    for j, guess in enumerate(guesses):
        by_class[guess["source_class_id"]].append(j)
    result = {}
    for code, candidates in by_class.items():
        actual = [i for i, item in enumerate(truth) if item["source_class_id"] == code]
        overlap = [[box_iou(guesses[j]["bbox"], truth[i]["bbox"]) for i in actual] for j in candidates]

        @lru_cache(maxsize=None)
        def best(slot, used):
            if slot == len(candidates):
                return 0, 0., ()
            choices = [best(slot + 1, used)]
            for index, iou in enumerate(overlap[slot]):
                if iou >= .5 and not (used & (1 << index)):
                    count, score, pairs = best(slot + 1, used | (1 << index))
                    choices.append((count + 1, score + iou, ((candidates[slot], actual[index]), *pairs)))
            return max(choices)

        _, _, assigned = best(0, 0)
        result.update(assigned)
    return result


def catalog_entries():
    entries = read(CATALOG)["entries"]
    mapped = {}
    for name, source in FPB_PREPARATION_REFERENCES.items():
        item = entries[source]
        low, high = item["kcal_per_100g_low"], item["kcal_per_100g_high"]
        if (item["status"] != "verified_reference" or not 0 < low <= high
                or not item["source_urls"] or not item["references"]
                or any(not url.startswith("https://") for url in item["source_urls"])
                or any(row["basis_grams"] != 100 or row["url"] not in item["source_urls"] for row in item["references"])):
            raise ValueError(f"FPB preparation is not an approved sourced per-100g record: {source}")
        mapped[name] = {"source": source, "name": item["name_zh"], "kcal_per_100g_low": low,
                        "kcal_per_100g_high": high, "source_urls": item["source_urls"]}
    return mapped


def match_state(target, box, guesses):
    if target is not None:
        return "matched_weighed" if target["measured_grams"] is not None else "matched_unknown_weight"
    same = [item for item in guesses if item["source_class_id"] == box["source_class_id"]]
    if not same:
        return "class_absent"
    if max(box_iou(box["bbox"], item["bbox"]) for item in same) < .50:
        return "same_class_low_iou"
    return "competing_box"


def count_arm(metrics, regions, targets, assignment, payload, truncated):
    included = [j for j, item in enumerate(payload) if item.get("confirmed")]
    positive = sum(t["measured_grams"] is not None for t in targets)
    matched = sum(j in assignment and targets[assignment[j]]["measured_grams"] is not None for j in included)
    unknown = sum(j in assignment and targets[assignment[j]]["measured_grams"] is None for j in included)
    metrics["confirmed"] += len(included)
    metrics["correct_sourced_weighed"] += matched
    metrics["unmatched_confirmed"] += len(included) - matched - unknown
    metrics["matched_unknown_weight"] += unknown
    metrics["photos_with_a_correct_sourced_item"] += int(matched > 0)
    metrics["photos_with_any_sourced_output"] += int(bool(included))
    candidate_complete = bool(regions) and len(included) == len(regions) and not truncated
    actual_complete = bool(targets) and len(targets) == positive == matched == len(included)
    metrics["photos_with_all_returned_candidates_sourced"] += int(candidate_complete)
    metrics["photos_with_full_weighed_truth_and_no_included_false"] += int(actual_complete)
    metrics["photos_with_exact_detection_and_all_truth_sourced"] += int(
        actual_complete and len(assignment) == len(regions) == len(targets)
    )


def collect(out):
    plan, predictions = checked_predictions(HTTP)
    if plan["cohort_sha256"] != EXPECTED or file_sha256(COHORT) != EXPECTED:
        raise ValueError("The locked 85-image FPB menu cohort changed")
    images = {row["photo"]: row for row in read(COHORT)["cohort"]}
    indexed(predictions, images)
    archive = checked_archive()
    truth = {row["photo"]: row for row in read(archive)}
    names = {int(i): name for i, name in read(DETECTOR / "config.json")["id2label"].items()}
    upstream = indexed(list(external_rows(names)), truth)
    if any(upstream[photo]["truth"] != row["truth"] or upstream[photo]["group"] != row["group"]
           for photo, row in truth.items()):
        raise ValueError("Archived truth differs from original FPB annotations")
    baseline_lock = read(BASELINE / "lock.json")
    baseline_protocol = checked(BASELINE / "protocol.json", baseline_lock["protocol_sha256"])
    if baseline_protocol["detector_predictions_sha256"] != file_sha256(HTTP / "predictions.json"):
        raise ValueError("Legacy benchmark used different detections")
    baseline = indexed(checked(BASELINE / "responses.json", baseline_lock["responses_sha256"]), images)
    published = read(BASELINE / "metrics.json")["metrics"]
    approved = catalog_entries()
    per_class = {name: Counter(truth_weighed=0, truth_unknown_weight=0, detected=0, conditional_addition=0)
                 for name in approved}
    metrics = {arm: Counter() for arm in ("legacy", "accept_matching_preparations")}
    geometry = Counter()
    cases, payloads = [], []
    for row in predictions:
        photo = row["photo"]
        regions, labels = row["regions"], truth[photo]["truth"]
        pairs = {p["guess"]: p["truth"] for p in match(labels, regions)}
        second = independent_match(labels, regions)
        if pairs != second:
            raise ValueError(f"Independent class/IoU assignment differs: {photo}")
        geometry.update(photos=1, boxes=len(labels), weighed=sum(x["measured_grams"] is not None for x in labels),
                        predictions=len(regions), matched=len(pairs),
                        positive_matches=sum(labels[i]["measured_grams"] is not None for i in pairs.values()))
        for target in labels:
            source = names[target["source_class_id"]]
            if source in per_class:
                per_class[source]["truth_weighed" if target["measured_grams"] is not None else "truth_unknown_weight"] += 1
        old = baseline[photo]["sent"]
        if len(old) != len(regions):
            raise ValueError("Legacy payload and sealed regions do not align")
        picked = [dict(item) for item in old]
        for j, region in enumerate(regions):
            source = names[region["source_class_id"]]
            if source not in approved:
                continue
            per_class[source]["detected"] += 1
            grams = displayed_grams(region["estimated_g"])
            if grams is None or old[j].get("confirmed"):
                continue
            reference = approved[source]
            item = {"id": old[j]["id"], "region_ids": old[j]["region_ids"],
                    "class_name": reference["source"], "grams": grams, "confirmed": True}
            picked[j] = item
            target = labels[pairs[j]] if j in pairs else None
            state = match_state(target, region, labels)
            per_class[source]["conditional_addition"] += 1
            per_class[source][state] += 1
            cases.append({
                "photo": photo, "source_class": source, "region_index": j, "result": state,
                "truth_labels": [names[label["source_class_id"]] for label in labels],
                "estimated_g": grams, "reference_g": target["measured_grams"] if target else None,
                "reference": reference, "legacy": old[j], "conditional": item,
            })
        for arm, payload in zip(metrics, (old, picked), strict=True):
            count_arm(metrics[arm], regions, labels, pairs, payload, row["selection"]["truncated"])
        payloads.append({"photo": photo, "legacy": old, "accept_matching_preparations": picked})
    if dict(geometry) != {"photos": 85, "boxes": 260, "weighed": 255, "predictions": 246, "matched": 206, "positive_matches": 205}:
        raise ValueError("Unexpected allocation or study population")
    check = {"sourced": "confirmed", "sourced_matched_weighed": "correct_sourced_weighed",
             "all_truth_items_sourced_without_false_inclusions": "photos_with_full_weighed_truth_and_no_included_false",
             "candidate_complete": "photos_with_all_returned_candidates_sourced",
             "photos_with_correct_sourced_item": "photos_with_a_correct_sourced_item"}
    if any(published[label] != metrics["legacy"][key] for label, key in check.items()):
        raise ValueError("Legacy coverage counts differ from the published baseline")
    if sum(p["legacy"] != p["accept_matching_preparations"] for p in payloads) != len({r["photo"] for r in cases}):
        raise ValueError("Conditional and untouched payloads do not align")
    out.mkdir(parents=True, exist_ok=False)
    store(out / "metrics.json", {
        "scope": "Simulated deliberate selection, not an observed user or FPB calorie accuracy. For each supplemented "
                 "candidate assume the user recognized the actual matching preparation as listed, then separately adopted "
                 "the old fused grams and confirmed. FPB only supplies category, box and grammage, so this assumption "
                 "cannot be validated against FPB. The inclusive treatment intentionally retains potential false detections. "
                 "The strict same-class IoU assignment and all geometric evidence are unchanged.",
        "geometry_reference": dict(geometry), "independent_cardinality_iou_agreement": True,
        "legacy_published_coverage_reproduced": True, "arms": {k: dict(v) for k, v in metrics.items()},
        "added_by_class": {name: dict(stats) for name, stats in per_class.items()},
        "photo_count_with_any_changed_submission": len({r["photo"] for r in cases}),
        "preparation_resources": approved,
        "source_inputs": {str(p.relative_to(ROOT)): file_sha256(p) for p in
                          (Path(__file__), CATALOG, HTTP / "lock.json", HTTP / "predictions.json",
                           BASELINE / "lock.json", BASELINE / "metrics.json", archive, ROOT / "foodcal/instance_mass.py")},
    })
    store(out / "new_cases.json", cases)
    store(out / "payloads.json", payloads)
    store(out / "lock.json", {name + "_sha256": file_sha256(out / f"{name}.json")
                            for name in ("metrics", "new_cases", "payloads")})
    print(json.dumps({key: dict(value) for key, value in metrics.items()}, ensure_ascii=False))


def verify_arithmetic(body, payload):
    included = {item["id"]: item for item in payload if item.get("confirmed")}
    seen = set()
    totals = [Decimal(0), Decimal(0)]
    for actual in body["items"]:
        rid = actual["id"]
        if rid in seen or rid not in included:
            raise ValueError("Response has a duplicate or unconfirmed item")
        seen.add(rid)
        proposed = included[rid]
        if (actual["class_name"] != proposed["class_name"] or actual["grams"] != proposed["grams"]
                or not actual["sources"] or not actual["reference_count"]):
            raise ValueError("Server changed a confirmed class, grams, or source")
        for i, key in enumerate(("low", "high")):
            basis = Decimal(str(actual["kcal_per_100g_" + key]))
            amount = Decimal(str(actual["grams"])) * basis / 100
            if abs(Decimal(str(actual["kcal_" + key])) - amount) > KCAL_TOLERANCE:
                raise ValueError("Per-item kcal does not match the per-100g reference")
            totals[i] += amount
    if seen != included.keys() or body["estimated_count"] != len(included) or body["excluded_count"] != len(payload) - len(included):
        raise ValueError("Server estimate or exclusion counts differ")
    for amount, key in zip(totals, ("low", "high"), strict=True):
        returned = body["kcal_" + key]
        if seen and (returned is None or abs(Decimal(str(returned)) - amount) > KCAL_TOLERANCE):
            raise ValueError("Reported meal kcal do not match the sum")
        if not seen and returned is not None:
            raise ValueError("Missing sources produced a numerical total")


def live(out, port):
    lock = read(out / "lock.json")
    for name in ("metrics", "new_cases", "payloads"):
        checked(out / f"{name}.json", lock[name + "_sha256"])
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=15) as response:
        info = json.load(response)
    ingredients = {row["id"]: row for row in info["recipe_ingredient_foods"]}
    expected = catalog_entries()
    for entry in expected.values():
        target = ingredients[entry["source"]]
        if not target["nutrition_ready"] or target["name"] != entry["name"] or any(
            target["kcal_per_100g_" + key] != entry["kcal_per_100g_" + key] for key in ("low", "high")
        ):
            raise ValueError("Live server does not show the approved preparation")
    responses = []
    for row in read(out / "payloads.json"):
        changed = row["legacy"] != row["accept_matching_preparations"]
        for arm in ("legacy", "accept_matching_preparations") if changed else ("legacy",):
            payload = row[arm]
            result = post(url, "/api/estimate-meal", {"items": payload}, info["token"])
            code = result["http_status"]
            if payload:
                if code != 200 or not result["within_browser_timeout"]:
                    raise ValueError(f"Live {arm} failed: {row['photo']}")
                verify_arithmetic(result["data"], payload)
            elif code != 400 or "请提供1至" not in result["data"].get("error", ""):
                raise ValueError("Changed empty-menu boundary")
            responses.append({"photo": row["photo"], "arm": arm, "http_status": code, "body": result["data"]})
    store(out / "live_http.json", {
        "implementation_sha256": info["instance"]["implementation_sha256"],
        "counts_by_status": dict(Counter(row["http_status"] for row in responses)),
        "responses": responses,
    })
    print("Live HTTP calculator verified:", len(responses), "requests")


def official(out):
    from audit_direct_vlm_fpb_test import label_blobs
    from compare_fpb_official_test_paired import NATIVE, OUT as PAIRED, WEB, sealed_predictions
    from score_fpb_official_test_native import annotations

    scope = ("all_official", "project_train_val_unlinked", "project_unlinked_no_official_train_or_val_link")
    names = {int(i): name for i, name in read(DETECTOR / "config.json")["id2label"].items()}
    mapped = {i: name for i, name in names.items() if name in FPB_PREPARATION_REFERENCES}
    pairs = read(PAIRED / "score_lock.json")
    identities = {r["photo"]: r for r in checked(PAIRED / "identity_rows.json", pairs["identities"])}
    outcomes = checked(PAIRED / "per_file_outcomes.json", pairs["per_file"])
    checked(WEB / "prediction_lock.json", pairs["web_prediction_lock"])
    forecast_digests = sealed_predictions(WEB, {r["rgb"] for r in identities.values()})
    targets = {r["photo"]: r for r in read(NATIVE / "targets.json")}
    upstream = label_blobs(row["label_blob"] for row in targets.values())
    if set(identities) != set(targets) or len(outcomes) != 2196:
        raise ValueError("Official paths differ from the frozen paired study")
    totals_by_scope = {key: Counter() for key in scope}
    names_by_scope = {key: {name: Counter(detections=0, weighable=0, matched_positive=0,
                                         matched_unknown=0, unmatched=0, true_positive_rows=0)
                           for name in mapped.values()} for key in scope}
    groups = {key: set() for key in scope}
    regional_rows = []
    for row in outcomes:
        name = row["photo"]
        key = row["sha"]
        identity = identities[name]
        target = targets[name]
        raw = upstream[target["label_blob"]]
        if identity["rgb"] != key or sha256(raw).hexdigest() != target["label_sha256"]:
            raise ValueError("Original source fingerprint differs")
        frame = checked(WEB / "predictions_by_sha256" / (key + ".json"), forecast_digests[key])
        truth = annotations(raw, frame["width"], frame["height"])
        if frame["rgb_sha256"] != key or [t["raw_g"] for t in truth] != row["truth"]:
            raise ValueError("Paired record is out of alignment")
        independent = independent_match(truth, frame["regions"])
        paired = {j: int(i) for i, (j, grams, _) in row["web_fused"]["strict"].items()}
        by_grams = {j: i for j, i in independent.items() if displayed_grams(frame["regions"][j]["fused_g"]) is not None
                    and truth[i]["raw_g"] > 0}
        # A missing, nonpositive or unconfirmably tiny displayed weight cannot enter the calculator.
        if by_grams != {j: i for j, i in paired.items() if displayed_grams(frame["regions"][j]["fused_g"]) is not None}:
            raise ValueError(f"Published and independent strict scored assignments disagree: {name}")
        relevant = [s for s in scope if s in identity["strata"]]
        active_scopes = [names_by_scope[s] for s in relevant]
        for stratum in relevant:
            totals_by_scope[stratum].update(paths=1, positive_truth=sum(r["raw_g"] > 0 for r in truth),
                                            all_detections=len(frame["regions"]), all_strict_positive=len(paired))
            groups[stratum].add(row["group"])
        for actual in truth:
            code = actual["source_class_id"]
            if code in mapped and actual["raw_g"] > 0:
                for scope_counts in active_scopes:
                    scope_counts[mapped[code]]["true_positive_rows"] += 1
        for j, region in enumerate(frame["regions"]):
            code = region["source_class_id"]
            if code not in mapped:
                continue
            dish = mapped[code]
            grams = displayed_grams(region["fused_g"])
            i = independent.get(j)
            disposition = None if grams is None else (
                "unmatched" if i is None else "matched_positive" if truth[i]["raw_g"] > 0 else "matched_unknown"
            )
            for counts in active_scopes:
                stats = counts[dish]
                stats["detections"] += 1
                if disposition is not None:
                    stats["weighable"] += 1
                    stats[disposition] += 1
            regional_rows.append({
                "photo": name, "rgb_sha256": key, "conservative_group": row["group"], "scope": relevant,
                "region_index": j, "source_class": dish, "displayed_g": grams,
                "truth_index": i, "truth_g": truth[i]["raw_g"] if i is not None and truth[i]["raw_g"] > 0 else None,
                "disposition": disposition, "approved_reference_id": FPB_PREPARATION_REFERENCES[dish],
            })
    expected = ((2196, 2660, 2076), (413, 420, 340), (18, 18, 18))
    for stratum, wanted in zip(scope, expected, strict=True):
        counts = totals_by_scope[stratum]
        if (counts["paths"], counts["positive_truth"], counts["all_strict_positive"]) != wanted:
            raise ValueError(f"Historical strict denominator is not reproduced: {stratum}")
    result = {}
    for stratum in scope:
        rows = [r for r in regional_rows if stratum in r["scope"]]
        aggregate = Counter()
        for fields in names_by_scope[stratum].values():
            aggregate.update(fields)
        result[stratum] = {
            "baseline": dict(totals_by_scope[stratum]), "conservative_groups": len(groups[stratum]),
            "mapped_totals": dict(aggregate), "mapped_by_class": {k: dict(v) for k, v in names_by_scope[stratum].items()},
            "paths_with_any_mapped_detection": len({r["photo"] for r in rows}),
            "paths_with_a_matched_positive_preparation": len({r["photo"] for r in rows if r["disposition"] == "matched_positive"}),
            "conservative_groups_with_matched_positive_preparation": len({
                r["conservative_group"] for r in rows if r["disposition"] == "matched_positive"
            }),
        }
    store(out / "official_metrics.json", {
        "description": "Secondary descriptive scope only. Each official filename retains its published annotation rows "
                       "including repeated RGB bytes. The 413 excludes project training/validation RGB, portion tier "
                       "and complete class-plus-gram-vector links; 375 still link to the upstream author's train. "
                       "The 18 exclude these links to upstream train or val as well, and have only two conservative groups. "
                       "A preparation estimate requires frozen fusion grams accepted by the UI. The strict match only "
                       "establishes published ingredient category and spatial agreement; specific processing/preparation "
                       "assumptions and actual meal energy are unmeasured. No class selection, calibration or reporting thresholds changed.",
        "arms": result,
        "paired_score_lock_sha256": file_sha256(PAIRED / "score_lock.json"),
        "script_sha256": file_sha256(Path(__file__)),
    })
    store(out / "official_mapped_cases.json", regional_rows)
    store(out / "official_lock.json", {name + "_sha256": file_sha256(out / f"{name}.json")
                                     for name in ("official_metrics", "official_mapped_cases")})
    print(json.dumps({k: v["mapped_totals"] for k, v in result.items()}, ensure_ascii=False))


def official_live(out, port):
    from compare_fpb_official_test_paired import NATIVE, WEB

    lock = read(out / "official_lock.json")
    mapped = checked(out / "official_mapped_cases.json", lock["official_mapped_cases_sha256"])
    images = {row["photo"]: row for row in read(NATIVE / "images.json")}
    chosen = {}
    for row in sorted(mapped, key=lambda row: row["photo"]):
        if row["disposition"] == "matched_positive":
            chosen.setdefault((row["source_class"], row["conservative_group"]), row)
    if not chosen:
        raise ValueError("No eligible local acceptance fixtures")
    forecast_index = read(WEB / "prediction_digests.json")
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=15) as response:
        info = json.load(response)
    token = info["token"]
    responses = []
    for row in chosen.values():
        image = images[row["photo"]]
        raw = (ROOT / image["local_path"]).read_bytes()
        key = row["rgb_sha256"]
        if sha256(raw).hexdigest() != key:
            raise ValueError("Live replay image differs from frozen original")
        original = checked(WEB / "predictions_by_sha256" / (key + ".json"), forecast_index[key])
        result = post(url, "/api/detect", {"method": "fpb_portions", "profile": "open_food",
                      "image": base64.b64encode(raw).decode("ascii")}, token)
        if result["http_status"] != 200:
            raise ValueError(f"Live FPB failed: {row['photo']}")
        regions = result["data"]["regions"]
        items, choices = [], []
        for j, (before, after) in enumerate(zip(original["regions"], regions, strict=True)):
            mass = after["mass_estimate"]
            old_grams = displayed_grams(before["fused_g"])
            new_grams = displayed_grams(mass["grams_estimate"]) if mass else None
            if before["source_class_id"] != after["source_class_id"] or before["bbox"] != after["bbox"] or (
                old_grams != new_grams or (before["fused_g"] is None) != (mass is None)
            ):
                raise ValueError("Source upgrade changed existing class, box, or displayed grams")
            expected = FPB_PREPARATION_REFERENCES.get(after["source_class"]) if mass else None
            actual = mass.get("preparation_reference_id") if mass else None
            if actual != expected or (mass and mass["confirmed"]):
                raise ValueError("A source choice differs or was confirmed automatically")
            rid = after["id"]
            item = {"id": rid, "region_ids": [rid]}
            if j == row["region_index"]:
                if actual != row["approved_reference_id"] or not mass:
                    raise ValueError("The approved test candidate lacks its live reference")
                item.update(class_name=actual, grams=row["displayed_g"], confirmed=True)
            else:
                item.update(status="excluded", reason="nutrition_source_pending")
            items.append(item)
            choices.append({"source_class": after["source_class"], "preparation_reference": actual})
        confirmed = post(url, "/api/estimate-meal", {"items": items}, token)
        if confirmed["http_status"] != 200:
            raise ValueError("Live supplied preparation did not estimate")
        verify_arithmetic(confirmed["data"], items)
        pending = [dict(item, confirmed=False) if item.get("confirmed") else item for item in items]
        unconfirmed = post(url, "/api/estimate-meal", {"items": pending}, token)
        if unconfirmed["http_status"] != 400 or "请逐项确认" not in unconfirmed["data"].get("error", ""):
            raise ValueError("An unconfirmed nutrition choice was treated as intake")
        responses.append({
            "photo": row["photo"], "rgb_sha256": key, "class": row["source_class"],
            "group": row["conservative_group"], "choices": choices,
            "estimate_when_deliberately_confirmed": confirmed["data"], "unconfirmed_status": unconfirmed["http_status"],
        })
    store(out / "official_live.json", {
        "scope": "Selected unchanged originals with strict positive matching solely to verify the new control path; "
                 "one image per (mapped dish, conservative source group). No claim of preparation or energy accuracy.",
        "implementation_sha256": info["instance"]["implementation_sha256"], "original_rgb_fixtures": responses,
    })
    print("Live approved reference on original RGB images verified:", len(responses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "live", "official", "official-live"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.phase == "collect":
        collect(args.output.resolve())
    elif args.phase in ("live", "official-live"):
        if args.port is None:
            parser.error("--port is required for live verification")
        endpoint = {"live": live, "official-live": official_live}[args.phase]
        endpoint(args.output.resolve(), args.port)
    else:
        official(args.output.resolve())
