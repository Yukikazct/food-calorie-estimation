"""Fit and seal estimates given a confirmed menu, with optional whole-plate net mass."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import DINO, digest, read, write_new
from study_nutrition5k_named_mass_share import PortionModel, train_net, typical
from study_nutrition5k_single_rgb_mass import OUT as RGB, SRC, load_inputs

OUT = ROOT / "runs/nutrition5k_confirmed_menu_net_weight_v1"
CAFE = ROOT / "runs/nutrition5k_cafe2_external_v1"
TOTAL = ROOT / "runs/cafe1_sourced_meal_energy_v1"
BASES = ("median", "rgb", "blend")
CONDITIONS = ("raw", "photo_total", "scale_total")
CODE = Path(__file__).resolve()


def now():
    return datetime.now(timezone.utc).isoformat()


def check(path, wanted):
    if digest(path) != wanted:
        raise ValueError(f"Input changed after lock: {path}")


def medians(train):
    values = defaultdict(list)
    for r in train:
        for name, g in r["grams"].items():
            if g > 0:
                values[name].append(g)
    return {k: median(v) for k, v in values.items()}, median(g for vals in values.values() for g in vals)


def project_weights(names, typical_g, rgb_g, generic_g, rgb_total, measured_g):
    if not names or len(set(names)) != len(names) or names != sorted(names):
        raise ValueError("Expected one lexicographically ordered complete menu")
    med = [typical_g.get(k, generic_g) for k in names]
    rgb = [rgb_g[k] if k in typical_g else generic_g for k in names]
    if any(v <= 0 or not math.isfinite(v) for v in (*med, *rgb, rgb_total, measured_g)):
        raise ValueError("Portions and reported totals must be finite and positive")
    inputs = {"median": med, "rgb": rgb, "blend": [math.sqrt(a*b) for a, b in zip(med, rgb, strict=True)]}
    estimates = {}
    for b, raw in inputs.items():
        total = sum(raw)
        estimates["raw_" + b] = raw
        for condition, target in (("photo_total", rgb_total), ("scale_total", measured_g)):
            values = [target * w / total for w in raw]
            if not math.isclose(sum(values), target, abs_tol=1e-8):
                raise AssertionError("Normalized estimates lost input net weight")
            estimates[condition + "_" + b] = values
    return estimates


def fit():
    torch.set_num_threads(2)
    train, names, _, _, tokens, grams, groups = load_inputs()
    totals = {r["photo"]: r for r in read(TOTAL / "train_oof.json")}
    assert len(totals) == len(train) == 1873
    check(TOTAL / "train_oof.json", read(TOTAL / "selection.json")["oof_hash"])
    for k, validation_groups in enumerate(read(SRC / "protocol.json")["folds"]):
        file = OUT / f"fold_{k}.json"
        if file.exists():
            continue
        fit_indices = np.array([i for i, r in enumerate(train) if r["validation_group"] not in validation_groups])
        held = np.array([i for i, r in enumerate(train) if r["validation_group"] in validation_groups])
        assert set(groups[fit_indices]).isdisjoint(groups[held])
        typical_g, generic_g = medians(train[i] for i in fit_indices)
        base, fractions = typical(grams[fit_indices], groups[fit_indices])
        predictions, guides = train_net(tokens, grams, train, fit_indices, held, groups, base, fractions,
                                       False, names, "cpu", (10,))
        records = []
        for j, i in enumerate(held):
            row = train[i]
            quantity = {k: v for k, v in row["grams"].items() if v > 0}
            menu = sorted(quantity)
            net_g = sum(quantity.values())
            photo_total = totals[row["photo"]]["methods"]["ingredient_sum_15"][0]
            assert row["group"] == totals[row["photo"]]["group"]
            by_name = dict(zip(names, predictions["direct_10"][j].tolist(), strict=True))
            estimates = project_weights(menu, typical_g, by_name, generic_g, photo_total, net_g)
            records.append({"photo": row["photo"], "group": row["group"], "menu": menu,
                            "grams": [quantity[n] for n in menu], "supported": [n in typical_g for n in menu],
                            "estimates": estimates})
        write_new(file, {"fold": k, "fit_photos": [train[i]["photo"] for i in fit_indices],
                         "held_groups": sorted(set(groups[held])), "generic_g": generic_g,
                         "train_only_increment_pairs": guides, "records": records})
        print("Completed independent CPU fold", k, len(records), flush=True)
    files = [OUT / f"fold_{k}.json" for k in range(4)]
    records = [r for f in files for r in read(f)["records"]]
    if len(records) != 1873 or len({r["photo"] for r in records}) != len(records):
        raise AssertionError("Out-of-fold coverage failure")
    metrics = {}
    for method in records[0]["estimates"]:
        by_group = defaultdict(list)
        for r in records:
            by_group[r["group"]].extend(abs(a-b) for a, b in zip(r["estimates"][method], r["grams"], strict=True))
        micro = mean(v for e in by_group.values() for v in e)
        session = mean(mean(e) for e in by_group.values())
        metrics[method] = {"item_mae_g": micro, "session_equal_mae_g": session, "score": .5*(micro+session)}
    chosen = {c: min((c+"_"+b for b in BASES), key=lambda m:(metrics[m]["score"], metrics[m]["session_equal_mae_g"], m))
              for c in CONDITIONS}
    write_new(OUT / "selection.json", {"utc": now(), "chosen": chosen, "training": metrics,
              "oof_photos": len(records), "oof_items": sum(len(r["menu"]) for r in records),
              "sessions": len({r["group"] for r in records}), "folds_sha256": [digest(f) for f in files],
              "protocol_sha256": digest(OUT/"protocol.json"), "code_sha256": digest(CODE)})
    print("Training-only selection", chosen, flush=True)


def prepare_menu():
    """Project only the two authorized pieces of user information from a separately locked reference."""
    key = CAFE / "answer_key/full_menus.json"
    check(key, read(CAFE / "full_menu_lock.json")["full_menu_key_sha256"])
    menu = []
    for photo, row in sorted(read(key).items()):
        pieces = row["ingredients"]
        names = sorted(r["name"].casefold() for r in pieces if r["grams"] > 0)
        if len(names) != len(set(names)):
            raise ValueError("Repeated source name needs aggregation")
        menu.append({"photo": photo, "menu": names, "net_g": sum(p["grams"] for p in pieces if p["grams"] > 0)})
    if len(menu) != 48:
        raise ValueError("Expected 48 plates")
    write_new(OUT / "user_inputs.json", menu)


def predict():
    from transformers import AutoModel

    torch.set_num_threads(2)
    selection = read(OUT / "selection.json")
    check(CODE, selection["code_sha256"])
    check(OUT / "protocol.json", selection["protocol_sha256"])
    model_info = read(RGB / "model.json")
    check(RGB / "head.safetensors", model_info["head_sha256"])
    state = load_file(str(RGB / "head.safetensors"))
    network = PortionModel(state["base"].numpy(), state["frac"].sigmoid().numpy(), model_info["total_anchor_g"], False)
    network.load_state_dict(state)
    network.eval()
    if model_info["method"] != "direct_10":
        raise ValueError("Named-RGB head changed")
    model = AutoModel.from_pretrained(DINO, local_files_only=True).eval()
    users = {r["photo"]: r for r in read(OUT / "user_inputs.json")}
    phases = {r["photo"]: r for r in read(TOTAL / "cafe2.json")}
    check(TOTAL / "cafe2.json", read(TOTAL / "cafe2_lock.json")["sha256"])
    typical_g, generic_g = medians(read(SRC / "train.json"))
    out = []
    for r in read(CAFE / "photos.json"):
        user = users[r["photo"]]
        photo_file = ROOT / r["path"]
        check(photo_file, r["image_sha256"])
        assert r["image_sha256"] == phases[r["photo"]]["sha256"]
        photo_total = phases[r["photo"]]["results"]["ingredient_sum_15"]["grams"]
        with Image.open(photo_file) as raw, torch.inference_mode():
            tokens = torch.tensor(encode_single_rgb_batch([ImageOps.exif_transpose(raw).convert("RGB")], model,
                                  "cpu", validate=True), dtype=torch.float32)
            vector = network(tokens)[0][0].tolist()
        estimates = project_weights(user["menu"], typical_g, dict(zip(model_info["names"], vector, strict=True)),
                                    generic_g, photo_total, user["net_g"])
        raw = estimates[selection["chosen"]["raw"]]
        ask = min(zip(user["menu"], raw, strict=True), key=lambda x: (-x[1], x[0]))[0]
        out.append({"photo": r["photo"], "group": r["group"], "image_sha256": r["image_sha256"], **user,
                    "supported": [k in typical_g for k in user["menu"]], "rgb_total_g": photo_total,
                    "estimates": estimates, "one_question": ask})
    write_new(OUT / "predictions.json", out)
    write_new(OUT / "prediction_lock.json", {"utc": now(), "predictions_sha256": digest(OUT/"predictions.json"),
              "selection_sha256": digest(OUT/"selection.json"), "user_inputs_sha256": digest(OUT/"user_inputs.json"),
              "protocol_sha256": digest(OUT/"protocol.json"), "predictor_sha256": digest(CODE), "count": len(out),
              "external_generic_g": generic_g, "external_known_names": len(typical_g),
              "per_item_truth_input": False, "one_item_request_locked_before_lookup": True})
    print("Locked", len(out), "external predictions and one-item questions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "prepare_menu", "predict"))
    phase = parser.parse_args().phase
    for key, value in read(OUT/"protocol.json")["source_sha256"].items():
        check(ROOT/key, value)
    {"fit": fit, "prepare_menu": prepare_menu, "predict": predict}[phase]()
