"""Coin-calibrated top/side FastSAM silhouette experiment with a locked grouped development gate."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
from xml.etree import ElementTree

import numpy as np

from prepare_ecustfd_portion_mass import COMMIT, fetch_objects, git_blob_sha1, source_bytes, voc_box
from score_foodlmm_mass import digest, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/reference_silhouette_mass_v1"
SOURCE = ROOT / "data/processed/ecustfd_portion_mass_v1/manifest.csv"
RAW = ROOT / "data/raw/ecustfd_audit_v1"
SIDE = ROOT / "data/raw/ecustfd_reference_side_v1"
GIT = RAW / "official_git_metadata"
MODEL = ROOT / "models/fastsam/FastSAM-s.pt"
MODEL_SHA = "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"
ARMS = ("mask_top", "mask_two", "mask_knn")
CONTROLS = ("class_median", "bbox_top", "bbox_two")
ROLES = {"development": ("train", "val"), "final": ("test",)}


def rank(s):
    return hashlib.sha256(("foodcal-ecust-reference-masks-v1/" + s).encode()).hexdigest()


def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": 1,
        "source": f"https://github.com/Liang-yc/ECUSTFD-resized-/tree/{COMMIT}",
        "source_manifest_sha256": digest(SOURCE),
        "segmentation_model": "https://github.com/ultralytics/assets/releases/tag/v8.4.0",
        "checkpoint": "FastSAM-s.pt",
        "checkpoint_sha256": MODEL_SHA,
        "selection": "Within each original split keep all source physical portion IDs and classes. Use at most three deterministic hash-ranked paired captures per portion ID and class. Never split physical groups. Read only training and validation photos until the gate passes.",
        "inputs": "User-specified known dish identity and coarse box, confirmed 25 mm flat coin and its annotated major-axis box in each view. Boxes are upstream VOC simulations of correct user prompts. Select a FastSAM object using max box IoU, minimum .5, >=80% mask inside user box, native area >=64 pixels, clip to the confirmed box. No fallback to bbox as a food mask. A side view must have the same food identity, portion and view index. No dish mass or raw volume provided to segmentation.",
        "geometry": "A_top measured from the RGB-selected segmented food mask using 2.5 cm/reference diameter. Top proxy A_top^1.5. Paired proxy A_top times mean physical side silhouette height (side mask area / side horizontal span). These are empirical predictors, not volume measurements; camera angle and food shape affect them.",
        "estimators": "Class-specific training physical-group medians for mass and log-proxies. Shared slope chosen from {0.25,.5,.75,1} by leave-one-physical-group-out training error. mask_knn averages masses of up to three same-class training-group neighbors in [log(top area),log(side mean height)], weighted by inverse log-distance with offset .15. Minimum three independent class training groups. Fit and compare all arms on matched valid pairs.",
        "evaluation": "Choose mask arm by training leave-one-group-out group-balanced MAE, ties follow listed arm order. Only access final photos/targets if fixed arm reduces both development per-serving and group-balanced MAE by >=10% vs training class median and is no worse on both than the better bbox control by group MAE. Require mask coverage >=80% of geometry-valid development source rows and >=8 scored dev groups. Report all exclusions and multi-food subsets. No claim of autonomous dish/coin localization.",
        "FastSAM": {"imgsz": 640, "confidence": 0.4, "iou": 0.9, "retina_masks": True},
        "arms": list(ARMS),
        "controls": list(CONTROLS),
    }
    p = OUT / "protocol.json"
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError("Frozen silhouette protocol changed")
    if not p.exists():
        write(p, protocol)
    if digest(MODEL) != MODEL_SHA:
        raise ValueError("FastSAM checkpoint differs")
    return p


def git(*args, stdin=None):
    return subprocess.run(
        ["git", "-C", str(GIT), *args],
        input=stdin,
        capture_output=True,
        check=True,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    ).stdout


def xml_info(rel, food, tree):
    raw = (GIT / rel).read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != tree[rel]:
        raise ValueError("Source XML changed")
    root = ElementTree.fromstring(raw)
    classes = defaultdict(list)
    wh = tuple(int(root.findtext("size/" + k)) for k in ("width", "height"))
    for obj in root.findall("object"):
        box = voc_box([int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        classes[obj.findtext("name")].append(box)
    if len(classes[food]) != 1 or len(classes["coin"]) != 1:
        return None
    box, coin = classes[food][0], classes["coin"][0]
    if not all(0 <= b[0] < b[2] <= wh[0] and 0 <= b[1] < b[3] <= wh[1] for b in (box, coin)):
        return None
    return {
        "food_box": list(box),
        "coin_box": list(coin),
        "size": list(wh),
        "visible_food_count": sum(len(v) for k, v in classes.items() if k != "coin"),
    }


def selected(stage):
    lockfile = lock()
    if stage == "final":
        result = json.loads((OUT / "development_metrics.json").read_text())
        if not result["gate_passed"] or result["protocol_sha256"] != digest(lockfile):
            raise ValueError("Development gate did not pass; final photos not accessed.")
    tree = {}
    groups = defaultdict(list)
    for line in git("ls-tree", "-r", COMMIT).decode().splitlines():
        header, name = line.split("\t")
        tree[name] = header.split()[2]
    with SOURCE.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] not in ROLES[stage]:
                continue
            groups[r["split"], r["source_portion_id"], r["class_name"]].append(r)
    samples = []
    rejected = []
    for rows in groups.values():
        for r in sorted(rows, key=lambda x: rank(x["instance_id"]))[:3]:
            src = r["source_xml"]
            side = re.sub(r"T(?=\(\d+\)\.xml$)", "S", src)
            if side == src or side not in tree:
                rejected.append({"id": r["instance_id"], "reason": "side_annotation_absent"})
                continue
            top = xml_info(src, r["class_name"], tree)
            sv = xml_info(side, r["class_name"], tree)
            if top is None or sv is None:
                rejected.append(
                    {"id": r["instance_id"], "reason": "coin_or_target_box_unavailable"}
                )
                continue
            photo = "JPEGImages/" + Path(side).with_suffix(".JPG").name
            if photo not in tree:
                rejected.append({"id": r["instance_id"], "reason": "side_photo_absent"})
                continue
            samples.append(
                {
                    "id": r["instance_id"],
                    "split": r["split"],
                    "source_portion": r["source_portion_id"],
                    "group": r["physical_group_id"],
                    "food": r["class_name"],
                    "actual": float(r["measured_grams"]),
                    "top_path": r["image_path"],
                    "top_sha": r["image_sha256"],
                    "side_source": photo,
                    "side_blob": tree[photo],
                    "side_path": str((SIDE / Path(photo).name).relative_to(ROOT)),
                    "top_input": top,
                    "side_input": sv,
                }
            )
    return sorted(samples, key=lambda r: r["id"]), rejected


def fetch_side(samples):
    SIDE.mkdir(parents=True, exist_ok=True)
    sources = {row["side_source"]: row["side_blob"] for row in samples}
    missing = [name for name in sources if not (SIDE / Path(name).name).exists()]
    if missing:
        fetch_objects(GIT, sources, missing)
    for name, oid in sources.items():
        path = SIDE / Path(name).name
        if path.exists():
            if git_blob_sha1(path.read_bytes()) != oid:
                raise ValueError(f"Changed side photograph: {name}")
            continue
        data = source_bytes(GIT, sources, name)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(path)


def iou(box, rect):
    x = max(0, min(box[2], rect[2]) - max(box[0], rect[0]))
    y = max(0, min(box[3], rect[3]) - max(box[1], rect[1]))
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (rect[2] - rect[0]) * (rect[3] - rect[1])
    return x * y / max(1, a + b - x * y)


def outline(result, meta):
    box = meta["food_box"]
    coin = meta["coin_box"]
    scale = 2.5 / max(coin[2] - coin[0], coin[3] - coin[1])
    base = {
        "scale_cm_px": scale,
        "box_area_cm2": (box[2] - box[0]) * (box[3] - box[1]) * scale**2,
        "box_height_cm": (box[3] - box[1]) * scale,
        "mask": None,
    }
    if result.masks is None:
        return base
    boxes = result.boxes.xyxy.cpu().numpy()
    threshold = 0.5
    idx = max(range(len(boxes)), key=lambda j: iou(box, boxes[j]))
    overlap = float(iou(box, boxes[idx]))
    if overlap < threshold:
        return base
    mask = result.masks.data[idx].cpu().numpy().astype(bool)
    if list(mask.shape[::-1]) != meta["size"]:
        raise ValueError("Mask dimensions differ from verified source")
    x1, y1, x2, y2 = box
    inside = mask[y1:y2, x1:x2]
    area = int(inside.sum())
    containment = area / max(1, int(mask.sum()))
    if area < 64 or containment < 0.8:
        return base
    y, x = np.where(inside)
    base["mask"] = {
        "box_iou": overlap,
        "inside_fraction": containment,
        "area_px": area,
        "area_cm2": area * scale**2,
        "span_width_px": int(x.max() - x.min() + 1),
        "mean_height_cm": area / (x.max() - x.min() + 1) * scale,
    }
    return base


def extract(stage, views):
    import torch
    from ultralytics import FastSAM

    samples, rejected = selected(stage)
    selection = {
        "protocol_sha256": digest(OUT / "protocol.json"),
        "samples": samples,
        "geometry_excluded": rejected,
    }
    frozen = OUT / (stage + "_cohort.json")
    if frozen.exists() and json.loads(frozen.read_text()) != selection:
        raise ValueError("Source selection changed")
    if not frozen.exists():
        write(frozen, selection)
    print(
        "Selected",
        len(samples),
        "paired targets;",
        len(rejected),
        "annotation exclusions",
        flush=True,
    )
    if "side" in views:
        fetch_side(samples)
        print("Verified paired source files", flush=True)
    observations = defaultdict(list)
    for r in samples:
        if digest(ROOT / r["top_path"]) != r["top_sha"]:
            raise ValueError("Top RGB mismatch")
        for view in views:
            observations[r[view + "_path"]].append((r["id"], view, r[view + "_input"]))
    journal = OUT / (stage + "_shapes.jsonl")
    completed = (
        {r["path"] for r in [json.loads(s) for s in journal.read_text().splitlines()]}
        if journal.exists()
        else set()
    )
    paths = sorted(set(observations) - completed)
    model = FastSAM(str(MODEL))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Separate calls per image preserve the original non-square inference letterbox.
    with journal.open("a") as f:
        for index, path in enumerate(paths, 1):
            result = model(
                str(ROOT / path),
                device=device,
                imgsz=640,
                conf=0.4,
                iou=0.9,
                retina_masks=True,
                verbose=False,
                save=False,
            )[0]
            row = {
                "path": path,
                "items": [
                    {"id": i, "view": v, **outline(result, m)} for i, v, m in observations[path]
                ],
            }
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            if index % 50 == 0 or index == len(paths):
                print(index, "/", len(paths), "images", flush=True)


def features(stage):
    selection = json.loads((OUT / (stage + "_cohort.json")).read_text())
    shapes = {}
    for line in (OUT / (stage + "_shapes.jsonl")).read_text().splitlines():
        for item in json.loads(line)["items"]:
            k = (item["id"], item["view"])
            if k in shapes:
                raise ValueError("Duplicate outline")
            shapes[k] = item
    rows = []
    for r in selection["samples"]:
        a = shapes[r["id"], "top"]
        b = shapes[r["id"], "side"]
        candidate = {k: r[k] for k in ("id", "split", "food", "group", "actual", "source_portion")}
        candidate.update(
            mixed=r["top_input"]["visible_food_count"] > 1,
            mask_top_ok=bool(a["mask"]),
            mask_side_ok=bool(b["mask"]),
            bbox_top=math.log(a["box_area_cm2"] ** 1.5),
            bbox_two=math.log(a["box_area_cm2"] * b["box_height_cm"]),
        )
        if a["mask"] and b["mask"]:
            area = a["mask"]["area_cm2"]
            height = b["mask"]["mean_height_cm"]
            candidate.update(
                mask_top=1.5 * math.log(area),
                mask_two=math.log(area * height),
                vector=[math.log(area), math.log(height)],
            )
        rows.append(candidate)
    return rows, selection["geometry_excluded"]


def summary(rows, key):
    if not rows:
        return None
    gs = defaultdict(list)
    for r in rows:
        gs[r["group"]].append(abs(r["actual"] - r[key]))
    return {
        "n": len(rows),
        "groups": len(gs),
        "mae": mean(e for a in gs.values() for e in a),
        "group_mae": mean(mean(a) for a in gs.values()),
        "bias": mean(r[key] - r["actual"] for r in rows),
    }


def make_centers(rows):
    seen = defaultdict(list)
    for r in rows:
        seen[r["food"], r["group"]].append(r)
    return {
        k: {
            **{
                arm: median(r[arm] for r in group)
                for arm in ("bbox_top", "bbox_two", "mask_top", "mask_two", "actual")
            },
            "vector": [median(r["vector"][i] for r in group) for i in (0, 1)],
        }
        for k, group in seen.items()
    }


def estimates(r, centers, slopes, leave=False):
    others = [
        v
        for (food, g), v in centers.items()
        if food == r["food"] and (not leave or g != r["group"])
    ]
    if len(others) < 3:
        return None
    prior = median(v["actual"] for v in others)
    out = {"class_median": prior}
    for arm, slope in slopes.items():
        center = median(v[arm] for v in others)
        out[arm] = prior * math.exp(slope * (r[arm] - center))
    distances = sorted((math.dist(r["vector"], v["vector"]), v["actual"]) for v in others)[:3]
    weights = [1 / (dist + 0.15) for dist, _ in distances]
    out["mask_knn"] = sum(w * g for w, (_, g) in zip(weights, distances)) / sum(weights)
    return out


def develop():
    rows, bad = features("development")
    usable = [r for r in rows if r.get("vector")]
    train = [r for r in usable if r["split"] == "train"]
    val = [r for r in usable if r["split"] == "val"]
    centers = make_centers(train)
    model_arms = ("bbox_top", "bbox_two", "mask_top", "mask_two")
    slope_scores = {}
    for beta in (0.25, 0.5, 0.75, 1.0):
        fit = {arm: beta for arm in model_arms}
        paired = [{**r, **p} for r in train if (p := estimates(r, centers, fit, True))]
        slope_scores[beta] = {a: summary(paired, a) for a in model_arms}
    fit = {
        arm: min(slope_scores, key=lambda b: slope_scores[b][arm]["group_mae"])
        for arm in model_arms
    }
    internal = [{**r, **p} for r in train if (p := estimates(r, centers, fit, True))]
    cv = {arm: summary(internal, arm) for arm in CONTROLS + ARMS}
    chosen = min(ARMS, key=lambda a: cv[a]["group_mae"])
    bbox = min(("bbox_top", "bbox_two"), key=lambda a: cv[a]["group_mae"])
    validation = [{**r, **p} for r in val if (p := estimates(r, centers, fit))]
    metrics = {a: summary(validation, a) for a in CONTROLS + ARMS}
    dev_rows = [r for r in rows if r["split"] == "val"]
    usable_val = [r for r in dev_rows if r.get("vector")]
    if {r["group"] for r in train} & {r["group"] for r in dev_rows}:
        raise ValueError("Training and validation share a physical food group")
    scored_ids = {r["id"] for r in validation}
    repeated = defaultdict(list)
    for row in validation:
        repeated[row["source_portion"], row["food"]].append(row[chosen])
    spans = [max(v) - min(v) for v in repeated.values() if len(v) >= 2]
    coverage = len(usable_val) / len(dev_rows)
    gate = (
        bool(metrics[chosen])
        and coverage >= 0.8
        and metrics[chosen]["groups"] >= 8
        and all(
            metrics[chosen][k] <= 0.9 * metrics["class_median"][k]
            and metrics[chosen][k] <= metrics[bbox][k]
            for k in ("mae", "group_mae")
        )
    )
    result = {
        "protocol_sha256": digest(OUT / "protocol.json"),
        "selection_sha256": digest(OUT / "development_cohort.json"),
        "shapes_sha256": digest(OUT / "development_shapes.jsonl"),
        "model_selection": "train LOO physical-group-balanced MAE only",
        "slopes": fit,
        "train_loo": cv,
        "candidate": chosen,
        "bbox_control": bbox,
        "validation": metrics,
        "gate_passed": gate,
        "gate": "at least 10% lower row and group MAE than same-food median and no worse than trained bbox control; at least 80% paired mask coverage and 8 scored groups",
        "coverage": {
            "geometry_valid_validation": len(dev_rows),
            "paired_mask_valid_validation": len(usable_val),
            "paired_valid_fraction": coverage,
            "missing_top": sum(not r["mask_top_ok"] for r in dev_rows),
            "missing_side": sum(not r["mask_side_ok"] for r in dev_rows),
            "scored": len(validation),
        },
        "validation_mixed": {
            a: summary([r for r in validation if r["mixed"]], a) for a in CONTROLS + ARMS
        },
        "validation_mixed_geometry_count": sum(r["mixed"] for r in dev_rows),
        "validation_without_class_support": dict(
            Counter(row["food"] for row in usable_val if row["id"] not in scored_ids)
        ),
        "repeat_capture_prediction_range_grams": {
            "cohort": "Same source portion and food photographed at least twice in scored validation",
            "n": len(spans),
            "median": median(spans) if spans else None,
            "max": max(spans, default=None),
        },
        "all_geometry_exclusions": len(bad),
        "centers": [{"food": k[0], "group": k[1], **v} for k, v in centers.items()],
    }
    write(OUT / "development_metrics.json", result)
    write(OUT / "development_predictions.json", validation)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "candidate",
                    "bbox_control",
                    "coverage",
                    "validation",
                    "validation_mixed",
                    "gate_passed",
                )
            },
            indent=2,
        )
    )


def final():
    dev = json.loads((OUT / "development_metrics.json").read_text())
    if not dev["gate_passed"]:
        raise ValueError("Development gate did not pass")
    rows, _ = features("final")
    centers = {(r["food"], r["group"]): r for r in dev["centers"]}
    fit = dev["slopes"]
    test = [{**r, **p} for r in rows if r.get("vector") and (p := estimates(r, centers, fit))]
    report = {
        "development_metrics_sha256": digest(OUT / "development_metrics.json"),
        "candidate": dev["candidate"],
        "metrics": {a: summary(test, a) for a in CONTROLS + ARMS},
        "mixed": {a: summary([r for r in test if r["mixed"]], a) for a in CONTROLS + ARMS},
        "geometry": len(rows),
        "scored": len(test),
    }
    write(OUT / "final_metrics.json", report)
    write(OUT / "final_predictions.json", test)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("plan", "extract-development", "develop", "extract-final", "final")
    )
    parser.add_argument("--view", choices=("top", "side", "both"), default="both")
    args = parser.parse_args()
    stage = args.stage
    if stage == "plan":
        print("Locked", lock())
    elif stage.startswith("extract-"):
        extract(stage.split("-")[1], ("top", "side") if args.view == "both" else (args.view,))
    elif stage == "develop":
        develop()
    else:
        final()
