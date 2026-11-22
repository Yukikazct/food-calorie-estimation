"""Compare frozen whole-plate gram estimators on independently weighed, verified single-food plates."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/direct_mass_models_v1/single"
PROCESSED = ROOT / "data/processed"
STUDY = ROOT / "runs/chinese_portion_study_v1"
MIXED = ROOT / "runs/multidomain_food_mass_v1"
DFOOD = PROCESSED / "chinese_portions_v2/photos.json"
N5K = PROCESSED / "nutrition5k_components_v1/records.jsonl"
FPB = PROCESSED / "fpb_instance_mass_v3/records.jsonl"
ECUST = PROCESSED / "ecustfd_portion_mass_v1/manifest.csv"
MEALS = PROCESSED / "chinese_plate_meals_v1/meals.json"
SOURCES = ("dfood", "fpb", "n5k", "ecustfd")
MODELS = ("plate", "frame", "transfer", "transfer_3domain", "omni")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def rank(value):
    return sha256(("foodcal-single-food-v1:" + value).encode()).hexdigest()


def candidates():
    """Membership uses annotation completeness and the fixed source splits, never predictions."""
    dfood = {r["id"]: r for r in read(DFOOD)}
    meal = read(MEALS)
    n5k = {r["sha256"]: r for r in rows(N5K)}
    fpb = defaultdict(list)
    for r in rows(FPB):
        fpb[r["image_sha256"]].append(r)
    for sample in read(MIXED / "manifest.json"):
        source = sample["domain"]
        if source == "dfood":
            photo = sample["key"].removeprefix("dfood_")
            parts = dfood[photo]["portions"]
            if len(parts) != 1:
                continue
            name = f"dfood_{parts[0]['food_id']:03d}"
            actual = parts[0]["grams"]
            unit = meal[photo] + "/" + name
        elif source == "n5k":
            r = n5k[sample["sha256"]]
            parts = [p for p in r["ingredients"] if p["grams"] > 0]
            if len({p["id"] for p in parts}) != 1 or abs(r["balance_difference_grams"]) > 1:
                continue
            name = parts[0]["id"]
            actual = r["total_mass_grams"]
            unit = sample["group"] + "/" + name
        elif source == "fpb":
            parts = fpb[sample["sha256"]]
            if not parts or len({p["source_class"] for p in parts}) != 1:
                continue
            label = ROOT / parts[0]["label_path"]
            if sha(label) != parts[0]["label_sha256"]:
                raise ValueError("FPB annotation identity changed")
            if len([s for s in label.read_text().splitlines() if s.strip()]) != len(parts):
                continue
            name = parts[0]["source_class"]
            actual = sum(p["measured_grams"] for p in parts)
            unit = sample["group"] + "/" + name
        else:
            raise ValueError(source)
        if abs(actual - sample["grams"]) > 0.01:
            raise ValueError(f"Single-food mass does not match source total: {sample['key']}")
        yield {**sample, "food": name, "unit": unit}

    groups = defaultdict(list)
    with ECUST.open(newline="") as stream:
        for r in csv.DictReader(stream):
            groups[r["image_path"]].append(r)
    for path, parts in groups.items():
        first = parts[0]
        kinds = Counter(p["class_name"] for p in parts)
        if len(kinds) != 1:
            continue
        xml = ROOT / "data/raw/ecustfd_audit_v1/official_git_metadata" / first["source_xml"]
        if sha(xml) != first["source_xml_sha256"]:
            raise ValueError("ECUSTFD annotation identity changed")
        labelled = Counter(obj.findtext("name") for obj in ElementTree.fromstring(xml.read_bytes()).findall("object"))
        labelled.pop("coin", None)
        if labelled != kinds:
            continue
        name = first["class_name"]
        role = {"train": "train", "val": "development", "test": "held_out"}[first["split"]]
        group = first["physical_group_id"]
        yield {"key": "ecust_" + Path(path).stem, "domain": "ecustfd", "role": role, "group": group,
               "grams": sum(float(p["measured_grams"]) for p in parts), "food": name,
               "unit": group + "/" + name, "sha256": first["image_sha256"], "path": path}


def image_for(row):
    path = ROOT / row["path"]
    if sha(path) != row["sha256"]:
        raise ValueError("Photo identity changed: " + row["path"])
    with Image.open(path) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


def freeze():
    from prepare_dishseg_pilot import difference_hash

    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        raise ValueError("The single-food cohort is already locked")
    seen = defaultdict(set)
    representatives = {}
    counts = Counter()
    for row in candidates():
        key = row["domain"], row["unit"]
        seen[row["domain"], row["group"]].add(row["role"])
        counts[row["domain"], row["role"]] += 1
        if key not in representatives or rank(row["key"]) < rank(representatives[key]["key"]):
            representatives[key] = row
    if any(len(splits) != 1 for splits in seen.values()):
        raise ValueError("A participant, physical group or capture session crosses roles")
    kept, dropped = [], []
    fingerprints = defaultdict(list)
    role_order = ("held_out", "calibration", "development", "train")
    for row in sorted(representatives.values(), key=lambda r: (role_order.index(r["role"]), rank(r["key"]))):
        bits = int(difference_hash(image_for(row)))
        duplicate = any((bits ^ original).bit_count() <= 5 for role, values in fingerprints.items()
                        if role != row["role"] for original in values)
        if duplicate:
            dropped.append(row["key"])
            continue
        fingerprints[row["role"]].append(bits)
        kept.append(row)
    train = defaultdict(list)
    for row in kept:
        if row["role"] == "train":
            train[row["domain"], row["food"]].append(row["grams"])
    for row in kept:
        reference = train[row["domain"], row["food"]]
        row["train_samples"] = len(reference)
        row["train_dish_median"] = median(reference) if reference else None
    save(OUT / "cohort.json", kept)
    protocol = {
        "target": "Food grams on whole photographed plate after explicit confirmation all edible portions are the same dish; never assign a whole-plate estimate across different foods.",
        "sources": {str(p.relative_to(ROOT)): sha(p) for p in (DFOOD, MEALS, N5K, FPB, ECUST, MIXED/"manifest.json")},
        "eligibility": "DFood exactly one cleaned food ID. Nutrition5k exactly one distinct positive ingredient ID and <=1g discrepancy from scale. FPB and ECUST all original labelled food objects joined to measured masses and one food name only; ECUST official nonfood coin is ignored.",
        "sample": "Frozen participant/physical-group/capture-session roles. Per meal and food (DFood) or collection group and food (others), keep one hash-ranked image; no labels determine view choice. Remove cross-role image dHash <=5 with held_out/calibration/development/train priority. Images from archival datasets, not a sample of product users.",
        "comparison": "Within each source compare paired photo MAE and equal-weight mean of group MAEs with the same-food median over independent representatives in that source's train partition. Report model availability, availability of training median, and paired count separately. No dish-name, measured grams, reference marker, depth sensor, or portion-size metadata is provided to prediction.",
        "public_model_scope": "Foodmass-transfer Nutrition5k-only excludes Nutrition5k and joint three-domain excludes Nutrition5k and FPB because public fit rows could overlap. OmniFood8K evaluated on all four non-Omni collections. Original author preprocessing, weights, no refitting.",
        "gate": "Evaluate deployed plate and frame estimators as fixed references on both roles. Evaluate every public comparator on development first. Advance a public candidate to holdout only if it beats food median both per sample (at least 10%) and group-balanced on development from >=2 independent sources, each with >=20 paired observations, >=5 independent groups, >=80% model response coverage. The same criteria must pass on holdout in >=2 of those sources. A user-facing single-food point estimate requires a model with no >=10% pair-MAE regression on any other sufficiently represented evaluated source in either role. No threshold or class tuning on held-out. No release of single-source or two-participant findings as a general single-food estimate.",
        "candidates": list(MODELS), "raw_single_food_photo_counts": {"/".join(k): v for k,v in counts.items()},
        "near_duplicate_representatives_dropped": dropped, "cohort_sha256": sha(OUT/"cohort.json"),
        "frame_sha256": sha(ROOT/"models/food_mass/best.pt"), "plate_config_sha256": sha(ROOT/"models/chinese-plate/config.json"),
    }
    save(OUT / "protocol.json", protocol)
    print("locked", len(kept), Counter((r["domain"],r["role"]) for r in kept), flush=True)


def eligible(rows_, model):
    if model == "transfer":
        return [r for r in rows_ if r["domain"] != "n5k"]
    if model == "transfer_3domain":
        return [r for r in rows_ if r["domain"] not in ("n5k", "fpb")]
    return rows_


def local_predictions(source, device):
    import torch
    from foodcal.chinese_plate import ChinesePlateEstimator
    from foodcal.mass import MassEstimator
    from prepare_multidomain_mass import feature_path
    from study_multidomain_mass import prior_head

    head = prior_head()
    frame = MassEstimator(ROOT/"models/food_mass/best.pt", device)
    plate = ChinesePlateEstimator(device=device)
    ecust_cache = {r["sha256"]: r for r in read(MIXED/"ecustfd_external/result.json")["rows"]}
    pred = {"plate": {}, "frame": {}}
    with torch.inference_mode():
        for idx,row in enumerate(source):
            if row["domain"] != "ecustfd":
                with np.load(feature_path(row), allow_pickle=False) as feat:
                    if str(feat["source_sha"]) != row["sha256"]:
                        raise ValueError("Feature image mismatch")
                    total = None
                    if feat["plate"].size:
                        total = float(head(torch.from_numpy(feat["clip"].astype(np.float32)).unsqueeze(0))[0].item())
                    full = float(feat["deployed_total"])
            elif row["sha256"] in ecust_cache:
                cached = ecust_cache[row["sha256"]]
                full, total = cached["whole"], cached.get("prior")
            else:
                photo = image_for(row)
                full = frame.estimate(photo)["grams_estimate"]
                result = plate.predict(photo)
                total = (result.get("total") or {}).get("grams")
            pred["plate"][row["key"]] = round(total,1) if total is not None else None
            pred["frame"][row["key"]] = round(full,1)
            if idx % 100 == 0:
                print("local",idx+1,len(source),flush=True)
    return pred


def public_cache(model):
    published = STUDY/"published"
    values = {}
    if model == "transfer_3domain":
        for r in read(ROOT/"runs/chinese_portion_study_v2/foodmass_three_domain/development.json")["rows"]:
            values["dfood_" + r["photo"]] = r["estimated_grams"]
    else:
        for photo, value in read(published/(model+"_development_mps")/"result.json")["predictions"].items():
            values["dfood_" + photo] = value
        for split in ("validation", "test"):
            result = read((published/"omni_fpb" if model == "omni" else STUDY/"public_transfer_fpb")/(split+".json"))
            for r in result["rows"]:
                values["fpb_" + Path(r["photo"]).stem] = r["omni" if model == "omni" else "public"]
    return values


def public_predictions(source, model, device):
    import torch
    from benchmark_public_plate_weights import OmniFood, load_fold, normalized
    from benchmark_foodmass_three_domain import fold_model, predict

    cache = public_cache(model)
    values = {r["key"]: cache[r["key"]] for r in source if r["key"] in cache}
    pending = [r for r in source if r["key"] not in values]
    if not pending:
        return values
    if model == "omni":
        with TemporaryDirectory() as package:
            net = OmniFood(device, Path(package))
            for i,row in enumerate(pending):
                values[row["key"]] = net(image_for(row))
                if i % 20 == 0:
                    print("OmniFood",i+1,len(pending),flush=True)
    else:
        folds = [[] for _ in pending]
        with torch.inference_mode():
            for fold in range(5):
                net = (load_fold if model == "transfer" else fold_model)(fold,device)
                for i in range(0,len(pending),4):
                    batch = torch.cat([normalized(image_for(r),(448,336),Image.Resampling.BICUBIC)
                                       for r in pending[i:i+4]]).to(device)
                    output = net(batch) if model == "transfer" else predict(net, batch)
                    for j,value in enumerate(output.cpu().reshape(-1).tolist()):
                        folds[i+j].append(float(value))
                print(model,"fold",fold+1,"completed",len(pending),flush=True)
                del net
        values.update({r["key"]:float(np.clip(np.exp(mean(f)),10,1500)) for r,f in zip(pending,folds,strict=True)})
    if any(not np.isfinite(v) or v<=0 for v in values.values()):
        raise ValueError("Non-positive or nonfinite public estimate")
    return values


def scores(source, estimates):
    result = {}
    for domain in SOURCES:
        samples = [r for r in source if r["domain"] == domain]
        if not samples:
            continue
        errors = defaultdict(list)
        baseline = defaultdict(list)
        all_estimates = [r for r in samples if estimates.get(r["key"]) is not None]
        pairs = [r for r in all_estimates if r["train_dish_median"] is not None]
        for r in pairs:
            errors[r["group"]].append(abs(estimates[r["key"]] - r["grams"]))
            baseline[r["group"]].append(abs(r["train_dish_median"] - r["grams"]))
        def metrics(groups):
            all_errors = [x for group in groups.values() for x in group]
            return ({"mae":mean(all_errors),"group_mae":mean(mean(group) for group in groups.values()),
                     "median_absolute_error":median(all_errors),"p90_absolute_error":float(np.percentile(all_errors,90))}
                    if all_errors else {})
        a, b = metrics(errors), metrics(baseline)
        represented = len(pairs) >= 20 and len(errors) >= 5
        coverage = len(all_estimates)/len(samples)
        result[domain] = {"eligible":len(samples),"has_train_median":sum(r["train_dish_median"] is not None for r in samples),
                          "returns":len(all_estimates),"coverage":coverage,"paired":len(pairs),"independent_groups":len(errors),
                          "model":a,"same_food_train_median":b,"represented":represented,
                          "pass":bool(represented and coverage >= .8 and a["mae"]<=.9*b["mae"] and a["group_mae"]<b["group_mae"]),
                          "regressed":bool(represented and a["mae"]>=1.1*b["mae"])}
    return result


def run(stage, models, device):
    import torch
    torch.set_num_threads(3)
    protocol = read(OUT/"protocol.json")
    if protocol["cohort_sha256"] != sha(OUT/"cohort.json") or protocol["frame_sha256"] != sha(ROOT/"models/food_mass/best.pt") or protocol["plate_config_sha256"] != sha(ROOT/"models/chinese-plate/config.json"):
        raise ValueError("Study cohort or deployed weights changed")
    source = [r for r in read(OUT/"cohort.json") if r["role"] == stage]
    for model in models:
        if model not in MODELS:
            raise ValueError(model)
        summary = OUT/f"{model}_{stage}.json"
        if summary.exists():
            raise FileExistsError(summary)
        if model in ("plate","frame"):
            names = ["plate","frame"]
            pred = local_predictions(source, device)
        else:
            names = [model]
            if stage == "held_out":
                development = read(OUT/f"{model}_development.json")["scores"]
                if sum(v["pass"] for v in development.values()) < 2:
                    print(model, "did not pass development", flush=True)
                    continue
            pred = {model: public_predictions(eligible(source,model),model,device)}
        for name in names:
            selected = eligible(source,name)
            summary = {"protocol_sha256":sha(OUT/"protocol.json"),"model":name,"role":stage,
                       "scores":scores(selected,pred[name]),"predictions":pred[name]}
            save(OUT/f"{name}_{stage}.json", summary)
            print(name,stage,{s:(x["paired"],x["model"].get("mae"),x["same_food_train_median"].get("mae"),x["pass"]) for s,x in summary["scores"].items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","development","held_out"))
    parser.add_argument("models", nargs="*", default=[])
    parser.add_argument("--device", default="mps", choices=("mps","cpu"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.stage,args.models or ["plate"],args.device)
