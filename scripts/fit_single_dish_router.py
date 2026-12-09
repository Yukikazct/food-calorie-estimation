"""Fit and verify the automatic single-dish router with frozen Food-101 and VIREO classifiers."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.model import image_transform, load_classifier
from foodcal.runtime import file_sha256
from foodcal.single_dish import PROFILES, SHARED, dish_key, gate_features, rank_branches

COURSE_MANIFEST = ROOT / "data/processed/food101_10_clean_v2/manifest.csv"
VIREO_RUN = ROOT / "runs/vireofood172_dinobase_20261209"
VIREO_IMAGES = ROOT / "data/raw/vireofood172/images"
COURSE_CHECKPOINT = ROOT / "models/food10/best.pt"
SAMPLE_COUNTS = {"food101": (50, 24, 50), "chinese": (4, 2, 4)}
ROLES = ("fit", "calibration", "test")
SEED = "foodcal-172-router-1"
THRESHOLDS = (.50, .60, .70, .80, .90, .95)


def write(path, obj):
    target = path.with_suffix(".part")
    target.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    target.replace(path)


def sample():
    pools = defaultdict(list)
    with COURSE_MANIFEST.open(encoding="utf8") as source:
        for r in csv.DictReader(source):
            if r["split"] in ("val", "test"):
                path = (COURSE_MANIFEST.parent / r["image_path"]).resolve().relative_to(ROOT)
                pools["food101", r["split"], r["class_name"]].append((path.as_posix(), r["sha256"]))
    cn = json.loads((VIREO_RUN / "selected_rows.json").read_text(encoding="utf8"))
    for split in ("val", "test"):
        for rel, idx, sha in cn[split]:
            path = (VIREO_IMAGES / rel).relative_to(ROOT).as_posix()
            pools["chinese", split, f"vireo_{idx + 1:03d}"].append((path, sha))
    result = {role: [] for role in ROLES}
    for (source, split, label), entries in sorted(pools.items()):
        ordered = sorted(entries, key=lambda row: hashlib.sha256((SEED + ":" + row[1]).encode()).digest())
        fit, cal, test = SAMPLE_COUNTS[source]
        slices = (("fit", ordered[:fit]), ("calibration", ordered[fit:fit + cal])) if split == "val" else (
            ("test", ordered[:test]),)
        for role, chosen in slices:
            result[role].extend({"source": source, "class": label, "path": path, "sha256": sha}
                                for path, sha in chosen)
    return result


class SeenPhotos:
    """Reject close re-encodings across source datasets and gate roles."""
    def __init__(self):
        self.seen = set()
        self.bands = defaultdict(list)
        self.views = []

    def add(self, sha, rgb):
        if sha in self.seen:
            return False
        gray = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "little")
        thumb = np.asarray(rgb.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.int16)
        keys = [(i, (dhash >> (16 * i)) & 65535) for i in range(4)]
        for j in {j for k in keys for j in self.bands[k]}:
            old_hash, old_thumb = self.views[j]
            if (old_hash ^ dhash).bit_count() <= 3 and np.abs(thumb - old_thumb).mean() <= 2:
                return False
        self.seen.add(sha)
        for key in keys:
            self.bands[key].append(len(self.views))
        self.views.append((dhash, thumb))
        return True


@torch.inference_mode()
def infer(rows, seen, course, transform, classes, chinese, device):
    predictions, dropped = [], []
    for start in range(0, len(rows), 12):
        active, imgs = [], []
        for row in rows[start:start + 12]:
            path = ROOT / row["path"]
            if file_sha256(path) != row["sha256"]:
                raise ValueError(f"Photo differs from manifest: {path}")
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            if not seen.add(row["sha256"], rgb):
                dropped.append(row["path"])
                continue
            active.append(row)
            imgs.append(rgb)
        if not active:
            continue
        probs, indices = course(torch.stack([transform(i) for i in imgs]).to(device)).softmax(1).topk(2)
        cn = chinese.predict(imgs)
        for row, fp, fi, cc in zip(active, probs.tolist(), indices.tolist(), cn, strict=True):
            ctop = [classes[i] for i in fi]
            ztop = [r["class_name"] for r in cc[:2]]
            predictions.append({**row, "features": gate_features(fp, [r["probability"] for r in cc[:2]]),
                                "first": [ctop[0], ztop[0]],
                                "correct": [dish_key(top) == dish_key(row["class"]) for top in (ctop[0], ztop[0])]})
    return predictions, dropped


def fit_calibrators(rows):
    X = torch.tensor([r["features"] for r in rows], dtype=torch.float64)
    y = torch.tensor([r["correct"] for r in rows], dtype=torch.float64)
    counts = Counter(r["source"] for r in rows)
    weights = torch.tensor([0.5 / counts[r["source"]] for r in rows], dtype=torch.float64)
    params = torch.zeros(5, 2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([params], max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        losses = F.binary_cross_entropy_with_logits(X @ params[:4] + params[4], y, reduction="none")
        objective = (losses * weights[:, None]).sum() + .5 * params[:4].square().sum() / len(rows)
        objective.backward()
        return objective
    optimizer.step(closure)
    return {key: {"coefficients": params[:4, i].detach().tolist(), "bias": params[4, i].item()}
            for i, key in enumerate(PROFILES)}


def evaluate(rows, gate):
    by_source = defaultdict(Counter)
    for item in rows:
        agreement = len({dish_key(t) for t in item["first"]}) == 1
        order, confident, _ = rank_branches(item["features"], gate, agreement)
        correct = item["correct"][PROFILES.index(order[0])]
        stats = by_source[item["source"]]
        stats.update(n=1, correct=int(correct), decisive=int(confident),
                     decisive_correct=int(confident and correct), agreement=int(agreement))
    return dict(by_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/vireo_course_router_20261209")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    from foodcal.vireo_classifier import HEAD_SHA256, VireoFoodClassifier
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    course, meta = load_classifier(COURSE_CHECKPOINT, args.device)
    chinese = VireoFoodClassifier(device=args.device)
    transform = image_transform(meta["input_size"])
    sets = sample()
    seen, counts, dropped = SeenPhotos(), {}, {}
    def run(role):
        rows, dropped[role] = infer(sets[role], seen, course, transform, meta["class_names"], chinese, args.device)
        counts[role] = dict(Counter(r["source"] for r in rows))
        write(args.out / (role + "-predictions.json"), rows)
        print(role, counts[role], flush=True)
        return rows
    fitted = fit_calibrators(run("fit"))
    gate = {"model": "vireo-course-correctness-v2", "checkpoint_sha256": file_sha256(COURSE_CHECKPOINT),
            "chinese_sha256": HEAD_SHA256, "calibrators": fitted, "minimum_margin": .05,
            "shared_classes": SHARED}
    cal = run("calibration")
    # Lowest predeclared cutoff meeting 90% first-candidate precision on each source;
    # use the most conservative cutoff if the target cannot be met.
    cal_scores = {}
    for cutoff in THRESHOLDS:
        scores = evaluate(cal, {**gate, "minimum_correctness": cutoff})
        cal_scores[str(cutoff)] = scores
        if all(s["decisive"] and s["decisive_correct"] / s["decisive"] >= .90 for s in scores.values()):
            break
    gate["minimum_correctness"] = cutoff
    candidate = args.out / "routing-gate.json"
    write(candidate, gate)
    lock = file_sha256(candidate)
    write(args.out / "selection.json", {"sha256": lock, "calibration": cal_scores, "thresholds": THRESHOLDS,
          "selection": "Lowest cutoff giving >=90% precision on each calibration source, or 0.95 if none qualify."})
    test = run("test")
    if file_sha256(candidate) != lock:
        raise RuntimeError("Gate changed before evaluation")
    report = {"gate_sha256": lock, "counts": counts, "outcomes": evaluate(test, gate), "dropped": dropped,
              "seed": SEED, "per_class_fit_cal_test": SAMPLE_COUNTS, "shared_classes": SHARED,
              "protocol": "Fit and calibration use distinct stratified validation photos; test uses stratified "
                          "official test photos from each classifier. Only exact-equivalent dish IDs receive credit. "
                          "Each source has equal training weight. Exact files and close thumbnail copies are rejected."}
    write(args.out / "report.json", report)
    print(json.dumps(report["outcomes"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
