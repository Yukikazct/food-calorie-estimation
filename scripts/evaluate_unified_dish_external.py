"""Evaluate the validation-locked 180-way model on the existing 210-photo cohort."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_unified_dish_splits import fingerprint
from foodcal.unified_classifier import UnifiedDishClassifier

ORIGINAL = ROOT / "runs/vireo172_external_course"
RUN = ROOT / "runs/unified_dishes_20261209"
AUDIT = ROOT / "runs/unified_dish_split_audit_20261209"
COHORT_SHA = "2dd306218d31f62adc3ccdaf7627308c8d0fb93a25e57fcd087933afbf5962ef"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    selection = json.loads((RUN / "selection.json").read_text())
    assert digest(RUN / "head.safetensors") == selection["head_sha256"]
    assert digest(RUN / "class_ids.json") == selection["class_ids_sha256"]
    assert digest(RUN / "protocol.json") == selection["protocol_sha256"]
    assert digest(ORIGINAL / "cohort.json") == COHORT_SHA
    rows = json.loads((ORIGINAL / "cohort.json").read_text(encoding="utf-8"))["records"]
    old = json.loads((ORIGINAL / "predictions.json").read_text(encoding="utf-8"))
    assert [p["sha256"] for p in old] == [r["sha256"] for r in rows]
    with np.load(AUDIT / "food_fingerprints.npz", allow_pickle=False) as data:
        fkeys, fd, fp, ft = (data[s] for s in ("keys", "dh", "ph", "thumb"))
    bit_counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    model = UnifiedDishClassifier(json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8")),
                                  device="cuda", model_dir=RUN)
    # Bind the test's local model to the pre-existing signed-by-digest validation receipt.
    model.head_digest = selection["head_sha256"]
    results = []
    for start in range(0, len(rows), 12):
        images, matches = [], []
        for rec in rows[start:start + 12]:
            path = ORIGINAL / "images" / rec["file"]
            assert digest(path) == rec["sha256"]
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            images.append(rgb)
            overlap = set()
            for view in (rgb, ImageOps.mirror(rgb)):
                dh, ph, thumb = fingerprint(view)
                candidates = np.flatnonzero((bit_counts[fd ^ dh].sum(axis=1) <= 6) |
                                            (bit_counts[fp ^ ph].sum(axis=1) <= 6))
                mad = np.abs(ft[candidates].astype(np.int16) - thumb).mean(axis=(1, 2, 3))
                overlap.update(fkeys[candidates[mad <= 12.0]].tolist())
            matches.append(sorted(overlap))
        ranked = model.predict_scoped(images, "auto")
        for rec, prior, top, overlap in zip(rows[start:start + 12], old[start:start + 12], ranked, matches, strict=True):
            preds = [p.get("vireo_id", p["class_name"]) for p in top]
            expected = f"vireo_{rec['vireo_id']:03d}"
            results.append({"file": rec["file"], "sha256": rec["sha256"], "dish": rec["chinese"], "truth": expected,
                            "top3": preds, "correct": preds[0] == expected, "in_top3": expected in preds,
                            "old172_correct": prior["vireo_top3"][0] == prior["vireo_id"],
                            "legacy114_correct": prior["legacy_top3"][0] == prior["legacy_index"],
                            "food101_overlap": overlap})
    def stats(records):
        return {"n": len(records), "top1": sum(r["correct"] for r in records),
                "top3": sum(r["in_top3"] for r in records), "old172_top1": sum(r["old172_correct"] for r in records),
                "legacy114_top1": sum(r["legacy114_correct"] for r in records)}
    cells = Counter((r["correct"], r["old172_correct"]) for r in results)
    out = {"full_vocabulary": 180, "cohort_sha256": COHORT_SHA, "selection_sha256": digest(RUN / "selection.json"),
           "head_sha256": selection["head_sha256"], "food101_images_screened": len(fkeys),
           "food101_overlapping_external_images": sum(bool(r["food101_overlap"]) for r in results),
           "summary": stats(results), "also_excluding_food101_overlap": stats([r for r in results if not r["food101_overlap"]]),
           "per_dish": {dish: stats([r for r in results if r["dish"] == dish]) for dish in sorted({r["dish"] for r in results})},
           "vs172": {"both_correct": cells[True, True], "both_wrong": cells[False, False],
                     "only_180_correct": cells[True, False], "only_172_correct": cells[False, True]}}
    for filename, obj in (("external210_predictions.json", results), ("external210_results.json", out)):
        (RUN / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
