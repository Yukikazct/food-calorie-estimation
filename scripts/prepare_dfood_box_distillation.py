"""Freeze separate DFood-TJ inputs for teacher labels and matched box supervision."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from audit_external_dfood_localization import dishseg_history, instance_targets, verified_pairs
from prepare_dish_localizer_expansion import UniquePhotos
from prepare_dishseg_overlap import hard_pairs
from prepare_dishseg_pilot import ROOT, difference_hash, digest_file, write_json


PROCESSED = ROOT / "data/processed"
RAW = ROOT / "data/raw/dfood_tj_v3/seg_range_probe_v1"
DATASET = PROCESSED / "dfood_box_distill_v1"
SLICES = {"reserved": (("dfood_tj_seg_probe_v1", 0, 12), ("dfood_tj_seg_external_audit_v1", 12, 48)),
          "held_out": (("dfood_tj_seg_adapt_dev_v1", 132, 60),),
          "training": (("dfood_tj_seg_adapt_train_v1", 60, 72), ("dfood_tj_seg_adapt_train_extra_v1", 192, 72))}


def checked_index(path, skip, total, seen):
    source = json.loads(path.read_text())
    ids = set(source["sample_ids"])
    if source.get("skip", 0) != skip or len(ids) != total or ids & seen:
        raise ValueError(f"Overlapping or unexpected archive slice: {path}")
    seen.update(ids)


def read_external(raw, source, role, dataset, known, rejected):
    for entry, image_bytes, mask_bytes in verified_pairs(raw, source, allow_probe=role == "reserved"):
        photo_id = entry["id"]
        with Image.open(BytesIO(image_bytes)) as photo, Image.open(BytesIO(mask_bytes)) as mask:
            image = photo.convert("RGB")
            fingerprint = difference_hash(image)
            if image.size != mask.size or mask.mode != "L" or f"{fingerprint:016x}" != entry["image_dhash"]:
                raise ValueError(f"Incompatible photo or instance mask: {photo_id}")
            row = {"id": photo_id, "source_name": entry["image_member"], "source_sha256": entry["image_sha256"],
                   "dhash": entry["image_dhash"], "mask_sha256": entry["mask_sha256"]}
            if role != "reserved":
                if not mask.getbbox():
                    rejected.append({"id": photo_id, "role": role, "reason": "empty_mask"})
                    continue
                if not known.add(row["source_name"], row["source_sha256"], fingerprint):
                    rejected.append({"id": photo_id, "role": role, "reason": "source_or_visual_duplicate"})
                    continue
                objects, _ = instance_targets(mask)
                path = f"images/{role}/{photo_id}.jpg"
                image.thumbnail((640, 640))
                image.save(dataset / path, quality=95)
                row.update(path=path, sha256=digest_file(dataset / path), objects=objects, hard_pairs=hard_pairs(objects))
            yield row


def prepare(raw, dataset):
    sources, seen = {}, set()
    for role, slices in SLICES.items():
        sources[role] = []
        for name, skip, total in slices:
            path = PROCESSED / name / "sample.json"
            checked_index(path, skip, total, seen)
            sources[role].append(path)
    dataset.mkdir()
    parts, rejected = {}, []
    parts["reserved"] = [row for path in sources["reserved"] for row in read_external(raw, path, "reserved", dataset, None, rejected)]
    known = UniquePhotos([*dishseg_history(), *parts["reserved"]])
    for role in ("held_out", "training"):
        (dataset / "images" / role).mkdir(parents=True)
        parts[role] = [row for path in sources[role] for row in read_external(raw, path, role, dataset, known, rejected)]
        if not parts[role] or not any(len(row["objects"]) > 1 for row in parts[role]):
            raise ValueError(f"Partition lacks enough data to audit multi-instance transfer: {role}")
    for role, rows in parts.items():
        write_json(dataset / f"{role}.json", rows)
    distribution = {role: dict(Counter(len(row["objects"]) for row in parts[role])) for role in ("held_out", "training")}
    write_json(dataset / "protocol.json", {"sources": {str(path.relative_to(ROOT)): digest_file(path)
                for paths in sources.values() for path in paths}, "manifests": {role: digest_file(dataset / f"{role}.json") for role in parts},
                "rejected": rejected, "instance_counts": distribution, "reserved_count": len(parts["reserved"]),
                "deduplication": "Source name, source SHA-256 and dHash Hamming distance <= 5; reserved and holdout take precedence",
                "script_sha256": digest_file(Path(__file__)), "scope": "Visible class-free geometry; no dish names or mass labels"})
    print(json.dumps(distribution), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=DATASET)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROCESSED):
        parser.error("Use a new directory under data/processed")
    prepare(args.raw.resolve(), output)
