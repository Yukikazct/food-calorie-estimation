"""Reparse all measured labels and images independently of preparation code."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    directory = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data/processed/fpb_instance_mass_v3")
    manifest = directory / "records.jsonl"
    raw = manifest.read_bytes()
    prepared = json.loads((directory / "preparation.json").read_text())
    assert digest(raw) == prepared["manifest_sha256"]
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    protocol = json.loads((directory / "protocol.json").read_text())
    assert protocol["official_source_split"] == "train_only"
    assert all("/train/images/" in row["image_source"] and "/train/labels/" in row["label_source"] for row in rows)
    assert all("/test/" not in row["image_source"] and "/val/" not in row["image_source"] for row in rows)
    image_rows = defaultdict(list)
    for row in rows:
        image_rows[row["image_source"]].append(row)
    object_lookup = {entry["path"]: entry for entry in json.loads((directory / "source_objects.json").read_text())}
    groups = defaultdict(set)
    ids = set()
    from PIL import Image
    import io
    numeric_mass_signatures = {}
    for path, instances in image_rows.items():
        first = instances[0]
        assert all(row["image_path"] == first["image_path"] and row["label_path"] == first["label_path"] for row in instances)
        image_raw = (ROOT / first["image_path"]).read_bytes()
        label_raw = (ROOT / first["label_path"]).read_bytes()
        assert digest(image_raw) == first["image_sha256"]
        assert digest(label_raw) == first["label_sha256"]
        for source, body in ((path, image_raw), (first["label_source"], label_raw)):
            entry = object_lookup[source]
            assert len(body) == entry["size"]
            if entry.get("lfs_sha256"):
                assert digest(body) == entry["lfs_sha256"]
            else:
                assert hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() == entry["blob_id"]
        with Image.open(io.BytesIO(image_raw)) as image:
            assert image.getexif().get(274, 1) == 1
            assert image.size == (first["width"], first["height"])
            rgb = image.convert("RGB")
            pixel_hash = digest(f"{image.width}x{image.height}:".encode() + rgb.tobytes())
            assert pixel_hash == first["pixel_sha256"]
        expected = []
        for line_number, line in enumerate(label_raw.decode().splitlines()):
            if not line.strip():
                continue
            columns = line.split()
            assert len(columns) == 6
            label = int(columns[0])
            cx, cy, width, height, grams = [Decimal(value) for value in columns[1:]]
            assert all(value.is_finite() for value in (cx, cy, width, height, grams))
            assert 0 < grams <= 5000 and width > 0 and height > 0
            box = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
            box = [float(max(Decimal(0), min(Decimal(1), value))) for value in box]
            expected.append((line_number, label, box, float(grams), grams))
        assert len(expected) == len(instances)
        signature = []
        for row, (line_number, label, box, grams, exact_grams) in zip(sorted(instances, key=lambda row: row["object_index"]), expected):
            assert row["object_index"] == line_number and row["source_class_id"] == label
            assert row["bbox"] == box and row["measured_grams"] == grams
            assert Decimal(row["measured_grams_decimal"]) == exact_grams
            assert row["mass_label_source"] == "upstream_measured_box_label"
            assert row["instance_id"] not in ids
            ids.add(row["instance_id"])
            signature.append((label, format(exact_grams.normalize(), "f")))
            for kind, key in (("component", row["physical_group_id"]), ("coarse", row["coarse_group"]),
                              ("source_sha256", row["image_sha256"]), ("pixels", row["pixel_sha256"])):
                groups[(kind, key)].add(row["split"])
        signature = tuple(sorted(signature))
        groups[("numeric_mass_vector", signature)].add(first["split"])
    crossed = [(kind, str(key), sorted(splits)) for (kind, key), splits in groups.items() if len(splits) != 1]
    if crossed:
        raise ValueError("Cross-split duplicate capture or equivalent weighed scene: " + repr(crossed[:5]))
    report = {"passed": True, "manifest_sha256": digest(raw), "images_redecoded": len(image_rows),
              "instances_reparsed": len(rows), "split_instances": dict(Counter(row["split"] for row in rows)),
              "source_object_hashes_verified": len(image_rows) * 2,
              "cross_split_groups_or_duplicate_pixels": 0, "equivalent_numeric_mass_vectors_crossing": 0,
              "official_test_images_used": False,
              "scope": "Independent byte/object checksum, image orientation/pixels, Decimal label reparse and conservative split checks. Not a physical-identity guarantee or model accuracy result."}
    (directory / "independent_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
