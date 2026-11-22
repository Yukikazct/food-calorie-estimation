"""Screen a frozen Food-101 manifest for cross-split copies for visual review."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


SPLIT_PAIRS = (("train", "val"), ("train", "test"), ("val", "test"))
FIELDS = ("first_id", "first_split", "second_id", "second_split", "same_pixels",
          "phash_distance", "dhash_distance")
PHASH_LIMIT = 10
DHASH_LIMIT = 7
REVIEW_ROWS = 6


def pack_bits(bits):
    return np.packbits(bits.ravel()).view(np.uint64)[0]


def fingerprint(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    pixels = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    pixels.update(rgb.tobytes())
    gray = rgb.convert("L")
    dx, dy = gray.width // 10, gray.height // 10
    crop = gray.crop((dx, dy, gray.width - dx, gray.height - dy))
    phash, dhash = [], []
    for image in (gray, crop):
        rotations = (image, *(image.transpose(angle) for angle in (Image.Transpose.ROTATE_90,
                      Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)))
        for rotated in rotations:
            for variant in (rotated, ImageOps.mirror(rotated)):
                scaled = np.asarray(variant.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
                low = cv2.dct(scaled)[:8, :8].ravel()
                bits = low > np.median(low[1:])
                bits[0] = False
                phash.append(pack_bits(bits))
                edges = np.asarray(variant.resize((9, 8), Image.Resampling.LANCZOS))
                dhash.append(pack_bits(edges[:, 1:] > edges[:, :-1]))
    return pixels.hexdigest(), phash, dhash


def minimum_distance(first, second):
    # For each left crop, compare all orientations of each right crop.
    distances = np.full((len(first), len(second)), 64, dtype=np.uint8)
    for first_hash in first[:, ::8].T:
        for second_hash in second.T:
            current = np.bitwise_count(first_hash[:, None] ^ second_hash[None, :])
            np.minimum(distances, current, out=distances)
    return distances


def cross_split_pairs(rows, pixels, phash, dhash):
    splits = {name: np.array([i for i, row in enumerate(rows) if row["split"] == name])
              for name in ("train", "val", "test")}
    for first_split, second_split in SPLIT_PAIRS:
        first = splits[first_split]
        second = splits[second_split]
        for offset in range(0, len(first), 128):
            block = first[offset:offset + 128]
            p_dist = minimum_distance(phash[block], phash[second])
            d_dist = minimum_distance(dhash[block], dhash[second])
            identical = pixels[block, None] == pixels[None, second]
            for i, j in np.argwhere(identical | (p_dist <= PHASH_LIMIT) | (d_dist <= DHASH_LIMIT)):
                yield (rows[block[i]]["sample_id"], first_split, rows[second[j]]["sample_id"], second_split,
                       bool(identical[i, j]), int(p_dist[i, j]), int(d_dist[i, j]))


def review_sheets(path, pairs, paths):
    for offset in range(0, len(pairs), REVIEW_ROWS):
        batch = pairs[offset:offset + REVIEW_ROWS]
        canvas = Image.new("RGB", (760, len(batch) * 230), "white")
        draw = ImageDraw.Draw(canvas)
        for row, pair in enumerate(batch):
            first, first_split, second, second_split, exact, p_dist, d_dist = pair
            y = row * 230
            draw.text((10, y + 5), f"{offset + row + 1}. pHash {p_dist}, dHash {d_dist}, same pixels: {exact}", fill="black")
            for x, sample, split in ((10, first, first_split), (385, second, second_split)):
                with Image.open(paths[sample]) as source:
                    thumbnail = ImageOps.exif_transpose(source).convert("RGB")
                thumbnail.thumbnail((365, 190), Image.Resampling.LANCZOS)
                canvas.paste(thumbnail, (x, y + 38))
                draw.text((x, y + 22), f"{split}  {sample}", fill="black")
        canvas.save(path / f"review_{offset // REVIEW_ROWS + 1:03}.jpg", quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/food101_10/manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    paths = {row["sample_id"]: manifest.parent / row["image_path"] for row in rows}
    if args.output.exists():
        parser.error("output directory exists; choose a new audit directory")
    if not rows or len(paths) != len(rows) or {row["split"] for row in rows} != {"train", "val", "test"}:
        parser.error("expected unique image IDs and all three splits")
    pixels, phash, dhash = map(np.asarray, zip(*(fingerprint(paths[row["sample_id"]]) for row in rows)))
    pairs = sorted(cross_split_pairs(rows, pixels, phash, dhash),
                   key=lambda row: (not row[4], min(row[5], row[6]), row[5] + row[6], row[0], row[2]))
    args.output.mkdir(parents=True)
    with (args.output / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("review_id", *FIELDS))
        writer.writerows((i, *pair) for i, pair in enumerate(pairs, 1))
    review_sheets(args.output, pairs, paths)
    counts = Counter(row["split"] for row in rows)
    report = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "images_by_split": dict(counts),
        "cross_split_comparisons": sum(counts[a] * counts[b] for a, b in SPLIT_PAIRS),
        "thresholds": {"phash": PHASH_LIMIT, "dhash": DHASH_LIMIT, "any_test_can_nominate": True},
        "views": "EXIF-oriented whole image and central 80%, with right-angle rotations and reflection",
        "candidate_pairs": len(pairs),
        "exact_decoded_pixel_pairs": sum(row[4] for row in pairs),
        "candidates_by_split_pair": dict(Counter(f"{p[1]}:{p[3]}" for p in pairs)),
        "scope": "Candidate screen only. Similar photographs can pass; heavily edited copies can be missed. No predictions or model choices used.",
    }
    payload = json.dumps(report, indent=2) + "\n"
    (args.output / "screening.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
