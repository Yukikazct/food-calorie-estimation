"""Screen Food-101 against VIREO and itself before fitting the joint classifier."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


ROOT = Path(__file__).resolve().parents[1]
VIREO = ROOT / "data/raw/vireofood172"
SELECTED = ROOT / "runs/vireofood172_dinobase_20261209/selected_rows.json"
FOOD = ROOT / "data/processed/food101_10_clean_v2/manifest.csv"
OUT = ROOT / "runs/unified_dish_split_audit_20261209"
VIREO_CACHE = ROOT / "runs/vireo172_external_course/vireo_fingerprints.npz"
ROLES = ("train", "val", "test")
SHARED = {"gyoza": 128, "spaghetti_bolognese": 169}
ROLE_PRIORITY = {"test": 0, "val": 1, "train": 2}
MAX_DISTANCE = 6
MAX_RGB_MAD = 12.0


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(rgb):
    gray = rgb.convert("L")
    thumb = np.array(rgb.resize((16, 16), Image.Resampling.LANCZOS))
    small = np.array(gray.resize((9, 8), Image.Resampling.LANCZOS))
    dh = np.packbits(small[:, 1:] > small[:, :-1])
    pixels = np.array(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    frequencies = dctn(pixels, type=2, norm="ortho")[:8, :8]
    ph = np.packbits(frequencies > np.median(frequencies))
    return dh, ph, thumb


def save(name, data):
    target = OUT / name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def vireo_signatures():
    keys = []
    for role in ROLES:
        keys.extend((VIREO / "research_split" / f"{role}.txt").read_text().splitlines())
    assert len(keys) == len(set(keys)) == 110241
    if VIREO_CACHE.exists():
        with np.load(VIREO_CACHE, allow_pickle=False) as cache:
            hashes = tuple(cache[key] for key in ("dh", "ph", "thumb"))
        assert all(len(col) == len(keys) for col in hashes)
        # The earlier cache has no key column. Check its expected source ordering.
        for pos in range(0, len(keys), 331):
            with Image.open(VIREO / "images" / keys[pos]) as im:
                actual = fingerprint(ImageOps.exif_transpose(im).convert("RGB"))
            assert all(np.array_equal(a, col[pos]) for a, col in zip(actual, hashes))
    else:
        def read(key):
            with Image.open(VIREO / "images" / key) as im:
                return fingerprint(ImageOps.exif_transpose(im).convert("RGB"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            hashes = tuple(np.stack(col) for col in zip(*pool.map(read, keys)))
    return {key: i for i, key in enumerate(keys)}, hashes


def food_signatures(rows):
    def read(row):
        path = FOOD.parent / row["image_path"].replace("\\", "/")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Changed source file: {row['sample_id']}")
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return (*fingerprint(rgb), *fingerprint(ImageOps.mirror(rgb)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(np.stack(col) for col in zip(*pool.map(read, rows)))


class HashIndex:
    """Four 16-bit blocks, probing zero and one changed bit in each block."""

    def __init__(self, hashes):
        self.hashes = [int.from_bytes(value.tobytes(), "big") for value in hashes]
        self.blocks = [defaultdict(list) for _ in range(4)]
        for i, value in enumerate(self.hashes):
            for part, table in enumerate(self.blocks):
                table[(value >> (part * 16)) & 65535].append(i)

    def candidates(self, packed):
        value = int.from_bytes(packed.tobytes(), "big")
        hits = set()
        for part, table in enumerate(self.blocks):
            chunk = (value >> (16 * part)) & 65535
            hits.update(table.get(chunk, ()))
            for bit in range(16):
                hits.update(table.get(chunk ^ (1 << bit), ()))
        # Up to six changed bits imply at least one block with at most one.
        return {i for i in hits if (value ^ self.hashes[i]).bit_count() <= MAX_DISTANCE}


def main():
    OUT.mkdir(exist_ok=True)
    by_key, sig = vireo_signatures()
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    records = []
    vpos = []
    food_rows = list(csv.DictReader(FOOD.open(encoding="utf-8-sig", newline="")))
    for role in ROLES:
        for key, cid, sha in selected[role]:
            vpos.append(by_key[key])
            records.append(("vireo", role, key, int(cid) + 1, sha))
    count_v = len(records)
    for row in food_rows:
        label = row["class_name"]
        records.append(("food101", row["split"], row["sample_id"], SHARED.get(label, label), row["sha256"]))
    food = food_signatures(food_rows)
    np.savez(OUT / "food_fingerprints.npz", keys=np.array([r["sample_id"] for r in food_rows]),
             dh=food[0], ph=food[1], thumb=food[2])
    all_dh, all_ph, all_thumbs = [np.concatenate((a[vpos], b)) for a, b in zip(sig, food[:3])]
    dh_index, ph_index = HashIndex(all_dh), HashIndex(all_ph)
    parents = list(range(len(records)))
    edges = []

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def link(i, j, method, mad):
        parents[find(i)] = find(j)
        edges.append({"a": records[i][:3], "b": records[j][:3], "method": method, "rgb_mad": mad})

    by_sha = defaultdict(list)
    for i, rec in enumerate(records):
        if i >= count_v:
            for j in by_sha[rec[4]]:
                link(i, j, "exact source bytes", 0)
        by_sha[rec[4]].append(i)
    for offset in range(len(food_rows)):
        i = count_v + offset
        matched = set()
        for k, orientation in ((0, "original"), (3, "mirrored")):
            hits = dh_index.candidates(food[k][offset]) | ph_index.candidates(food[k + 1][offset])
            candidates = np.array(sorted(j for j in hits - matched if j < i), dtype=np.int64)
            if candidates.size:
                distance = np.abs(all_thumbs[candidates].astype(np.int16) - food[k + 2][offset]).mean(axis=(1, 2, 3))
                for j, mad in zip(candidates, distance):
                    if mad <= MAX_RGB_MAD:
                        matched.add(int(j))
                        link(i, int(j), orientation, round(float(mad), 3))
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    excluded = {src: {role: [] for role in ROLES} for src in ("vireo", "food101")}
    removed_groups = []
    for members in groups.values():
        if len(members) == 1:
            continue
        classes = {records[i][3] for i in members}
        keep = None
        if len(classes) == 1:
            keep = min(members, key=lambda i: (ROLE_PRIORITY[records[i][1]], records[i][0], records[i][2]))
        for i in members:
            if i != keep:
                src, role, key, _, _ = records[i]
                excluded[src][role].append(key)
        removed_groups.append({"members": [records[i][:4] for i in members],
                               "kept": None if keep is None else records[keep][:3]})
    for roles in excluded.values():
        for keys in roles.values():
            keys.sort()
    save("matches.json", {"groups": removed_groups, "edges": edges})
    save("exclusions.json", excluded)
    summary = {
        "source_to_unified": SHARED,
        "food101_manifest_sha256": digest(FOOD), "vireo_selected_sha256": digest(SELECTED),
        "vireo_cache_sha256": digest(VIREO_CACHE) if VIREO_CACHE.exists() else None,
        "input_count": dict(Counter(r[0] for r in records)),
        "screen": "Food-101 vs selected VIREO and earlier Food-101; source SHA-256, or whole-image normal/mirrored dHash or DCT pHash Hamming <= 6 AND 16x16 RGB mean absolute difference <= 12/255. Severe crops and edits may remain.",
        "policy": "Union intersecting matches. Remove all conflicting-label components. Otherwise keep one, prioritizing test > val > train, then lexical source/key.",
        "groups": len(removed_groups), "cross_source_groups": sum(len({r[0] for r in g["members"]}) > 1 for g in removed_groups),
        "cross_role_groups": sum(len({r[1] for r in g["members"]}) > 1 for g in removed_groups),
        "conflicting_groups": sum(g["kept"] is None for g in removed_groups),
        "excluded_counts": {s: {r: len(keys) for r, keys in sets.items()} for s, sets in excluded.items()},
        "exclusions_sha256": digest(OUT / "exclusions.json"), "matches_sha256": digest(OUT / "matches.json"),
        "code_sha256": digest(Path(__file__)),
    }
    save("protocol.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
