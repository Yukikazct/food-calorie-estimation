"""Inventory the entire fixed FPB RGB test release and fetch its unique verified images."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from audit_direct_vlm_fpb_test import label_blobs, signature, tree
from prepare_fpb_instance_mass import ROOT, REPO, REVISION, atomic_json, download, sha256, source_group

OUT = ROOT / "runs/fpb_official_test_replay_v1"
RAW = ROOT / "data/raw/fpb_official_test_replay_v1"
ROLES = ("train", "val", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen artifact changed: {path}")
    else:
        atomic_json(path, value)


def rows_by_role():
    rows = {}
    orphans = {}
    for role in ROLES:
        files = tree(role)
        photos = {name[7:]: blob for name, blob in files.items() if name.startswith("images/")}
        labels = {name[7:]: blob for name, blob in files.items() if name.startswith("labels/")}
        rows[role] = [(name, blob, labels[Path(name).with_suffix(".txt").name])
                      for name, blob in sorted(photos.items())]
        orphans[role] = sorted(set(labels) - {Path(name).with_suffix(".txt").name for name in photos})
    return rows, orphans


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, orphans = rows_by_role()
    labels = label_blobs(label for items in rows.values() for _, _, label in items)
    pointers = label_blobs(img for items in rows.values() for _, img, _ in items)
    sampled = {split: set() for split in ("train", "val", "test")}
    manifest = ROOT / "data/processed/fpb_instance_mass_v3/records.jsonl"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        sampled[record["split"]].add(Path(record["image_source"]).name)

    def identity(name, img, label):
        return source_group(name), img, signature(labels[label])

    def seen(source_rows):
        identities = [identity(*row) for row in source_rows]
        return [{value for value in field if value is not None} for field in zip(*identities, strict=True)]

    prior = {role: seen(rows[role]) for role in ("train", "val")}
    for split, names in sampled.items():
        prior["project_" + split] = seen(r for r in rows["train"] if r[0] in names)
    official = [a | b for a, b in zip(prior["train"], prior["val"], strict=True)]
    project_prior = [a | b for a, b in zip(prior["project_train"], prior["project_val"], strict=True)]
    old = read(ROOT / "runs/per_dish_weight_candidates_v2/fpb_samples_v1/manifest.json")["samples"]
    prior_examples = {Path(r["image_source_path"]).name for r in old if r["official_split"] == "test"}
    known_local = {r["sha256"]: r["local_path"] for r in
                   read(ROOT / "data/processed/fpb_instance_mass_v3/download_receipts.json")}
    for example in old:
        for r in example["receipts"]:
            if r["kind"] == "image":
                known_local[r["sha256"]] = r["local_path"]

    overlap = defaultdict(Counter)
    joint = defaultdict(Counter)
    unknown_portions = []
    input_rows = []
    target_rows = []
    for name, img, label in rows["test"]:
        group, _, vector = identity(name, img, label)
        for role, (groups, objects, vectors) in prior.items():
            flags = {"portion_group": group in groups, "identical_rgb": img in objects,
                     "identical_positive_class_grams_vector": vector in vectors}
            overlap[role].update(flags)
            overlap[role]["group_or_rgb_or_weight_vector"] += any(flags.values())
        for role, (groups, objects, vectors) in (("official_train_and_val", official),
                                                  ("project_train_and_val", project_prior)):
            hit_group, hit_rgb, hit_vector = group in groups, img in objects, vector in vectors
            joint[role].update(known_group=int(hit_group), exact_rgb=int(hit_rgb),
                               complete_class_gram_vector=int(hit_vector), missing_tier=int(group is None),
                               group_rgb_or_vector=int(hit_group or hit_rgb or hit_vector))
            if role == "official_train_and_val" and not (hit_group or hit_rgb or hit_vector):
                unknown_portions.append(name)
        raw = pointers[img].decode("ascii").splitlines()
        if len(raw) != 3 or not raw[1].startswith("oid sha256:") or not raw[2].startswith("size "):
            raise ValueError(f"Invalid official LFS pointer: {name}")
        digest, size = raw[1][11:], int(raw[2][5:])
        assert len(digest) == 64
        source = "FPB_Dataset/RGB/test/images/" + name
        local = known_local.get(digest, str((RAW / (sha256(source.encode())[:20] + ".jpg")).relative_to(ROOT)))
        input_rows.append({"photo": name, "path": source, "size": size, "blob_id": img,
                           "lfs_sha256": digest, "local_path": local})
        target_rows.append({"photo": name, "group": group, "label_blob": label,
                            "label_sha256": sha256(labels[label])})
    # Repeated source RGBs retain their independent paths and labels in the official denominator.
    by_rgb = {}
    for row in input_rows:
        first = by_rgb.setdefault(row["lfs_sha256"], row)
        row["local_path"] = first["local_path"]
    counts = Counter()
    for row in target_rows:
        for line in labels[row["label_blob"]].decode().splitlines():
            cells = line.split()
            counts["boxes"] += 1
            counts["positive_grams"] += len(cells) == 6 and float(cells[-1]) > 0
            counts["other_labels"] += len(cells) != 6 or float(cells[-1]) <= 0
    plan = {
        "dataset": REPO, "dataset_revision": REVISION,
        "code_revision": "307a903d49ab073ed83f01c527981aafe5da59b3",
        "method": "Fixed released YOLOv12-S plus 0.25 original grams + 0.75 local context. "
                  "No selection, threshold adjustment, or training on test. Report all official RGB test paths. "
                  "Pair by upstream nearest center <50 source pixels; also report strict same-class IoU. "
                  "Keep unavailable or unscorable cases visible. Paired readout of historical release, "
                  "not an independent generalization test.",
        "selection_sha256": "73768171106783501014063d686ca34461dad3acc1f89f7bbb199943024c26a3",
        "context_checkpoint": "2a26af16e61f0a2f568c54041bc4eb1e9f45a3697f67fe8be3a30e2b7e47cacb",
        "original_checkpoint": "35cde167ab11e4d62a5d87bcf69f88e937972cebaf1a85869b1874e9fbe0eb1c",
    }
    seal(OUT / "plan.json", plan)
    seal(OUT / "images.json", input_rows)
    seal(OUT / "targets.json", target_rows)
    audit = {"split_photos": {role: len(items) for role, items in rows.items()},
             "orphan_labels": orphans, "test_unique_images": len(by_rgb),
             "test_unique_image_bytes": sum(r["size"] for r in by_rgb.values()),
             "official_test_labels": dict(counts), "overlap_test_image_counts": dict(overlap),
             "project_training_manifest_role_images": {k: len(v) for k, v in sampled.items()},
             "known_previous_project_test_examples": sorted(prior_examples),
             "before_download_cached_unique_images": sum(r["lfs_sha256"] in known_local for r in by_rgb.values())}
    seal(OUT / "inventory.json", audit)
    seal(OUT / "overlap_union_verified.json", {"counts": dict(joint), "unlinked_names": unknown_portions,
         "unlinked_food_names": dict(Counter(name.lower().split("_rgb")[0] for name in unknown_portions)),
         "note": "Remaining test paths have no parsed portion tier. Independent physical identity unknown."})
    print(json.dumps(audit, indent=2), flush=True)


def fetch(workers):
    images = read(OUT / "images.json")
    unique = {r["local_path"]: r for r in reversed(images)}
    RAW.mkdir(parents=True, exist_ok=True)
    def fetch_one(row):
        dest = ROOT / row["local_path"]
        if dest.is_file():
            if sha256(dest.read_bytes()) != row["lfs_sha256"]:
                raise ValueError(f"Source changed: {dest}")
        else:
            result = download(row, RAW, "https://hf-mirror.com")
            if result["local_path"] != row["local_path"]:
                raise ValueError("Inconsistent cached path")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fetch_one, r): r for r in unique.values()}
        failures = []
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append((jobs[job]["photo"], str(exc)))
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} unique images checked, {len(failures)} unavailable", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} downloads incomplete; first: {failures[:2]}")
    seal(OUT / "download.json", {"photos": len(images), "unique": len(unique),
                                  "images_manifest_sha256": sha256((OUT / "images.json").read_bytes())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fetch"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    prepare() if args.step == "prepare" else fetch(args.workers)
