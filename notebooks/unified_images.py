"""Read the published splits and encode RGB photos for the unified training notebook."""

import csv
import gzip
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import PurePosixPath
from typing import NamedTuple

import torch

import train_unified_dishes as study


class Photo(NamedTuple):
    key: str                 # class folder and original filename, including extension
    label: int              # index in the published 180-class head
    sha256: str


def read_split_manifest(path, class_ids):
    """Keep published row order within each data source and split."""
    groups = defaultdict(list)
    label_index = {name: index for index, name in enumerate(class_ids)}
    is_train_val = path.suffix == ".gz"
    stream = gzip.open(path, "rt", encoding="utf-8", newline="") if is_train_val else path.open(
        encoding="utf-8-sig", newline=""
    )
    seen = set()
    with stream:
        for record in csv.DictReader(stream):
            domain = record["dataset"]
            split = record["split"] if is_train_val else "test"
            if domain not in ("vireo", "food101") or split not in (("train", "val") if is_train_val else ("test",)):
                raise ValueError(f"Unexpected source or split: {domain}/{split}")
            path_field, label_field = ("image_path", "true_class_id") if is_train_val else ("archive_path", "truth")
            parts = PurePosixPath(record[path_field]).parts
            key = PurePosixPath(*parts[-2:])
            if len(key.parts) != 2 or key.is_absolute() or ".." in key.parts:
                raise ValueError(f"Invalid image path: {record[path_field]}")
            sha = record["sha256"]
            if sha in seen:
                raise ValueError(f"Duplicate photo digest in {path.name}: {sha}")
            seen.add(sha)
            groups[domain, split].append(Photo(str(key), label_index[record[label_field]], sha))
    return dict(groups)


def verified_image(row, domain, directory):
    """Accept restored class folders or the paths produced by extracting the upstream archive."""
    layouts = [directory, directory / "images"]
    if domain == "vireo":
        for base in (directory, directory / "splitedDataset"):
            layouts.extend((base / "train", base / "eval"))
    elif domain == "food101":
        layouts.append(directory / "food-101/images")
    else:
        raise ValueError(f"Unknown dataset: {domain}")
    found = False
    for base in layouts:
        path = base / row.key
        if path.is_file():
            found = True
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == row.sha256:
                return study.letterbox_tensor(study.read_rgb(BytesIO(data)))
    if found:
        raise ValueError(f"Image differs from the published SHA-256: {row.key}")
    raise FileNotFoundError(f"{row.key} was not found under {directory}. Check the image root in the notebook.")


def encode_rows(rows, domain, directory, encoder, batch_size=48):
    """Stream one batch of verified RGB images at a time through the frozen encoder."""
    features = torch.empty((len(rows), encoder.config.hidden_size), dtype=torch.float16)
    with ThreadPoolExecutor(max_workers=6) as workers:
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            pixels = workers.map(lambda row: verified_image(row, domain, directory), batch)
            features[offset:offset + len(batch)] = study.encode(encoder, list(pixels))
    labels = torch.tensor([r.label for r in rows], device="cuda")
    return features.to(device="cuda", dtype=torch.float32), labels


def historical_features(image_roots):
    """Return a loader when the original local feature archive and its input records are complete."""
    cache = study.DEFAULT_RUN / "food101_features"
    metadata = (study.VIREO / "selected_rows.json", study.VIREO / "protocol.json", study.FOOD_MANIFEST,
                study.AUDIT / "exclusions.json", cache / "protocol.json")
    original_vireo = study.ROOT / "data/raw/vireofood172"
    if (image_roots["vireo"].resolve() != original_vireo.resolve()
            or not (original_vireo / "images").is_dir() or not all(p.is_file() for p in metadata)):
        return None
    records, _, prep = study.input_rows()
    keep = study.filtered_rows(records)
    cache_info = study.read(cache / "protocol.json")
    if (cache_info["rows_sha256"] != study.fingerprint(records["food101"])
            or cache_info["manifest_sha256"] != study.file_sha256(study.FOOD_MANIFEST)
            or cache_info["encoder_sha256"] != study.ENCODER_HASH
            or cache_info["preprocessing_sha256"] != prep["preprocessing_sha256"]):
        raise ValueError("The Food-101 feature cache does not match the release protocol.")
    for domain, directory in (("vireo", study.VIREO / "features"), ("food101", cache)):
        for role, split in records[domain].items():
            if any(not (directory / f"{role}-{offset:06d}.safetensors").is_file()
                   for offset in range(0, len(split), study.CHUNK)):
                return None

    def load(domain, role, rows, encoder):
        indexed = [records[domain][role][i] for i in keep[domain][role]]
        ordered = [(r.key if domain == "vireo" else r.key.removesuffix(".jpg"), r.label, r.sha256) for r in rows]
        if indexed != ordered:
            raise ValueError(f"Published order or labels differ from archived features for {domain}/{role}")
        return study.tensors(domain, role, records, keep, cache, encoder, {})

    return load
