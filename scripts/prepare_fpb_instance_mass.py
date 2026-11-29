"""Prepare actual weighed FPB instances from official TRAIN images only.

No model predictions participate in source selection, grouping or split rules.
Existing raw data are retained; resume verifies pinned Git/LFS objects.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import subprocess
import threading
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.file_lock import lock_exclusive

REPO = "issai/Food_Portion_Benchmark"
REVISION = "53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f"
THREAD = threading.local()
REQUEST_LOCK = threading.Lock()
NEXT_REQUEST = 0.


def paced_request():
    global NEXT_REQUEST
    while True:
        with REQUEST_LOCK:
            delay = NEXT_REQUEST - time.monotonic()
            if delay <= 0:
                NEXT_REQUEST = time.monotonic() + .5
                return
        time.sleep(min(delay, 1.))


def server_cooldown(response):
    global NEXT_REQUEST
    from email.utils import parsedate_to_datetime
    value = response.headers.get("Retry-After", "90")
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            delay = 90.
    if not math.isfinite(delay) or delay < 0:
        delay = 90.
    with REQUEST_LOCK:
        NEXT_REQUEST = max(NEXT_REQUEST, time.monotonic() + delay)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_group(path):
    match = re.match(r"(.+?)_(small|average|big|medium|large)(?:_|-)", PurePosixPath(path).name, re.I)
    if match is None:
        return None
    name = re.sub("[^a-z0-9]", "", match[1].lower())
    tier = {"average": "medium", "big": "large"}.get(match[2].lower(), match[2].lower())
    return name + "::" + tier


def select_sources(paths, per_group=4):
    groups, excluded = {}, []
    for path in sorted(paths):
        if "/train/images/" not in path:
            continue
        group = source_group(path)
        if group is None:
            excluded.append(path)
        else:
            groups.setdefault(group, []).append(path)
    selected = []
    for group, members in sorted(groups.items()):
        ranked = sorted(members, key=lambda value: sha256(("fpb-context-v2:" + value).encode()))
        selected.extend({"image_source": path, "coarse_group": group,
                         "label_source": str(PurePosixPath(path.replace("/images/", "/labels/")).with_suffix(".txt"))}
                        for path in ranked[:per_group])
    return selected, excluded


def parse_label(raw, names):
    instances = []
    for index, line in enumerate(raw.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        columns = line.split()
        if len(columns) != 6 or not columns[0].isdigit():
            raise ValueError("FPB标签必须为类别、四个框参数和实测克数六列")
        label = int(columns[0])
        values = [Decimal(value) for value in columns[1:]]
        if label not in names or any(not value.is_finite() for value in values):
            raise ValueError("FPB标签类别或数值无效")
        cx, cy, width, height, grams = values
        box = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
        if (width <= 0 or height <= 0 or not 0 < grams <= 5000
                or any(value < Decimal("-0.000001") or value > Decimal("1.000001") for value in box)):
            raise ValueError("FPB标签框或克数超出有效范围")
        instances.append({"object_index": index, "source_class_id": label, "source_class": names[label],
                          "bbox": [float(min(Decimal(1), max(Decimal(0), value))) for value in box],
                          "measured_grams": float(grams), "measured_grams_decimal": format(grams.normalize(), "f")})
    if not instances or len(instances) > 50:
        raise ValueError("FPB图片需要1至50份真实重量标注")
    return instances


def verify_object(raw, entry):
    if len(raw) != entry["size"]:
        return False
    if entry.get("lfs_sha256"):
        return sha256(raw) == entry["lfs_sha256"]
    header = f"blob {len(raw)}\0".encode()
    return hashlib.sha1(header + raw).hexdigest() == entry["blob_id"]


def download(entry, raw_dir, endpoint):
    import requests
    source = entry["path"]
    name = sha256(source.encode())[:20] + PurePosixPath(source).suffix.lower()
    path = raw_dir / name
    if path.is_file():
        raw = path.read_bytes()
        if verify_object(raw, entry):
            return {**entry, "local_path": str(path.relative_to(ROOT)), "sha256": sha256(raw), "cache_verified": True}
        raise ValueError("已有原始文件与固定来源不一致；未覆盖：" + str(path))
    session = getattr(THREAD, "session", None)
    if session is None:
        session = THREAD.session = requests.Session()
    url = f"{endpoint.rstrip('/')}/datasets/{REPO}/resolve/{REVISION}/{quote(source, safe='/')}?download=true"
    error = None
    for attempt in range(4):
        try:
            paced_request()
            response = session.get(url, timeout=(15, 60))
            if response.status_code == 429:
                server_cooldown(response)
            if response.status_code in (429, 500, 502, 503, 504):
                response.raise_for_status()
            response.raise_for_status()
            raw = response.content
            if not verify_object(raw, entry):
                raise ValueError("下载内容与固定Git/LFS摘要不符：" + source)
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(raw)
            temporary.replace(path)
            return {**entry, "local_path": str(path.relative_to(ROOT)), "sha256": sha256(raw),
                    "http_status": response.status_code, "url": url, "cache_verified": False}
        except (requests.RequestException, ValueError) as exc:
            error = exc
            if attempt < 3:
                time.sleep(min(12, 2 ** attempt))
    raise RuntimeError("固定来源下载失败：" + source) from error


def git_labels(objects, raw_dir, repository):
    """Read fixed raw blobs in one local Git batch, without checkout or hooks."""
    labels = [row for row in objects if "/labels/" in row["path"]]
    repository = (ROOT / repository).resolve()
    commit = subprocess.check_output(["git", "--git-dir", str(repository), "rev-parse", REVISION + "^{commit}"], text=True).strip()
    if commit != REVISION:
        raise ValueError("标签Git库缺少固定数据提交")
    batch = subprocess.run(["git", "--git-dir", str(repository), "cat-file", "--batch"],
                           input="".join(row["blob_id"] + "\n" for row in labels).encode(),
                           capture_output=True, check=True)
    stream = io.BytesIO(batch.stdout)
    receipts = []
    for row in labels:
        header = stream.readline().decode().strip().split()
        if len(header) != 3 or header[0] != row["blob_id"] or header[1] != "blob" or int(header[2]) != row["size"]:
            raise ValueError("固定标签Git对象不存在或类型/大小不匹配")
        body = stream.read(row["size"])
        if stream.read(1) != b"\n" or not verify_object(body, row):
            raise ValueError("标签Git对象校验失败")
        path = raw_dir / (sha256(row["path"].encode())[:20] + ".txt")
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError("原始标签已存在且与固定Git对象不同，未覆盖")
        else:
            temporary = path.with_suffix(".txt.part")
            temporary.write_bytes(body); temporary.replace(path)
        receipts.append({**row, "local_path": str(path.relative_to(ROOT)), "sha256": sha256(body),
                         "source_transport": "local_git_blob_from_fixed_source_revision", "source_revision": REVISION})
    if stream.read():
        raise ValueError("标签Git批量输出含多余内容")
    return receipts


def grouped_splits(samples):
    """Conservative connected components, prior to any training output."""
    parents = list(range(len(samples)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)
    seen = {}
    for index, sample in enumerate(samples):
        signature = sorted((row["source_class_id"], format(Decimal(row["measured_grams_decimal"]).normalize(), "f"))
                           for row in sample["instances"])
        keys = [("coarse", sample["coarse_group"]), ("raw", sample["image_sha256"]),
                ("pixels", sample["pixel_sha256"]),
                ("mass_vector", json.dumps(signature, separators=(",", ":")))]
        for key in keys:
            if key in seen:
                union(index, seen[key])
            else:
                seen[key] = index
    components = {}
    for index, sample in enumerate(samples):
        components.setdefault(find(index), []).append(sample)
    for members in components.values():
        key = "|".join(sorted({row["coarse_group"] for row in members}))
        digest = sha256(("fpb-instance-v2-split-42:" + key).encode())
        fraction = int(digest[:16], 16) / 2 ** 64
        split = "train" if fraction < .70 else "val" if fraction < .85 else "test"
        for row in members:
            row["physical_group_id"] = "fpb_component_" + sha256(key.encode())[:20]
            row["split"] = split
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/fpb_instance_mass_v3")
    parser.add_argument("--raw", default="data/raw/fpb_instance_mass_v2")
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--per-group", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--label-git", help="Local bare source repository containing the fixed source commit")
    args = parser.parse_args()
    if not 1 <= args.per_group <= 12 or not 1 <= args.workers <= 16:
        parser.error("Use 1-12 images per group and 1-16 workers")
    output, raw_dir = (ROOT / args.output).resolve(), (ROOT / args.raw).resolve()
    if not output.is_relative_to(ROOT / "data/processed") or not raw_dir.is_relative_to(ROOT / "data/raw"):
        parser.error("Keep manifests under data/processed and source bytes under data/raw")
    output.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a+") as lock:
        lock_exclusive(lock)
        lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
        _prepare(args, output, raw_dir)


def _prepare(args, output, raw_dir):
    registry_path = ROOT / "runs/per_dish_weight_candidates_v2/fpb_full_api.txt"
    registry = json.loads(registry_path.read_text())
    if registry["sha"] != REVISION:
        raise ValueError("FPB目录版本不符")
    selected, excluded = select_sources([row["rfilename"] for row in registry["siblings"]], args.per_group)
    protocol = {"version": 3, "source_repo": REPO, "source_revision": REVISION,
                "label_transport": "verified_local_git_blobs" if args.label_git else "verified_http_objects",
                "source_registry_sha256": sha256(registry_path.read_bytes()),
                "official_source_split": "train_only", "seed": 42,
                "selection": "Up to N SHA256-ranked filenames per normalized dish-prefix/portion-tier group; no model outputs",
                "per_group": args.per_group, "selected": selected, "unparseable_training_names": excluded,
                "grouping": ["normalized dish-prefix/portion-tier", "identical source bytes", "identical decoded RGB pixels", "identical complete class/measured-mass vectors"],
                "split": "sha256 component-key, 70% train / 15% val / 15% test; no official test images",
                "limitations": "Conservative capture groups; upstream complete physical-portion identity is unavailable. Not an independently validated Chinese data collection.",
                "target": "per_box_measured_grams", "class_supplied_to_model": False,
                "code_sha256": sha256(Path(__file__).read_bytes())}
    protocol_path = output / "protocol.json"
    if protocol_path.is_file() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Preparation protocol changed; choose a new output/raw directory")
    if not protocol_path.exists():
        atomic_json(protocol_path, protocol)
    metadata_path = output / "source_objects.json"
    paths = sorted({row[key] for row in selected for key in ("image_source", "label_source")})
    if metadata_path.is_file():
        objects = json.loads(metadata_path.read_text())
    else:
        from huggingface_hub import HfApi
        api = HfApi(endpoint=args.endpoint, token=False)
        objects = []
        # Keep API batches bounded and record fixed Git/LFS checksums before downloads.
        for offset in range(0, len(paths), 500):
            for row in api.get_paths_info(REPO, paths[offset:offset + 500], revision=REVISION, repo_type="dataset"):
                objects.append({"path": row.path, "size": row.size, "blob_id": row.blob_id,
                                "lfs_sha256": row.lfs.sha256 if row.lfs else None})
            print(json.dumps({"stage": "source_objects", "done": min(offset + 500, len(paths)), "total": len(paths)}), flush=True)
        if {row["path"] for row in objects} != set(paths):
            raise ValueError("Fixed source metadata omitted a selected image or weight label")
        atomic_json(metadata_path, objects)
    if len(objects) != len(paths) or {row["path"] for row in objects} != set(paths):
        raise ValueError("Cached fixed source metadata does not match the complete frozen selection")
    receipts, failed = [], []
    download_objects = objects
    if args.label_git:
        receipts = git_labels(objects, raw_dir, args.label_git)
        download_objects = [row for row in objects if "/labels/" not in row["path"]]
        print(json.dumps({"stage": "git_labels", "verified": len(receipts)}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, row, raw_dir, args.endpoint): row for row in download_objects}
        for future in as_completed(futures):
            try:
                receipts.append(future.result())
            except Exception as exc:
                failed.append({"path": futures[future]["path"], "error": str(exc)})
            if (len(receipts) + len(failed)) % 100 == 0:
                atomic_json(output / "download_progress.json", {"complete": len(receipts), "failed": failed, "total": len(objects)})
                print(json.dumps({"stage": "download", "done": len(receipts), "failed": len(failed), "total": len(objects)}), flush=True)
    atomic_json(output / "download_receipts.json", sorted(receipts, key=lambda row: row["path"]))
    if failed:
        atomic_json(output / "download_failures.json", failed)
        raise RuntimeError(f"{len(failed)} source objects remain unavailable; rerun the unchanged protocol to resume")
    receipts = {row["path"]: row for row in receipts}
    names = {int(key): value for key, value in json.loads((ROOT / "models/fpb-food-weight/config.json").read_text())["id2label"].items()}
    samples, rejected = [], []
    from PIL import Image
    for source in selected:
        image_receipt, label_receipt = receipts[source["image_source"]], receipts[source["label_source"]]
        try:
            instances = parse_label((ROOT / label_receipt["local_path"]).read_bytes(), names)
            with Image.open(ROOT / image_receipt["local_path"]) as image:
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("非1的EXIF方向需要单独变换真值；当前不静默旋转")
                rgb = image.convert("RGB")
                width, height = rgb.size
                if min(width, height) < 4 or width * height > 40_000_000:
                    raise ValueError("Training source size out of bounds")
                pixels = sha256(f"{width}x{height}:".encode() + rgb.tobytes())
                if any((row["bbox"][2] - row["bbox"][0]) * width < 4 or (row["bbox"][3] - row["bbox"][1]) * height < 4 for row in instances):
                    raise ValueError("实例可见区域过小")
            samples.append({**source, "image_path": image_receipt["local_path"],
                            "image_sha256": image_receipt["sha256"], "pixel_sha256": pixels,
                            "label_path": label_receipt["local_path"], "label_sha256": label_receipt["sha256"],
                            "width": width, "height": height, "instances": instances})
        except (ValueError, OSError) as exc:
            rejected.append({**source, "reason": str(exc)})
    samples = grouped_splits(samples)
    records = []
    for sample in samples:
        for instance in sample["instances"]:
            identifier = sha256((sample["image_source"] + "::" + str(instance["object_index"])).encode())[:24]
            records.append({key: value for key, value in sample.items() if key != "instances"} |
                           {**instance, "instance_id": "fpb_" + identifier, "mass_label_source": "upstream_measured_box_label"})
    manifest = output / "records.jsonl"
    raw = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in records).encode()
    manifest.write_bytes(raw)
    atomic_json(output / "excluded_records.json", rejected)
    from collections import Counter
    counts = dict(Counter(row["split"] for row in records))
    if set(counts) != {"train", "val", "test"} or min(counts.values()) < 20:
        raise ValueError("Conservative grouping did not leave adequate train/val/test coverage")
    report = {"prepared": True, "protocol_sha256": sha256(protocol_path.read_bytes()), "manifest_sha256": sha256(raw),
              "images": len(samples), "instances": len(records), "coarse_selected": len(selected), "excluded_images": len(rejected),
              "class_count": len({row["source_class_id"] for row in records}), "split_instances": counts,
              "split_groups": {split: len({row["physical_group_id"] for row in records if row["split"] == split}) for split in counts},
              "source_revision": REVISION, "official_test_used": False, "mass_label_source": "actual upstream six-column weighed labels",
              "prepared_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(output / "preparation.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
