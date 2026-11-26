"""Audit local, user-attested weighed photo exports and split assignments."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.annotations import SPLITS
from foodcal.data import file_hash, load_config
from foodcal.nutrition import RECIPE_INGREDIENTS_PATH, chinese_menu_entries, load_nutrition, usda_reference_entries
from foodcal.weighed_photo import validate_weighed_photo


IMAGE_LIMIT = 8_000_000  # Same limit as annotations.image_identity.
RECORD_LIMIT = 12_000_000  # The browser export must fit its API's request limit.
ASSIGNED_SPLITS = tuple(split for split in SPLITS if split != "unassigned")
CONFIG = ROOT / "configs/clean_v2.json"


def nutrition_entries(config):
    entries = load_nutrition(ROOT / config["nutrition"]["path"])["entries"]
    variants = usda_reference_entries(entries)
    entries.update(chinese_menu_entries())
    entries.update(variants)
    entries.update(load_nutrition(RECIPE_INGREDIENTS_PATH)["entries"])
    return entries


def known_food101_splits(manifest):
    raw = manifest.read_bytes()
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if not {"sha256", "split"}.issubset(rows.fieldnames or []):
        raise ValueError("Food-101 清单缺少 sha256 或 split 字段")
    known = {}
    for row in rows:
        digest, split = row["sha256"], row["split"]
        if (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or split not in ASSIGNED_SPLITS or known.setdefault(digest, split) != split):
            raise ValueError(f"Food-101 清单有无效或冲突的 SHA/划分，行 {rows.line_num}")
    return known, sha256(raw).hexdigest()


def image_index(folder):
    by_hash = defaultdict(list)
    for path in sorted(folder.iterdir()):
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= IMAGE_LIMIT:
            by_hash[file_hash(path)].append(path)
    return by_hash


def match_image(document, images):
    identity = document.get("image") if isinstance(document, dict) else None
    if not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str):
        raise ValueError("记录缺少原图 SHA-256")
    candidates = images.get(identity["sha256"], [])
    if not candidates:
        raise ValueError("图片目录内没有与记录 SHA-256 一致的原图")
    filename = identity.get("filename", "")
    if not isinstance(filename, str):
        raise ValueError("图片文件名格式无效")
    basename = PurePosixPath(filename.replace("\\", "/")).name
    identity["filename"] = basename
    return next((path for path in candidates if path.name == basename), candidates[0])


def pixel_digest(raw):
    with Image.open(io.BytesIO(raw)) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
    digest = sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def audit(records, images, food101_manifest, entries):
    records, images, food101_manifest = (Path(path).resolve() for path in (records, images, food101_manifest))
    record_paths = [path for path in sorted(records.iterdir())
                    if path.suffix.lower() == ".json" and not path.is_symlink() and path.is_file()]
    if not record_paths:
        raise ValueError("记录目录内没有 JSON 记录")
    known, manifest_sha = known_food101_splits(food101_manifest)
    available_images = image_index(images)
    seen_files, seen_pixels = set(), set()
    groups, participants, counts, rows = {}, {}, Counter(), []
    for path in record_paths:
        try:
            with path.open("rb") as handle:
                record_bytes = handle.read(RECORD_LIMIT + 1)
            if len(record_bytes) > RECORD_LIMIT:
                raise ValueError("实称样本 JSON 超过 12 MB")
            document = json.loads(record_bytes)
            image_path = match_image(document, available_images)
            with image_path.open("rb") as handle:
                image_bytes = handle.read(IMAGE_LIMIT + 1)
            record = validate_weighed_photo(document, entries, image_bytes)
            image_sha = record["image"]["sha256"]
            if image_sha in seen_files:
                raise ValueError("同一原图 SHA-256 出现在两条记录中")
            image_pixel_sha = pixel_digest(image_bytes)
            if image_pixel_sha in seen_pixels:
                raise ValueError("EXIF 校正后的 RGB 像素相同，不能重复提交同一画面")
            seen_files.add(image_sha)
            seen_pixels.add(image_pixel_sha)
            source = record["source"]
            split = source["split"]
            food101_split = known.get(image_sha)
            if split in ASSIGNED_SPLITS:
                if food101_split is not None and split != food101_split:
                    raise ValueError(f"不能更改已知 Food-101 图片的划分（原分组 {food101_split}）")
                group = (source["dataset"], source["group_id"])
                if groups.setdefault(group, split) != split:
                    raise ValueError("同一数据集的同一餐次或场景跨训练、验证或测试划分")
                participant = source["participant_id"]
                if participant and participants.setdefault(participant, split) != split:
                    raise ValueError("同一参与者跨训练、验证或测试划分")
            counts[split] += 1
            rows.append({"record_path": str(path), "record_sha256": sha256(record_bytes).hexdigest(),
                         "image_path": str(image_path), "image_sha256": image_sha,
                         "image_pixel_sha256": image_pixel_sha, "source": source,
                         "food101_manifest_split": food101_split, "portions": len(record["portions"]),
                         "regions": sum(len(portion["regions"]) for portion in record["portions"])})
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return {"schema_version": 1, "kind": "foodcal_weighed_photo_intake_audit",
            "scope": "用户声明、照片哈希及尺寸、读数算术和划分一致性核验。实际称量和许可需另行审核。测试样本留在 runs/，与训练数据隔离。",
            "image_pixel_digest": "SHA-256 over ASCII widthxheight: and EXIF-oriented RGB pixel bytes",
            "directories": {"records": str(records), "images": str(images)},
            "food101_manifest": {"path": str(food101_manifest), "sha256": manifest_sha},
            "split_counts": {split: counts[split] for split in SPLITS}, "draft_records": counts["unassigned"],
            "assigned_dataset_meals": len(groups), "assigned_participants": len(participants), "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="Local weighed-photo JSON directory")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing the original images")
    parser.add_argument("--output", type=Path, required=True, help="A new audit JSON file")
    parser.add_argument("--food101-manifest", type=Path, help="Override the manifest in configs/clean_v2.json")
    args = parser.parse_args()
    try:
        config = load_config(CONFIG)
        manifest = args.food101_manifest or ROOT / config["data"]["manifest"]
        report = audit(args.records, args.images, manifest, nutrition_entries(config))
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        print(f"已审计 {len(report['records'])} 条用户声明记录，草稿 {report['draft_records']} 条。{args.output}")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f"实称记录审计失败：{exc}\n")


if __name__ == "__main__":
    main()
