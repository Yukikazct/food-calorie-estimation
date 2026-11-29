"""Freeze a new DFood-TJ V3 image cohort without private model or evaluation caches."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zlib import crc32

from PIL import Image, ImageOps
import requests

from audit_dfood_tj import DENSITY_ARCHIVE, DOI, TRUTH_MEMBER, TRUTH_SHA256
from fetch_dfood_portion_images import RAW, ROOT, read_members, save, source_directory
from prepare_chinese_portions import DENSITY_SHA256, SUMMARY_SHA256, build, excel_rows, food_table, summary_rows
from prepare_dishseg_pilot import difference_hash, digest_file, write_json
from prepare_ecustfd_portion_mass import XLRD_SHA256, XLRD_URL


OUTPUT = ROOT / "data/processed/dfood_energy_public_v1"
ROLES = ("train", "development", "calibration", "heldout")
LIMITS = dict(zip(ROLES, (160, 30, 25, 25), strict=True))
MIN_GROUPS = dict(zip(ROLES, (4, 2, 2, 2), strict=True))
SEED = "dfood-energy-public-v1"
WHEEL = ROOT / "data/raw/ecustfd_audit_v1/tools/xlrd-2.0.2-py2.py3-none-any.whl"
CAPTURE = re.compile(r"(\d{4})/(\d{1,2})/(\d{1,2})/?(Breakfast|Lunch|Dinner)")


def stable(value):
    return sha256(f"{SEED}/{value}".encode()).digest()


def role(group):
    index = int(group[1:])
    for split, upper in zip(ROLES, (55, 69, 79, 91), strict=True):
        if index < upper:
            return split
    raise ValueError(f"Participant outside the published V3 grouping: {group}")


def cached_small(path, expected_hash, loader, offline):
    if path.is_file():
        payload = path.read_bytes()
    elif offline:
        raise FileNotFoundError(path)
    else:
        payload = loader()
    if sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected bytes in {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, payload)
    return payload


def small_download(url):
    with requests.get(url, timeout=(10, 30)) as response:
        response.raise_for_status()
        return response.content


def source_inputs(offline):
    if offline and not (RAW / "directory.bin").is_file():
        raise FileNotFoundError(RAW / "directory.bin")
    directory, entries, stops = source_directory()
    by_name = {entry.filename: entry for entry in entries}

    def workbook(path, member, digest):
        return cached_small(path, digest, lambda: read_members([by_name[member]], stops[member], directory)[0], offline)

    raw = workbook(RAW / "truth_raw_v3.xlsx", TRUTH_MEMBER, TRUTH_SHA256)
    summary = workbook(RAW / "truth_v3.xls", "DFoodTJ-F-Nutr/truth/truth.xls", SUMMARY_SHA256)
    cached_small(RAW.parent / "DFoodTJ-Nutr.zip", DENSITY_SHA256,
                 lambda: small_download(DENSITY_ARCHIVE), offline)
    cached_small(WHEEL, XLRD_SHA256, lambda: small_download(XLRD_URL), offline)
    menu = food_table()
    photos = {Path(entry.filename).stem: entry for entry in entries
              if entry.filename.startswith("DFoodTJ-F-Nutr/img/") and entry.filename.endswith(".png")}
    if len(photos) != 3280:
        raise ValueError("Official photo catalogue has a different number of entries")
    rows, exclusions = build(raw, summary_rows(summary), set(photos), menu)
    if len({row["patient_group"] for row in rows}) != 91:
        raise ValueError("Official workbook has a different number of participants")
    return raw, menu, photos, rows, exclusions, directory, stops


def representatives(workbook, rows):
    """Keep one representative per anonymous source meal before fetching images."""
    by_photo = {row["id"]: row for row in rows}
    by_capture = defaultdict(list)
    excluded = Counter()
    for line in excel_rows(workbook):
        if (photo := line.get("A")) not in by_photo:
            continue
        group = by_photo[photo]["patient_group"]
        match = CAPTURE.fullmatch(line.get("C", ""))
        try:
            if not match:
                raise ValueError("Incomplete capture date")
            year, month, day, meal_type = match.groups()
            capture = date(int(year), int(month), int(day)), ("Breakfast", "Lunch", "Dinner").index(meal_type)
        except ValueError:
            excluded["unrecoverable_capture"] += 1
            continue
        by_capture[group, capture].append(by_photo[photo])
    by_group = defaultdict(dict)
    captures = defaultdict(list)
    for group, capture in by_capture:
        captures[group].append(capture)
    for group, dates in captures.items():
        for number, capture in enumerate(sorted(dates)):
            meal = f"{group}-m{number:03d}"
            options = by_capture[group, capture]
            mixed = [row for row in options if len(row["portions"]) >= 2]
            if not mixed:
                excluded["no_mixed_photo"] += 1
                continue
            row = min(mixed, key=lambda record: (-len(record["portions"]), stable(record["id"])))
            by_group[group][meal] = row
    return by_group, excluded


def round_robin(by_group, split):
    queues = deque(deque(sorted(meals.items(), key=lambda entry: stable(entry[0])))
                   for group, meals in sorted(by_group.items(), key=lambda item: stable(item[0]))
                   if role(group) == split)
    while queues:
        group = queues.popleft()
        yield group.popleft()
        if group:
            queues.append(group)


def verified_photo(path, entry, directory, stop, offline):
    payload = path.read_bytes() if path.is_file() else None
    cached = payload is not None and len(payload) == entry.file_size and crc32(payload) == entry.CRC
    if not cached:
        if offline:
            raise ValueError(f"Missing or invalid cached official photo: {path}")
        try:
            payload = read_members([entry], stop, directory)[0]
        except (OSError, ValueError, requests.RequestException) as exc:
            raise RuntimeError(f"Could not retrieve official photo {path.name}: {exc}") from exc
    with Image.open(BytesIO(payload)) as source:
        # The release includes JPEG payloads under some official .png member names.
        if source.width * source.height > 20_000_000 or source.format not in ("PNG", "JPEG"):
            raise ValueError(f"Unexpected official photo format or dimensions: {path.name}")
        image = ImageOps.exif_transpose(source).convert("RGB")
        visual = difference_hash(image)
        pixels = sha256(f"{image.width}x{image.height}/".encode() + image.tobytes()).hexdigest()
    if not cached:
        save(path, payload)
    return sha256(payload).hexdigest(), pixels, visual


def freeze(args):
    raw, menu, entries, rows, excluded_labels, directory, stops = source_inputs(args.offline)
    by_group, excluded_captures = representatives(raw, rows)
    args.photos.mkdir(parents=True, exist_ok=True)
    cohorts, truths, rejected = {}, {}, Counter()
    seen_bytes, seen_pixels, preceding = set(), set(), []

    def check(item):
        meal, row = item
        photo = row["id"]
        path = args.photos / (photo + ".png")
        entry = entries[photo]
        digest, pixels, fingerprint = verified_photo(path, entry, directory, stops[entry.filename], args.offline)
        return meal, row, path, digest, pixels, fingerprint

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Keep independent evaluation cohorts first when a match spans roles.
        for split in reversed(ROLES):
            pending = round_robin(by_group, split)
            selected, truth = [], []
            limit = getattr(args, split)
            while len(selected) < limit:
                work = [item for _, item in zip(range(limit - len(selected)), pending)]
                if not work:
                    raise ValueError(f"Too few isolated meals for {split}; use a smaller --{split} cohort")
                for meal, row, path, digest, pixels, fingerprint in executor.map(check, work):
                    if digest in seen_bytes or pixels in seen_pixels:
                        rejected[f"{split}_same_image"] += 1
                        continue
                    group = row["patient_group"]
                    if any(group != participant and (fingerprint ^ other).bit_count() <= 5
                           for participant, other in preceding):
                        rejected[f"{split}_cross_participant_near_duplicate"] += 1
                        continue
                    seen_bytes.add(digest)
                    seen_pixels.add(pixels)
                    preceding.append((group, fingerprint))
                    selected.append({"photo": row["id"], "group": group, "meal": meal,
                                     "role": split, "path": path.relative_to(ROOT).as_posix(),
                                     "image_sha256": digest, "dhash": f"{fingerprint:016x}"})
                    truth.append({k: row[k] for k in ("id", "patient_group", "portions")})
                print(f"{split}: {len(selected)}/{limit} verified photos", flush=True)
            if len({row["group"] for row in selected}) < MIN_GROUPS[split]:
                raise ValueError(f"Too few independent participants in {split}")
            cohorts[split], truths[split] = selected, truth

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        bundle = Path(staging) / "dataset"
        bundle.mkdir()
        write_json(bundle / "menu.json", [menu[k] for k in sorted(menu)])
        write_json(bundle / "manifest.json", {
            "source": {"doi": DOI, "version": "V3", "license": "CC0-1.0", "selection_seed": SEED,
                       "historical_cohorts_reproduced": False, "official_truth_sha256": TRUTH_SHA256,
                       "official_summary_sha256": SUMMARY_SHA256, "official_density_sha256": DENSITY_SHA256,
                       "menu_sha256": digest_file(bundle / "menu.json")},
            "rows": [row for split in ROLES for row in cohorts[split]],
        })
        for split in ROLES:
            write_json(bundle / f"{split}_truth.json", truths[split])
        write_json(bundle / "evaluation_truth.json", truths["development"] + truths["calibration"])
        write_json(bundle / "audit.json", {
            "label_exclusions": excluded_labels, "capture_exclusions": excluded_captures, "duplicate_exclusions": rejected,
            "cohorts": {split: {"meals": len(cohorts[split]),
                               "participants": len({row["group"] for row in cohorts[split]}),
                               "measured_portions": sum(len(row["portions"]) for row in truths[split])}
                        for split in ROLES},
            "selection": "Use fixed participant roles (55/14/10/12), choose the most distinct weighed dishes per "
                         "meal (minimum 2), tie-break by fixed photo hash order, and sample participants round-robin.",
            "duplicate_check": "Compare official ZIP CRCs and SHA-256 for file identity, decoded RGB SHA-256 for "
                               "pixel identity, and Pillow EXIF-normalized 64-bit dHash distance <= 5 across participants.",
        })
        bundle.rename(args.output)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--photos", type=Path, default=RAW / "photos")
    parser.add_argument("--offline", action="store_true", help="Require verified, previously cached assets")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    for split in ROLES:
        parser.add_argument(f"--{split}", type=int, default=LIMITS[split], metavar="MEALS")
    args = parser.parse_args()
    args.output, args.photos = args.output.resolve(), args.photos.resolve()
    if (args.output.exists() or args.output == ROOT / "data/processed"
            or not args.output.is_relative_to(ROOT / "data/processed")):
        parser.error("Use a new cohort directory under data/processed")
    if not args.photos.is_relative_to(ROOT):
        parser.error("The photo cache must be inside the project for portable manifests")
    for split in ROLES:
        if getattr(args, split) < MIN_GROUPS[split]:
            parser.error(f"--{split} needs at least {MIN_GROUPS[split]} meals")
    freeze(args)


if __name__ == "__main__":
    main()
