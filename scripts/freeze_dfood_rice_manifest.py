"""Seal the reviewed rice targets after checking both originals and both source workbooks."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from fetch_dfood_portion_images import ARCHIVE_SIZE, CachedRanges, DIRECTORY_OFFSET, read_members, source_directory
from prepare_chinese_portions import SUMMARY_SHA256, TRUTH_SHA256, build, excel_rows, food_table, summary_rows
from prepare_dfood_weighed_masks import (
    CLEAN, MEALS, OUT, SPLITS, digest, read, setup, verify,
)
from verify_dfood_rice_mask_reviews import responses


def source_rows(workbook_range):
    directory, files, stops = source_directory()
    books = [member for member in files if member.filename.endswith(("truth.xls", "truth_raw.xlsx"))]
    if workbook_range is None:
        summary, raw = read_members(books, stops[books[-1].filename], directory)
    else:
        ranges = {DIRECTORY_OFFSET: directory, books[0].header_offset: workbook_range.read_bytes()}
        with ZipFile(CachedRanges(ranges, ARCHIVE_SIZE)) as archive:
            summary, raw = [archive.read(book) for book in books]
    if digest(raw) != TRUTH_SHA256 or digest(summary) != SUMMARY_SHA256:
        raise ValueError("Unexpected source workbook")
    names = {Path(f.filename).stem for f in files if f.filename.endswith(".png")}
    clean, _ = build(raw, summary_rows(summary), names, food_table())
    if clean != read(CLEAN):
        raise ValueError("Processed weighed data differs from the verified workbooks")
    raw_counts = Counter()
    rows = excel_rows(raw)
    next(rows)
    for row in rows:
        if "A" in row:
            photo_id = row["A"]
        if int(row["E"]) in (0, 15):
            raw_counts[photo_id] += 1
    return {row["id"]: row for row in clean}, raw_counts


def review_indices(audit, candidates):
    indices, files, observed = {}, {}, set()
    for batch, receipts in audit["sealed_csv_sha256"].items():
        folder = OUT / "blind" / batch
        key_path = OUT / "review_key" / (batch + ".json")
        mapping = read(key_path)
        if observed.intersection(mapping):
            raise ValueError("Blind example repeated across review batches")
        observed.update(mapping)
        a, b = [responses(folder / name, mapping) for name in ("reviewer_a.csv", "reviewer_b.csv")]
        for name, sha in receipts.items():
            if digest((folder / name).read_bytes()) != sha:
                raise ValueError("Review changed after aggregation")
        for path in [key_path, *sorted(folder.glob("*"))]:
            files[str(path.relative_to(OUT))] = digest(path.read_bytes())
        for key, link in mapping.items():
            item = candidates[key]
            if link["nutr"] != item["nutr"] or link["seg"] != item["seg"]:
                raise ValueError("Blind key/source mismatch")
            if a[key] == b[key] and a[key] in link["indices"] and item["target"] in (0, 15):
                indices[key] = link["indices"][a[key]]
    if len(observed) != audit["counts"]["reviewed"]:
        raise ValueError("Reviewed frequency mismatch")
    return indices, files


def seal(workbook_range, *, write):
    dest = OUT / "frozen"
    if write and dest.exists():
        raise FileExistsError("This sample was already sealed")
    accepted = (OUT / "accepted.jsonl").read_bytes()
    audit_data = (OUT / "review_audit.json").read_bytes()
    audit = json.loads(audit_data)
    rows = [json.loads(line) for line in accepted.splitlines()]
    candidates = {r["blind_id"]: r for r in read(OUT / "candidates.json")["cohort"]}
    indices, hashes = review_indices(audit, candidates)
    if len(indices) != len(rows) or set(indices) != {r["id"] for r in rows}:
        raise ValueError("Acceptance differs from independent decisions and source eligibility")
    clean, raw_counts = source_rows(workbook_range)
    _, images, masks, stops = setup()
    roles = {n: role for role, names in read(SPLITS).items() for n in names}
    meals = read(MEALS)
    group_roles = defaultdict(set)
    for row in rows:
        item = candidates[row["id"]]
        evidence = verify(item, images, masks, stops, fetch=False)
        source = clean[item["nutr"]]
        portions = [p for p in source["portions"] if p["food_id"] in (0, 15)]
        if len(portions) != 1 or raw_counts[item["nutr"]] != 1:
            raise ValueError("Raw source did not weigh a unique rice serving")
        expected = {
            "seg": item["seg"], "nutr": item["nutr"], "role": roles[item["nutr"]],
            "group": source["patient_group"], "meal": meals[item["nutr"]],
            "food_id": portions[0]["food_id"], "grams": portions[0]["grams"],
            "image_path": evidence["nutr_path"], "mask_path": evidence["mask_path"],
            "image_sha256": evidence["image_sha256"], "mask_sha256": evidence["mask_sha256"],
            "mask_index": indices[row["id"]],
        }
        if any(row[k] != value for k, value in expected.items()):
            raise ValueError("Source row or silhouette no longer matches")
        if str(row["mask_index"]) not in evidence["areas"]:
            raise ValueError("Chosen mask is absent from the source")
        group_roles[row["group"]].add(row["role"])
    if any(len(roles) != 1 for roles in group_roles.values()):
        raise ValueError("Participant overlaps dataset roles")
    if any(len({r[k] for r in rows}) != len(rows) for k in ("meal", "id", "image_sha256", "seg", "nutr")):
        raise ValueError("Repeated source identity, meal or image")
    result = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest_sha256": digest(accepted), "review_audit_sha256": digest(audit_data),
        "candidates_sha256": digest((OUT / "candidates.json").read_bytes()),
        "raw_workbook_sha256": TRUTH_SHA256, "aggregate_workbook_sha256": SUMMARY_SHA256,
        "reviewed": audit["counts"]["reviewed"], "accepted": len(rows),
        "matched_separate_originals_and_masks": len(rows), "matched_unique_workbook_rice_portions": len(rows),
        "unique_meals": len({r["meal"] for r in rows}), "groups": len(group_roles),
        "accepted_by_role": dict(Counter(r["role"] for r in rows)),
        "groups_by_role": dict(Counter(next(iter(v)) for v in group_roles.values())),
        "blind_source_digests": hashes,
    }
    if write:
        with TemporaryDirectory(dir=OUT) as temporary:
            stage = Path(temporary) / "frozen"
            stage.mkdir()
            (stage / "accepted.jsonl").write_bytes(accepted)
            (stage / "review_audit.json").write_bytes(audit_data)
            (stage / "identity_audit.json").write_text(json.dumps(result, indent=2) + "\n")
            stage.rename(dest)
    print(json.dumps({k: v for k, v in result.items() if k != "blind_source_digests"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook-range", type=Path, help="Local copy of the official contiguous workbook members")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    seal(args.workbook_range, write=args.write)
