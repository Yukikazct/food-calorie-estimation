"""Recover anonymous meal groups from the original DFood-TJ capture records."""
import argparse
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from fetch_dfood_portion_images import ARCHIVE_SIZE, DIRECTORY_OFFSET, CachedRanges, read_members, source_directory
from prepare_chinese_portions import DATASET, ROOT, TRUTH_SHA256, excel_rows
from prepare_dishseg_pilot import digest_file, write_json

OUT = ROOT / "data/processed/chinese_plate_meals_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook-range", type=Path)
    args = parser.parse_args()
    directory, files, stops = source_directory()
    books = [f for f in files if f.filename.endswith(("truth.xls","truth_raw.xlsx"))]
    if args.workbook_range:
        blocks = {DIRECTORY_OFFSET:directory, books[0].header_offset:args.workbook_range.read_bytes()}
        with ZipFile(CachedRanges(blocks,ARCHIVE_SIZE)) as archive:
            raw = archive.read(books[-1])
    else:
        raw = read_members([books[-1]],stops[books[-1].filename],directory)[0]
    if sha256(raw).hexdigest() != TRUTH_SHA256:
        raise ValueError("Weighing workbook differs")
    photos = {r["id"]:r for r in json.loads((DATASET/"photos.json").read_text())}
    records, unknown, raw_to_group, events = {}, {}, {}, defaultdict(set)
    for row in excel_rows(raw):
        key = row.get("A")
        if key not in photos:
            continue
        group = photos[key]["patient_group"]
        if raw_to_group.setdefault(row["B"],group) != group:
            raise ValueError("Inconsistent anonymous participant key")
        match = re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})/?(Breakfast|Lunch|Dinner)",row["C"])
        try:
            if not match:
                raise ValueError("Incomplete capture date")
            y,m,d,meal = match.groups()
            event = (date(int(y),int(m),int(d)), ("Breakfast","Lunch","Dinner").index(meal))
        except ValueError:
            unknown[key] = None
            continue
        records[key] = (group,event)
        events[group].add(event)
    if (set(records) | set(unknown)) != set(photos) or len(raw_to_group) != len(set(raw_to_group.values())):
        raise ValueError("Capture groups differ from measured photo index")
    ordinals = {g:{meal:i for i,meal in enumerate(sorted(meals))} for g,meals in events.items()}
    targets = {key:f"{g}-m{ordinals[g][event]:03d}" for key,(g,event) in records.items()}
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"meals.json",{**targets,**unknown})
    counts = Counter(targets.values())
    write_json(OUT/"source.json",{"source_sha256":TRUTH_SHA256,"photos_sha256":digest_file(DATASET/"photos.json"),
               "participants":len(events),"photos_with_meal":len(targets),"invalid_date":len(unknown),"recorded_meals":len(counts),
               "meals_with_multiple_photos":sum(n>1 for n in counts.values()),
               "scope":"One source participant, capture date and meal type define a meal. Only ordinal meal identifiers are retained. A meal may include several plates or captures with different weighed contents."})
    print(len(targets),"photos",len(counts),"recorded meals")


if __name__=="__main__":
    main()
