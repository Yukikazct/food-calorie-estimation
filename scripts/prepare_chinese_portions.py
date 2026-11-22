"""Bind DFood-TJ weighed rows to photos using both official workbooks and food IDs."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from audit_dfood_tj import NS, TRUTH_SHA256
from fetch_dfood_portion_images import RAW, ROOT, read_members, source_directory
from prepare_ecustfd_portion_mass import XLRD_SHA256

SUMMARY_SHA256 = "af7206cc890883779135cc5955845a8b2acb6df30226cb599c8a093404d69c82"
DENSITY_SHA256 = "36eb81b01fae2a946f9515dd63b17477133c236920f5b4289f0ddf4db5d90105"
DATASET = ROOT / "data/processed/chinese_portions_v2"
NUTRIENTS = ["Carbohydrate (g)", "Fat (g)", "Protein (g)", "Fiber (g)", "Calorie (kcal)"]


def excel_rows(raw, *, sheet=1):
    with ZipFile(BytesIO(raw)) as book:
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(node.text or "" for node in entry.findall(".//x:t", NS)) for entry in strings.findall("x:si", NS)]
        worksheet = ET.fromstring(book.read(f"xl/worksheets/sheet{sheet}.xml"))
        for row in worksheet.findall(".//x:sheetData/x:row", NS):
            values = {}
            for cell in row.findall("x:c", NS):
                value = cell.findtext("x:v", "", NS)
                if cell.get("t") == "s":
                    value = shared[int(value)]
                if value.strip():
                    values[cell.attrib["r"].rstrip("0123456789")] = value.strip()
            yield values


def food_table():
    path = RAW.parent / "DFoodTJ-Nutr.zip"
    if sha256(path.read_bytes()).hexdigest() != DENSITY_SHA256:
        raise ValueError("Changed food reference archive")
    with ZipFile(path) as archive:
        rows = excel_rows(archive.read("DFoodTJ-Nutr/density.xlsx"))
        header = next(rows)
        if [header[k] for k in "ABCM"] != ["Food ID", "Food Chinese Name", "Food English Name", "Energy mass density (kcal/g)"]:
            raise ValueError("Unexpected food density columns")
        foods = {}
        for row in rows:
            key = int(row["A"])
            kcal = Decimal(row["M"]) * 100
            if key in foods or not row["B"] or not 0 < kcal <= 1000:
                raise ValueError("Invalid reference food")
            foods[key] = {"id": key, "name": row["B"], "name_en": row["C"], "kcal_per_100g": float(kcal)}
    return foods


def summary_rows(raw):
    wheel = ROOT / "data/raw/ecustfd_audit_v1/tools/xlrd-2.0.2-py2.py3-none-any.whl"
    if sha256(wheel.read_bytes()).hexdigest() != XLRD_SHA256:
        raise ValueError("Excel reader digest differs")
    sys.path.insert(0, str(wheel))
    import xlrd
    sheet = xlrd.open_workbook(file_contents=raw).sheet_by_index(0)
    if sheet.row_values(0) != ["Image ID", "Food ID", *NUTRIENTS]:
        raise ValueError("Unexpected summary columns")
    summary = {}
    for i in range(1, sheet.nrows):
        name, ids, *amounts = sheet.row_values(i)
        if name in summary:
            raise ValueError("Duplicate aggregate photo")
        summary[name] = ([int(x) for x in json.loads(ids)], [Decimal(str(v)) for v in amounts])
    return summary


def build(raw, summary, filenames, foods):
    rows = excel_rows(raw)
    header = next(rows)
    if [header[k] for k in "ABCDEFGHIJK"] != ["Image ID", "Patient ID", "Date", "Food Name", "Food ID", "Weight (g)", *NUTRIENTS]:
        raise ValueError("Unexpected item columns")
    groups = {}
    for row in rows:
        if "A" in row:
            image_id = row["A"]
            if image_id in groups or image_id not in filenames:
                raise ValueError("Unexpected photo sequence")
            groups[image_id] = []
        groups[image_id].append(row)
    if groups.keys() != filenames or groups.keys() != summary.keys():
        raise ValueError("Item, photo and summary indices do not match")
    reasons = Counter()
    clean = []
    # Group all captures of a participant together. Do not persist source IDs or dates.
    subjects = sorted({r[0]["B"] for r in groups.values()}, key=lambda k: sha256(("participant-split-v1/"+k).encode()).digest())
    for image_id, group in groups.items():
        item_ids = [int(r["E"]) for r in group]
        codes, nutrients = summary[image_id]
        if sorted(item_ids) != sorted(codes):
            reasons["composite_food_id_disagreement"] += 1
            continue
        if any(code not in foods or r["D"].casefold() != foods[code]["name_en"].casefold()
               for code, r in zip(item_ids, group, strict=True)):
            reasons["weighed_name_and_reference_id_disagree"] += 1
            continue
        if any(r.get("B") != group[0]["B"] or r.get("C", group[0]["C"]) != group[0]["C"] for r in group):
            reasons["capture_group_disagreement"] += 1
            continue
        # Both books publish rounded nutrient values. Allow up to one last decimal cent per item.
        sums = [sum(Decimal(r[k]) for r in group) for k in "GHIJK"]
        if any(abs(a-b) > Decimal(".01")*(len(group)+1) for a,b in zip(sums, nutrients, strict=True)):
            reasons["nutrient_total_disagreement"] += 1
            continue
        masses = defaultdict(Decimal)
        for code, r in zip(item_ids, group, strict=True):
            grams = Decimal(r["F"])
            if not grams.is_finite() or not 0 < grams <= 5000 or code not in foods:
                raise ValueError("Invalid measured food weight")
            masses[code] += grams
        subject = subjects.index(group[0]["B"])
        clean.append({"id": image_id, "patient_group": f"g{subject:03d}", "raw_rows": len(group),
                      "portions": [{"food_id": k, "grams": float(v)} for k,v in sorted(masses.items())],
                      "grams": float(sum(masses.values()))})
    return clean, dict(reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--workbook-range", type=Path, help="Previously fetched official contiguous workbooks, checked against both fixed hashes")
    parser.add_argument("--menu", type=Path, help="Also export the verified food references for the local app")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/"data/processed"):
        parser.error("Use a new processed directory")
    directory, entries, stops = source_directory()
    books = [e for e in entries if e.filename.endswith(("truth.xls","truth_raw.xlsx"))]
    if args.workbook_range:
        from fetch_dfood_portion_images import ARCHIVE_SIZE, DIRECTORY_OFFSET, CachedRanges
        cache = {DIRECTORY_OFFSET: directory, books[0].header_offset: args.workbook_range.read_bytes()}
        with ZipFile(CachedRanges(cache, ARCHIVE_SIZE)) as archive:
            summary, raw = [archive.read(book) for book in books]
    else:
        summary, raw = read_members(books, stops[books[-1].filename], directory)
    if sha256(raw).hexdigest() != TRUTH_SHA256 or sha256(summary).hexdigest() != SUMMARY_SHA256:
        raise ValueError("Changed reference workbook")
    foods = food_table()
    names = {Path(e.filename).stem for e in entries if e.filename.endswith(".png")}
    rows, exclusions = build(raw, summary_rows(summary), names, foods)
    used = {v["food_id"] for row in rows for v in row["portions"]}
    args.output.mkdir(parents=True)
    for filename, data in (("photos",rows), ("menu",[foods[k] for k in sorted(used)]),
                           ("source", {"doi":"10.57760/sciencedb.28012","version":"V3","license":"CC0-1.0",
                                       "photos":len(rows),"portions":sum(len(r["portions"]) for r in rows),
                                       "raw_rows":sum(r["raw_rows"] for r in rows),"foods":len(used),"exclusions":exclusions,
                                       "raw_sha256":TRUTH_SHA256,"summary_sha256":SUMMARY_SHA256,
                                       "scope":"Named dish total per photo, no per-instance box or mask."})):
        (args.output/f"{filename}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print((args.output/"source.json").read_text())
    if args.menu:
        write_menu(args.menu, [foods[k] for k in sorted(used)])


def menu_data(rows):
    return {"source": "https://doi.org/10.57760/sciencedb.28012", "version": "DFood-TJ V3",
            "source_member": "DFoodTJ-Nutr/density.xlsx", "column": "Energy mass density (kcal/g)",
            "archive_sha256": DENSITY_SHA256,
            "unit": "kcal_per_100g", "foods": rows}


def write_menu(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(menu_data(rows),stream,ensure_ascii=False,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
