"""Inventory the CC0 DFood-TJ V3 portion source without downloading clinical photos."""
import argparse
from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DOI = "10.57760/sciencedb.28012"
DOWNLOAD = "https://china.scidb.cn/download?fileId="
IMAGE_ARCHIVE = DOWNLOAD + "cb2751a22a516c057913e15b7d3cc5c4"
ARCHIVE_SIZE = 4247942139
TRUTH_MEMBER = "DFoodTJ-F-Nutr/truth/truth_raw.xlsx"
TRUTH_SHA256 = "b85d4490194d54a9b04abfe67cfe4ca58e3982e736f4ad967f06b75e58266d51"
DENSITY_ARCHIVE = DOWNLOAD + "c308bb046a736249b8223b8baa0de335"
DENSITY_MD5 = "bd3045278be348211ba9ebaca02454e0"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class RemoteArchive:
    def __init__(self):
        self.position = 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = offset + (0, self.position, ARCHIVE_SIZE)[whence]
        if position < 0:
            raise OSError("Negative ZIP offset")
        self.position = position
        return position

    def read(self, count=-1):
        count = ARCHIVE_SIZE - self.position if count < 0 else min(count, ARCHIVE_SIZE - self.position)
        if count <= 0:
            return b""
        if count > 4 * 1024**2:
            raise ValueError("Refusing to download large archive entries")
        start, end = self.position, self.position + count - 1
        request = Request(IMAGE_ARCHIVE, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=30) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_SIZE}":
                raise ValueError("Official server did not honor the fixed archive range")
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Incomplete archive range")
        self.position += count
        return data


def image_key(value):
    value = value.strip()
    key = PurePosixPath(value).stem if value.lower().endswith(".png") else value
    return str(int(key)) if key.isascii() and key.isdigit() else key


def worksheet_values(raw):
    with ZipFile(BytesIO(raw)) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in entry.findall(".//x:t", NS))
                      for entry in strings.findall("x:si", NS)]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//x:sheetData/x:row", NS)
        for row in rows:
            selected = {}
            for cell in row.findall("x:c", NS):
                column = cell.attrib["r"].rstrip("0123456789")
                if column not in ("A", "D", "F"):
                    continue
                value = cell.findtext("x:v", "", NS)
                if cell.get("t") == "s":
                    value = shared[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(node.text or "" for node in cell.findall(".//x:t", NS))
                selected[column] = value.strip()
            yield selected


def summarize(raw, photo_keys):
    rows = worksheet_values(raw)
    if next(rows, None) != {"A": "Image ID", "D": "Food Name", "F": "Weight (g)"}:
        raise ValueError("Unexpected source workbook schema")
    counts = Counter()
    dish_counts = Counter()
    matched_images = set()
    for row in rows:
        counts["rows_after_header"] += 1
        image_id, dish, grams = (row.get(column, "") for column in ("A", "D", "F"))
        if not any((image_id, dish, grams)):
            counts["blank_rows"] += 1
            continue
        try:
            weight = float(grams)
        except ValueError:
            counts["invalid_or_missing_weight_rows"] += 1
            continue
        if not math.isfinite(weight) or weight <= 0:
            counts["invalid_or_missing_weight_rows"] += 1
            continue
        counts["positive_finite_grams_rows"] += 1
        key = image_key(image_id)
        if key not in photo_keys:
            counts["positive_weight_rows_without_archive_image"] += 1
        elif not dish:
            counts["positive_weight_rows_without_dish_name"] += 1
        else:
            counts["positive_named_rows_joined_to_archive_image"] += 1
            dish_counts[dish] += 1
            matched_images.add(key)
    return {**counts, "archive_png_images": len(photo_keys), "images_with_matched_named_weights": len(matched_images),
            "distinct_matched_food_names_as_written": len(dish_counts), "top_named_row_counts": dish_counts.most_common(15)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/dfood_tj_v3/source_audit.json")
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "data/processed"):
        parser.error("Use a new output under data/processed")

    with ZipFile(RemoteArchive()) as archive:
        photo_keys = [image_key(PurePosixPath(member).name) for member in archive.namelist() if member.lower().endswith(".png")]
        if len(photo_keys) != 3280 or len(set(photo_keys)) != len(photo_keys):
            raise ValueError("Unexpected image list or ambiguous image identifiers")
        raw = archive.read(TRUTH_MEMBER)
    if sha256(raw).hexdigest() != TRUTH_SHA256:
        raise ValueError("The portion workbook changed")
    report = summarize(raw, set(photo_keys))

    density_path = ROOT / "data/raw/dfood_tj_v3/DFoodTJ-Nutr.zip"
    if density_path.exists():
        density = density_path.read_bytes()
    else:
        with urlopen(DENSITY_ARCHIVE, timeout=30) as response:
            density = response.read(50523)
    if len(density) != 50522 or md5(density).hexdigest() != DENSITY_MD5:
        raise ValueError("Density archive does not match Science Data Bank V3 metadata")
    if not density_path.exists():
        density_path.parent.mkdir(parents=True, exist_ok=True)
        with density_path.open("xb") as stream:
            stream.write(density)

    result = {"doi": DOI, "source_version": "V3", "license": "CC0-1.0 (DataCite metadata)",
              "image_archive_bytes": ARCHIVE_SIZE, "truth_member_sha256": TRUTH_SHA256,
              "density_archive_sha256": sha256(density).hexdigest(), "counts": report,
              "scope": "Archive image names and truth workbook read in memory; no photos or individual patient/date rows stored. "
                       "Counts are label rows, not independently weighed portion counts, verified crops, or model scores."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
