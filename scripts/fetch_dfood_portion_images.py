"""Fetch the released DFoodTJ-F-Nutr food photos by verified ranges, with resumable CRC checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZipFile
from zlib import crc32

import requests
from PIL import Image
from urllib3.exceptions import HTTPError

from audit_dfood_tj import ARCHIVE_SIZE, IMAGE_ARCHIVE, ROOT
from probe_dfood_tj_seg_ranges import CachedRanges

RAW = ROOT / "data/raw/dfood_tj_v3/portion_food_v1"
DIRECTORY_OFFSET = 4247616927
DIRECTORY_HASH = "7ac565f7706b64859bc46915c02f818447edfbf19481d33dca54a87e89b28e5b"


def read_range(start, stop):
    expected = f"bytes {start}-{stop-1}/{ARCHIVE_SIZE}"
    for attempt in range(5):
        try:
            with requests.get(IMAGE_ARCHIVE, headers={"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"},
                              timeout=(15, 70), stream=True) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Official archive returned {response.status_code} {response.headers.get('Content-Range')} for {expected}")
                data = response.raw.read(stop-start+1)
                if len(data) != stop-start:
                    raise ValueError("Short archive range")
                return data
        except (OSError, ValueError, requests.RequestException, HTTPError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as stream:
        stream.write(data)
    Path(stream.name).replace(path)


def source_directory():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "directory.bin"
    directory = path.read_bytes() if path.exists() else read_range(DIRECTORY_OFFSET, ARCHIVE_SIZE)
    if sha256(directory).hexdigest() != DIRECTORY_HASH:
        raise ValueError("Changed DFood-TJ V3 central directory")
    if not path.exists():
        save(path, directory)
    with ZipFile(CachedRanges({DIRECTORY_OFFSET: directory}, ARCHIVE_SIZE)) as archive:
        entries = sorted(archive.infolist(), key=lambda item: item.header_offset)
    stops = {item.filename: stop for item, stop in zip(entries, [e.header_offset for e in entries[1:]]+[DIRECTORY_OFFSET], strict=True)}
    return directory, entries, stops


def read_members(items, stop, directory, fragment_bytes=None):
    start = items[0].header_offset
    if fragment_bytes:
        data = b"".join(read_range(offset, min(offset + fragment_bytes, stop))
                        for offset in range(start, stop, fragment_bytes))
    else:
        data = read_range(start, stop)
    with ZipFile(CachedRanges({DIRECTORY_OFFSET: directory, start: data}, ARCHIVE_SIZE)) as archive:
        return [archive.read(item) for item in items]


def fetch_batch(items, stop, directory, image_dir, fragment_bytes=None):
    missing = []
    for item in items:
        path = image_dir / Path(item.filename).name
        if not path.exists() or path.stat().st_size != item.file_size or crc32(path.read_bytes()) != item.CRC:
            missing.append(item.filename)
    if missing:
        for item, payload in zip(items, read_members(items, stop, directory, fragment_bytes), strict=True):
            if item.filename in missing:
                with Image.open(BytesIO(payload)) as photo:
                    if photo.format not in ("PNG", "JPEG") or photo.width * photo.height > 20_000_000:
                        raise ValueError(f"Unexpected photo encoding or dimensions: {item.filename}")
                    photo.verify()
                save(image_dir / Path(item.filename).name, payload)
    return len(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    parser.add_argument("--batch-mib", type=int, default=12, choices=range(1, 17),
                        help="Maximum grouped range size; use smaller requests to recover incomplete batches")
    parser.add_argument("--fragment-kib", type=int, choices=range(16, 1025), metavar="16..1024",
                        help="Recover missing images individually using bounded HTTP byte ranges")
    args = parser.parse_args()
    directory, entries, stops = source_directory()
    photos = [item for item in entries if item.filename.startswith("DFoodTJ-F-Nutr/img/") and item.filename.endswith(".png")]
    if len(photos) != 3280 or len({Path(p.filename).name for p in photos}) != len(photos):
        raise ValueError("Food photo index changed")
    image_dir = RAW / "photos"
    image_dir.mkdir(exist_ok=True)
    batches, batch = [], []
    for photo in photos:
        if batch and (args.fragment_kib or stops[photo.filename] - batch[0].header_offset > args.batch_mib*1024**2):
            batches.append(batch)
            batch = []
        batch.append(photo)
    batches.append(batch)
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fragment = args.fragment_kib * 1024 if args.fragment_kib else None
        jobs = {pool.submit(fetch_batch, batch, stops[batch[-1].filename], directory, image_dir, fragment): batch for batch in batches}
        for job in as_completed(jobs):
            try:
                done += job.result()
                print(f"Verified {done}/{len(photos)} food photos", flush=True)
            except Exception as exc:
                failed.append((jobs[job][0].filename, str(exc)))
                print("Batch failed", failed[-1], flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} incomplete batches; rerun to retry")


if __name__ == "__main__":
    main()
