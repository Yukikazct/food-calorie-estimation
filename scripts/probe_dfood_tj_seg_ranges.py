"""Verify the official ZIP directory and a bounded sample using HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from audit_dfood_tj_seg import ARCHIVE_BYTES, ARCHIVE_MD5, DOI, FILE_ID, inspect_pairs, inventory
from prepare_dishseg_pilot import ROOT, digest_file, stable_key, write_json


URL = "https://china.scidb.cn/download?fileId=" + FILE_ID
TAIL_BYTES = 4 * 1024**2
EXTRA_BYTES = 30 + 2 * 65535


class CachedRanges:
    def __init__(self, cache, size=ARCHIVE_BYTES):
        self.cache = cache
        self.size = size
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        if self.position < 0:
            raise OSError("Negative archive position")
        return self.position

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def read(self, count=-1):
        end = min(self.size, self.position + count) if count >= 0 else self.size
        if end <= self.position:
            return b""
        for offset, payload in self.cache.items():
            if offset <= self.position < end <= offset + len(payload):
                chunk = payload[self.position-offset:end-offset]
                self.position = end
                return chunk
        raise OSError(f"Read outside verified archive ranges: {self.position} – {end}")


def fetch(offset, size, directory, *, reuse=False):
    end = offset + size - 1
    expected = f"bytes {offset}-{end}/{ARCHIVE_BYTES}"
    path = directory / f"entry_{offset}.bin"
    if reuse and path.is_file():
        payload = path.read_bytes()
        if len(payload) != size:
            raise ValueError(f"Incomplete cached range: {path}")
        return payload, {"offset": offset, "size": size, "content_range": expected, "sha256": digest_file(path)}
    request = Request(URL, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=55) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Unexpected archive response at {offset}")
        payload = response.read(size + 1)
    if len(payload) != size:
        raise ValueError(f"Truncated archive response at {offset}")
    with path.open("xb") as stream:
        stream.write(payload)
    return payload, {"offset": offset, "size": size, "content_range": expected, "sha256": digest_file(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=12)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Reuse saved ranges; check every selected member's ZIP CRC")
    args = parser.parse_args()
    output, raw = args.output.resolve(), args.tail_directory.resolve()
    if ((output.exists() and not args.resume) or (output / "sample.json").exists() or not output.is_relative_to(ROOT / "data/processed")
            or not raw.is_relative_to(ROOT / "data/raw") or not 1 <= args.sample <= 72 or args.skip < 0):
        parser.error("Use new processed output and an official tail directory under data/raw")
    offset = ARCHIVE_BYTES - TAIL_BYTES
    tail = (raw / "tail.bin").read_bytes()
    header = (raw / "tail.content_range").read_text().casefold()
    if len(tail) != TAIL_BYTES or f"bytes {offset}-{ARCHIVE_BYTES-1}/{ARCHIVE_BYTES}" not in header:
        raise ValueError("Invalid central directory range")
    cache = {offset: tail}
    with ZipFile(CachedRanges(cache)) as archive:
        images, masks = inventory(archive)
        pairs = sorted(images.keys() & masks.keys(), key=stable_key)
        chosen = pairs[args.skip:args.skip + args.sample]
        if len(chosen) != args.sample:
            raise ValueError("Requested sample extends beyond the index")
        source = {"doi": DOI, "version": "V3", "file_id": FILE_ID, "bytes": ARCHIVE_BYTES, "catalog_md5": ARCHIVE_MD5,
                  "tail_sha256": digest_file(raw / "tail.bin"), "images": len(images), "masks": len(masks), "same_stem_pairs": len(pairs),
                  "sample_ids": chosen, "skip": args.skip, "mask_directory": "DFoodTJ-Seg/maskrcnn_groundtruth/",
                  "scope": "Partial official archive; full ZIP MD5 not verified"}
        entries = [groups[key] for key in chosen for groups in (images, masks)]
    index = output / "central_directory.json"
    if args.resume:
        import json

        if json.loads(index.read_text()) != source:
            raise ValueError("Resume must use the same archive and slice")
    else:
        output.mkdir(parents=True)
        write_json(index, source)
    print(source, flush=True)
    ranges = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(fetch, item.header_offset,
                               min(ARCHIVE_BYTES - item.header_offset, item.compress_size + EXTRA_BYTES), raw,
                               reuse=args.resume): item
                   for item in entries}
        for future in as_completed(pending):
            item = pending[future]
            payload, description = future.result()
            cache[item.header_offset] = payload
            ranges.append(description)
            print(f"Read {item.filename}", flush=True)
    with ZipFile(CachedRanges(cache)) as archive:
        checked = inspect_pairs(archive, args.sample, skip=args.skip)
    write_json(output / "sample.json", {**source, "ranges": sorted(ranges, key=lambda entry: entry["offset"]), **checked})
    print({key: value for key, value in checked.items() if key != "sample"}, flush=True)


if __name__ == "__main__":
    main()
