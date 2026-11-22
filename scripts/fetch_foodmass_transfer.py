"""Resume the five fixed image-only fold checkpoints from the authors' v1.0 release."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import requests
from urllib3.exceptions import HTTPError

from benchmark_public_plate_weights import FOLD_HASHES, SOURCES
from prepare_dishseg_pilot import digest_file

BASE = "https://github.com/yongshenglian/foodmass-transfer/releases/download/v1.0/"
SIZE = 349907406
CHUNK = 4 * 1024 ** 2


def fetch(index):
    path = SOURCES / f"transfer_stage_b_fold{index}.pt.part"
    start = path.stat().st_size if path.exists() else 0
    if start > SIZE:
        raise ValueError("Existing file exceeds release size")
    with requests.Session() as session:
        while start < SIZE:
            stop = min(start + CHUNK, SIZE) - 1
            for attempt in range(8):
                try:
                    with session.get(BASE + f"stage_b_imageonly_aux10_fold{index}.pt", params={"part": start},
                                     headers={"Range":f"bytes={start}-{stop}", "Accept-Encoding":"identity"},
                                     timeout=(12, 35), stream=True) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{SIZE}":
                            raise ValueError("Unexpected range response")
                        block = response.raw.read(stop - start + 2)
                        if len(block) != stop - start + 1:
                            raise ValueError("Truncated range")
                    break
                except (OSError, ValueError, requests.RequestException, HTTPError) as exc:
                    if attempt == 7:
                        raise
                    print(f"Retry fold {index} offset {start}: {type(exc).__name__}", flush=True)
                    sleep(min(10, 2**attempt))
            with path.open("ab") as stream:
                if stream.tell() != start:
                    raise ValueError("Another download changed the partial file")
                stream.write(block)
            start = stop + 1
            print(f"Fold {index}: {start}/{SIZE}", flush=True)
    if digest_file(path) != FOLD_HASHES[index]:
        raise ValueError(f"Fold {index} checksum mismatch")
    print(f"Verified public fold {index}", flush=True)


if __name__ == "__main__":
    SOURCES.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, range(5)))
