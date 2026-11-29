"""Download and verify a fixed external 114-class Chinese-food classifier.

Only model assets are downloaded. No user images or secrets are uploaded.
Existing invalid assets are preserved, never silently overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.chinese import FILES, MODEL_ID, REVISION, asset_digest, validate_config
from foodcal.file_lock import lock_exclusive


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def download_assets(output, endpoint="https://huggingface.co", *, session=requests):
    output = Path(output)
    if endpoint not in ("https://huggingface.co", "https://hf-mirror.com"):
        raise ValueError("Only the official model host or configured mirror is allowed")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".download.lock").open("a") as lock:
        lock_exclusive(lock)
        records = []
        for name, (size, expected) in FILES.items():
            target = output / name
            if target.exists():
                if not target.is_file() or target.stat().st_size != size or asset_digest(target, size, expected) != expected:
                    raise ValueError(f"Existing {name} failed pinned verification; preserved for inspection")
            else:
                partial = target.with_suffix(target.suffix + ".part")
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > size:
                    raise ValueError(f"Oversized partial {name} preserved; select a new output directory")
                if offset < size:
                    url = f"{endpoint}/{MODEL_ID}/resolve/{REVISION}/{name}"
                    with session.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                     stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        append = bool(offset and response.status_code == 206)
                        if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Server returned an invalid resume range")
                        count = offset if append else 0
                        with partial.open("ab" if append else "wb") as destination:
                            for chunk in response.iter_content(1024 * 1024):
                                count += len(chunk)
                                if count > size:
                                    raise ValueError(f"Downloaded {name} exceeded its pinned size")
                                destination.write(chunk)
                            destination.flush()
                            os.fsync(destination.fileno())
                if partial.stat().st_size != size or asset_digest(partial, size, expected) != expected:
                    raise ValueError(f"Downloaded {name} failed pinned verification; partial preserved")
                partial.replace(target)
            records.append({"file": name, "bytes": size, "upstream_digest": expected,
                            "sha256": sha256_file(target)})
            print(f"Verified {name}", flush=True)
        validate_config(json.loads((output / "config.json").read_text(encoding="utf-8")))
        provenance = {"model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
                      "source": f"https://huggingface.co/{MODEL_ID}", "download_endpoint": endpoint,
                      "downloaded_utc": datetime.now(timezone.utc).isoformat(), "files": records,
                      "weights_source": "external_supervised_classifier",
                      "training_dataset_claimed_by_upstream": "ChineseFoodNet",
                      "project_training": False,
                      "scope": "114 closed-set dish candidates; upstream scores are not project evaluation; no mass inference"}
        pending = output / "provenance.json.part"
        pending.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(output / "provenance.json")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co",
                        choices=("https://huggingface.co", "https://hf-mirror.com"))
    parser.add_argument("--output", default="models/chinese-food-resnet50")
    args = parser.parse_args()
    download_assets(ROOT / args.output, args.endpoint)
    print("Chinese-food model assets verified locally; no user image was uploaded.")


if __name__ == "__main__":
    main()
