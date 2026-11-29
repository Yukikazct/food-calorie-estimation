"""Download a pinned, verified Grounding DINO model for local food detection.

Only public model assets are downloaded; no images are uploaded. The optional
mirror transports exactly the same revision, checked against upstream hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.file_lock import lock_exclusive

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
# Git blob SHA-1 for small files; upstream LFS SHA-256 for safetensors.
FILES = {
    "config.json": (1644, "521abd71ae4ca275a31ea98bc68bd3e41450188c"),
    "preprocessor_config.json": (457, "5cb45d963917ed130ce46a93204b349cbec21131"),
    "tokenizer.json": (711396, "688882a79f44442ddc1f60d70334a7ff5df0fb47"),
    "tokenizer_config.json": (1237, "ed97a84add5f9b2091e756765ad3ba087a345e17"),
    "special_tokens_map.json": (125, "a8b3208c2884c4efb86e49300fdd3dc877220cdf"),
    "added_tokens.json": (82, "f84095a3e2962f44bdd2f865e4333c35ae95d73f"),
    "vocab.txt": (231508, "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    "model.safetensors": (689359096, "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"),
}


def digest(path, size, expected):
    hasher = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:
        hasher.update(f"blob {size}\0".encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co",
                        choices=["https://huggingface.co", "https://hf-mirror.com"])
    parser.add_argument("--output", default="models/grounding-dino-tiny")
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".download.lock").open("a") as lock:
        lock_exclusive(lock)
        records = []
        for name, (size, expected) in FILES.items():
            target = output / name
            if target.exists():
                if target.stat().st_size != size or digest(target, size, expected) != expected:
                    raise ValueError(f"Existing {name} failed verification; preserved for inspection")
            else:
                partial = target.with_suffix(target.suffix + ".part")
                offset = partial.stat().st_size if partial.exists() else 0
                if offset < size:
                    url = f"{args.endpoint}/{MODEL_ID}/resolve/{REVISION}/{name}"
                    with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                      stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        append = offset and response.status_code == 206
                        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Server returned an invalid resume range")
                        with partial.open("ab" if append else "wb") as destination:
                            for chunk in response.iter_content(1024 * 1024):
                                destination.write(chunk)
                if partial.stat().st_size != size or digest(partial, size, expected) != expected:
                    raise ValueError(f"Downloaded {name} failed upstream verification")
                partial.replace(target)
            records.append({"file": name, "bytes": size, "upstream_digest": expected})
            print(f"Verified {name}", flush=True)
        provenance = {"model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
                      "source": f"https://huggingface.co/{MODEL_ID}", "download_endpoint": args.endpoint,
                      "files": records, "scope": "Public pretrained open-vocabulary detector; not trained on project food boxes"}
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Local detector assets verified; no user image was uploaded.")


if __name__ == "__main__":
    main()
