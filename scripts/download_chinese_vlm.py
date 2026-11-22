"""Download pinned MLX Qwen3-VL assets; never send user images to a service.

Small assets may be reused from an already verified research cache. All files
are checked against pinned upstream Git/LFS digests before atomic publication.
Invalid existing files and failed partial downloads are kept for inspection.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
REVISION = "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"
BASE_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
BASE_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
FILES = {
    "README.md": (599, "dc84d657e22c84978c1ef4ab095a4a9385f08557"),
    "added_tokens.json": (707, "b54f9135e44c1e81047e8d05cb027af8bc039eed"),
    "chat_template.jinja": (5292, "124386803f142761528f710e77ae483f5f8c4fc4"),
    "chat_template.json": (5502, "e49e75bdda104c8de941eb20e0b3765184fb27bc"),
    "config.json": (7137, "6ee5e6230af083a079913fa2f5272200990f1f0e"),
    "generation_config.json": (269, "7bb37933d2d86e4ceaabcc6540be989658f238e9"),
    "merges.txt": (1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    "model.safetensors": (1782040921, "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb"),
    "model.safetensors.index.json": (82780, "bfcea108a637b20f7565603b5ec17227a7a4a6c4"),
    "preprocessor_config.json": (782, "2fa6553554f69b4e3a6b742a75264ff9dff90ad0"),
    "special_tokens_map.json": (613, "ac23c0aaa2434523c494330aeb79c58395378103"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (5445, "fec7f182135c384a08ea2fc9635566ca79c45afc"),
    "video_preprocessor_config.json": (817, "e32b1d90356f74457edbfca27aa1e121dab7cdc7"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}


def digest(path, size, expected):
    result = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:
        result.update(f"blob {size}\0".encode())
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verified(path, size, expected):
    path = Path(path)
    return path.is_file() and path.stat().st_size == size and digest(path, size, expected) == expected


def fetch(url, partial, size, *, timeout=(20, 60)):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError("Partial exceeds pinned size; existing evidence preserved")
    if offset == size:
        return
    started, last_report = time.monotonic(), offset
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    response = requests.get(url, headers=headers, stream=True, timeout=timeout)
    if response.status_code in (429, 502, 503, 504):
        response.close()
        print("Temporary asset transport failure; retrying the same pinned file once.", flush=True)
        time.sleep(2)
        # A cached mirror error can affect the ordinary resolve URL while its
        # explicit-download form still serves exactly the same pinned object.
        response = requests.get(url + "?download=true", headers=headers, stream=True, timeout=timeout)
    with response:
        response.raise_for_status()
        append = bool(offset and response.status_code == 206)
        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-") or not content_range.endswith(f"/{size}"):
                raise ValueError("Resume response disagrees with pinned byte range")
        count = offset if append else 0
        with partial.open("ab" if append else "wb") as destination:
            for chunk in response.iter_content(4 * 1024 * 1024):
                count += len(chunk)
                if count > size:
                    raise ValueError("Response exceeds pinned asset size")
                destination.write(chunk)
                if count - last_report >= 64 * 1024 * 1024:
                    elapsed = max(time.monotonic() - started, .001)
                    print(f"{partial.name}: {count}/{size} bytes ({count/size:.1%}), "
                          f"session {(count-offset)/elapsed/1024/1024:.1f} MiB/s", flush=True)
                    last_report = count
            destination.flush()
            os.fsync(destination.fileno())


def download(output, endpoint, cache=None):
    if endpoint not in ("https://huggingface.co", "https://hf-mirror.com"):
        raise ValueError("Endpoint must be official Hugging Face or the configured mirror")
    output = Path(output)
    cache = Path(cache) if cache is not None else None
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".download.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = []
        for name, (size, expected) in FILES.items():
            target, reused = output / name, False
            if target.exists():
                if not verified(target, size, expected):
                    raise ValueError(f"Existing {name} failed verification; preserved for inspection")
            else:
                partial = output / (name + ".part")
                cached = cache / ("mlx-pinned--" + name) if cache is not None else None
                if cached is not None and size < 200_000_000 and verified(cached, size, expected):
                    if partial.exists():
                        if not verified(partial, size, expected):
                            raise ValueError(f"Existing partial {name} preserved; inspect before reusing cache")
                    else:
                        shutil.copyfile(cached, partial)
                    reused = True
                else:
                    fetch(f"{endpoint}/{MODEL_ID}/resolve/{REVISION}/{name}", partial, size)
                if not verified(partial, size, expected):
                    raise ValueError(f"Downloaded {name} failed pinned verification; partial preserved")
                partial.replace(target)
            records.append({"file": name, "bytes": size, "upstream_digest": expected,
                            "sha256": digest(target, size, "0" * 64), "reused_verified_cache": reused})
            print(f"Verified {name}", flush=True)
        config = json.loads((output / "config.json").read_text())
        if config.get("model_type") != "qwen3_vl" or config.get("quantization", {}).get("bits") != 4:
            raise ValueError("Pinned local configuration does not describe expected 4-bit Qwen3-VL")
        provenance = {"model_id": MODEL_ID, "revision": REVISION, "base_model_id": BASE_MODEL_ID,
                      "base_model_revision_checked_during_research": BASE_REVISION,
                      "license": "Apache-2.0", "download_endpoint": endpoint,
                      "source": f"https://huggingface.co/{MODEL_ID}", "files": records,
                      "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                      "weights_source": "external_pretrained_multimodal_model_mlx_4bit_conversion",
                      "project_training": False,
                      "scope": "Local open vocabulary visible food candidates; no image upload, no grams prediction, no accuracy claim",
                      "coordinate_protocol": "bbox_2d = [x1,y1,x2,y2], relative coordinates 0..1000"}
        temporary = output / "provenance.json.part"
        temporary.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(output / "provenance.json")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co",
                        choices=("https://huggingface.co", "https://hf-mirror.com"))
    parser.add_argument("--output", default="models/chinese-vlm-qwen3-2b")
    parser.add_argument("--asset-cache", default=None)
    args = parser.parse_args()
    download(ROOT / args.output, args.endpoint, ROOT / args.asset_cache if args.asset_cache else None)
    print("Pinned MLX assets verified. No user image was uploaded.")


if __name__ == "__main__":
    main()
