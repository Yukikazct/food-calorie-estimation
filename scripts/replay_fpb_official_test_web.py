"""Use the running FPB menu on every official test path; deduplicate only identical uploaded bytes."""
import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path
import socket
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.runtime import implementation_hash
from prepare_fpb_official_test_replay import OUT as OFFICIAL, read, seal, sha256

OUT = ROOT / "runs/fpb_official_test_web_v1"


def detect(raw, url, token):
    body = {"image": base64.b64encode(raw).decode("ascii"), "profile": "open_food", "method": "fpb_portions"}
    req = urllib.request.Request(url + "/api/detect", data=json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json", "X-Food-Token":token})
    retries = []
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=95) as res:
                return res.status, json.load(res), retries
        except urllib.error.HTTPError as exc:
            detail = json.load(exc)
            if exc.code in (400, 413):
                return exc.code, detail, retries
            raise RuntimeError(f"Unexpected HTTP {exc.code} {detail}") from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout) as exc:
            if attempt == 2:
                raise
            retries.append(type(exc).__name__)
            time.sleep(1 + attempt)


def convert(receipt):
    w, h = receipt["width"], receipt["height"]
    result = receipt["response"]
    if receipt["http_status"] == 200:
        if result["detector"]["method"] != "fpb_portions" or result["selection"]["returned_count"] != len(result["regions"]):
            raise ValueError("The server returned an unexpected model or region list")
        source = result["regions"]
    else:
        source = []
    regions = []
    for region in source:
        box, mass = region["bbox"], region["mass_estimate"]
        if mass and (mass["confirmed"] or mass["source_bbox"] != box or mass["mass_source"] != "fpb_context_fusion"
                     or mass["estimated_g"] != .25 * region["upstream_g"] + .75 * mass["context_g"]):
            raise ValueError("Unexpected fusion output")
        regions.append({"bbox":box, "bbox_xyxy":[box[0]*w, box[1]*h, box[2]*w, box[3]*h],
                        "source_class_id":region["source_class_id"], "score":region.get("score"),
                        "raw_g":region["upstream_g"], "context_g":mass["context_g"] if mass else None,
                        "fused_g":mass["estimated_g"] if mass else None})
    return {"rgb_sha256":receipt["rgb_sha256"], "width":w, "height":h, "regions":regions}


def run(output, port, wait):
    url = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(url + "/api/info", timeout=20) as response:
        info = json.load(response)
    version = info["instance"]["implementation_sha256"]
    if not info["instance_mass_model"]["fused_portion_available"] or version != implementation_hash():
        raise ValueError("The requested FPB serving process differs from the checkout or lacks its weights")
    raw_manifest = (OFFICIAL / "images.json").read_bytes()
    images = json.loads(raw_manifest)
    if (len(images) != 2196 or len({r["photo"] for r in images}) != 2196
            or any(r["path"] != "FPB_Dataset/RGB/test/images/" + r["photo"] for r in images)):
        raise ValueError("A published RGB test path is missing or repeated")
    unique = {r["lfs_sha256"]: r for r in images}
    responses = output / "responses_by_sha256"
    predictions = output / "predictions_by_sha256"
    for directory in (responses, predictions):
        directory.mkdir(parents=True, exist_ok=True)
    seal(output / "plan.json", {
        "upstream_test_plan_sha256": sha256((OFFICIAL / "plan.json").read_bytes()),
        "images_sha256":sha256(raw_manifest), "test_paths":len(images), "unique_rgb":len(unique),
        "implementation_sha256":version, "runner_sha256":sha256(Path(__file__).read_bytes()),
        "infer":"For every distinct official test RGB send only its original bytes, profile=open_food, "
        "method=fpb_portions to the current production HTTP endpoint in serial. No truth, class, box, "
        "file name, physical scale or external model results. Exact RGB SHA256 check before upload. "
        "Retain full HTTP result and normalize to the common scorer. Keep fused and original grams separate.",
        "score":"After prediction lock, join every official filename with its original labels, including duplicate "
        "image bytes. Use identical author center matching and strict class/IoU all-dish diagnostics as the "
        "frozen upstream run. Include cases rejected by actual upload limits as empty outputs, report separately.",
        "scope":"Official historical benchmark. Project train can overlap in source group and gram vector. "
        "Fixed shipped S detector, square letterbox 640, confidence 0.25, NMS IoU 0.45, maximum 12 boxes, "
        "region size gate and original+context 25/75. No model choice on these images."})
    plan_id = sha256((output / "plan.json").read_bytes())
    done = {}
    stats = Counter()
    waits = 0
    while len(done) < len(unique):
        before = len(done)
        for digest, row in unique.items():
            if digest in done:
                continue
            response_file = responses / (digest + ".json")
            pred_file = predictions / (digest + ".json")
            if not response_file.exists():
                path = ROOT / row["local_path"]
                if not path.exists():
                    continue
                raw = path.read_bytes()
                if len(raw) != row["size"] or sha256(raw) != digest:
                    raise ValueError(f"Changed RGB: {path}")
                with Image.open(io.BytesIO(raw)) as image:
                    w, h = image.size
                    if image.getexif().get(274, 1) in (5, 6, 7, 8):
                        w, h = h, w
                status, data, retries = detect(raw, url, info["token"])
                seal(response_file, {"plan_sha256":plan_id, "rgb_sha256":digest, "width":w, "height":h,
                                     "http_status":status, "transport_retries":retries, "response":data})
            receipt = read(response_file)
            if receipt["plan_sha256"] != plan_id or receipt["rgb_sha256"] != digest:
                raise ValueError("Cached HTTP record belongs to a different version or input")
            seal(pred_file, convert(receipt))
            stats[receipt["http_status"]] += 1
            done[digest] = sha256(pred_file.read_bytes())
            if len(done) % 100 == 0:
                print(f"{len(done)}/{len(unique)} verified HTTP inputs", flush=True)
        if len(done) == len(unique):
            break
        if not wait:
            print(f"{len(done)} complete, {len(unique) - len(done)} pending RGBs", flush=True)
            return
        if before == len(done):
            waits += 1
            if waits == 1 or waits % 30 == 0:
                print(f"Waiting for {len(unique)-len(done)} source RGBs from the existing downloader", flush=True)
            time.sleep(4)
    paths = {r["photo"]:r["lfs_sha256"] for r in images}
    seal(output / "official_paths.json", paths)
    seal(output / "prediction_digests.json", {k: done[k] for k in sorted(done)})
    seal(output / "response_digests.json", {k:sha256((responses/(k+".json")).read_bytes()) for k in sorted(done)})
    seal(output / "prediction_lock.json", {"photos":len(images), "unique_images":len(unique),
         "index_sha256":sha256((output / "prediction_digests.json").read_bytes()),
         "responses_sha256":sha256((output / "response_digests.json").read_bytes()),
         "paths_sha256":sha256((output / "official_paths.json").read_bytes()),
         "plan_sha256":plan_id, "http_status_unique_counts":{str(k):v for k,v in stats.items()}})
    print("Frozen all official HTTP outputs", len(paths), "paths", len(done), "unique RGBs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--port", type=int, default=8816)
    parser.add_argument("--wait-for-images", action="store_true")
    args = parser.parse_args()
    run(args.output, args.port, args.wait_for_images)
