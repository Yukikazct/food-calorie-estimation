"""Verify complete HTTP receipts for the official test, including failed uploads and empty detections."""
import argparse
from collections import Counter
from pathlib import Path

from replay_fpb_official_test_web import OFFICIAL, OUT, ROOT, convert, read, seal, sha256


def verify(out):
    lock = read(out / "prediction_lock.json")
    plan = read(out / "plan.json")
    indexes = {"index": "prediction_digests", "responses": "response_digests", "paths": "official_paths", "plan": "plan"}
    for key, file in indexes.items():
        if sha256((out / (file + ".json")).read_bytes()) != lock[key + "_sha256"]:
            raise ValueError("Changed sealed index")
    manifest_path = OFFICIAL / "images.json"
    if sha256(manifest_path.read_bytes()) != plan["images_sha256"]:
        raise ValueError("Changed source archive")
    manifest = read(manifest_path)
    paths = read(out / "official_paths.json")
    if paths != {r["photo"]: r["lfs_sha256"] for r in manifest} or len(paths) != lock["photos"]:
        raise ValueError("Incomplete official filenames")
    pred_hashes = read(out / "prediction_digests.json")
    resp_hashes = read(out / "response_digests.json")
    if set(pred_hashes) != set(resp_hashes) or set(paths.values()) != set(pred_hashes) or len(pred_hashes) != lock["unique_images"]:
        raise ValueError("The prediction cache disagrees with the official image list")
    proto_hash = lock["plan_sha256"]
    by_hash = {}
    for img in manifest:
        key = img["lfs_sha256"]
        if key in by_hash:
            continue
        if sha256((ROOT / img["local_path"]).read_bytes()) != key:
            raise ValueError("Unexpected source pixels")
        raw = out / "responses_by_sha256" / (key + ".json")
        pred = out / "predictions_by_sha256" / (key + ".json")
        if sha256(raw.read_bytes()) != resp_hashes[key] or sha256(pred.read_bytes()) != pred_hashes[key]:
            raise ValueError("Changed HTTP response or derived predictions")
        receipt = read(raw)
        if receipt["rgb_sha256"] != key or receipt["plan_sha256"] != proto_hash or read(pred) != convert(receipt):
            raise ValueError("Web result no longer reproduces the scoring inputs")
        result = receipt["response"]
        status = receipt["http_status"]
        regions = result.get("regions", [])
        counts = Counter(images=1, http_success=int(status == 200), http_rejected=int(status != 200),
                         transport_retries=len(receipt["transport_retries"]),
                         accepted_without_boxes=int(status == 200 and not regions), visible_boxes=len(regions),
                         missing_fused_g=sum(r["mass_estimate"] is None for r in regions),
                         missing_upstream_g=sum(r["upstream_g"] is None for r in regions),
                         images_with_fused_mass=int(any(r["mass_estimate"] is not None for r in regions)),
                         detections_filtered_for_size=result.get("selection", {}).get("too_small", 0),
                         truncated=int(result.get("selection", {}).get("truncated", False)))
        if status != 200:
            counts["http_" + str(status) + "_" + result["error"]] += 1
        by_hash[key] = counts
    unique = Counter()
    path_counts = Counter()
    for counts in by_hash.values():
        unique.update(counts)
    for key in paths.values():
        path_counts.update(by_hash[key])
    result = {"prediction_lock_sha256":sha256((out / "prediction_lock.json").read_bytes()),
              "verified_official_paths":dict(path_counts), "verified_unique_rgb":dict(unique),
              "verification_code_sha256":sha256(Path(__file__).read_bytes())}
    seal(out / "http_coverage.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    verify(parser.parse_args().output)
