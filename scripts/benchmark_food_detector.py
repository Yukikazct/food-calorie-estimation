"""Compare local CPU/MPS detector latency and numerical output agreement.

Only the fixed validation-derived overlap scenes and one development example
are opened. This is a device benchmark, not detection accuracy or model tuning.
The deployed default device, model weights and thresholds are never changed.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps
import torch
import transformers

from foodcal.data import file_hash, load_config
from foodcal.detection import FoodDetector, intersection_over_union

MATCH_IOU = .5
STRICT_IOU = .99
STRICT_SCORE_DELTA = .001


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def relative(path):
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values):
    return {"count": len(values), "median_seconds": statistics.median(values),
            "p95_seconds": percentile(values, .95), "mean_seconds": statistics.mean(values),
            "min_seconds": min(values), "max_seconds": max(values)}


def mps_memory():
    if not torch.backends.mps.is_available():
        return None
    return {"current_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "recommended_max_bytes": torch.mps.recommended_max_memory()}


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def causal_errors(error):
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append({"type": type(error).__name__, "message": str(error)[:3000]})
        error = error.__cause__ or error.__context__
    return chain


def compare_regions(first, second):
    """Greedy maximum-IoU matching within a class, never an accuracy metric."""
    pairs = sorted(((intersection_over_union(a["bbox"], b["bbox"]), i, j)
                    for i, a in enumerate(first) for j, b in enumerate(second)
                    if a["detected_class"] == b["detected_class"]), reverse=True)
    used_first, used_second, matched = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < MATCH_IOU or i in used_first or j in used_second:
            continue
        used_first.add(i)
        used_second.add(j)
        a, b = first[i], second[j]
        matched.append({"class_name": a["detected_class"], "first_index": i, "second_index": j,
                        "iou": overlap, "score_abs_delta": abs(a["detection_score"] - b["detection_score"]),
                        "max_coordinate_abs_delta": max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"]))})
    first_counts = dict(Counter(row["detected_class"] for row in first))
    second_counts = dict(Counter(row["detected_class"] for row in second))
    complete_match = len(matched) == len(first) == len(second)
    return {"first_counts": first_counts, "second_counts": second_counts,
            "same_class_counts": first_counts == second_counts,
            "matched_count": len(matched), "unmatched_first": [i for i in range(len(first)) if i not in used_first],
            "unmatched_second": [j for j in range(len(second)) if j not in used_second],
            "min_matched_iou": min((row["iou"] for row in matched), default=None),
            "max_score_abs_delta": max((row["score_abs_delta"] for row in matched), default=None),
            "max_coordinate_abs_delta": max((row["max_coordinate_abs_delta"] for row in matched), default=None),
            "strict_numerical_agreement": complete_match and all(
                row["iou"] >= STRICT_IOU and row["score_abs_delta"] <= STRICT_SCORE_DELTA for row in matched),
            "matches": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="runs/overlap_validation")
    parser.add_argument("--output", default="runs/detector_device_benchmark_v1")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model", default="models/grounding-dino-tiny")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed-for-summary calls per image and device")
    args = parser.parse_args()
    output, source = ROOT / args.output, ROOT / args.source
    if output.exists() or not output.resolve().is_relative_to((ROOT / "runs").resolve()):
        parser.error("Choose a new output under runs; existing evidence is not overwritten")
    if not 3 <= args.repeats <= 20 or not 1 <= args.warmup <= 5:
        parser.error("Use 3--20 repeats and 1--5 warm-up calls per image")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        parser.error("MPS CPU fallback must be disabled for a native device compatibility benchmark")
    config_path, model_dir = ROOT / args.config, ROOT / args.model
    config = load_config(config_path)
    manifest = ROOT / config["data"]["manifest"]
    report_path, source_protocol_path = source / "verification.json", source / "protocol.json"
    report = json.loads(report_path.read_text())
    source_protocol = json.loads(source_protocol_path.read_text())
    if not report.get("completed") or report["protocol"] != source_protocol or len(report["scenes"]) != 10:
        raise ValueError("Expected the ten fixed, completed overlap scenes")
    with manifest.open(newline="") as handle:
        rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
    tracked = {"config": config_path, "source_protocol": source_protocol_path, "source_report": report_path,
               "manifest": manifest, "script": Path(__file__), "detector_code": ROOT / "foodcal/detection.py",
               "regions_code": ROOT / "foodcal/regions.py"}

    def verify_source(record):
        if rows[record["sample_id"]] != record or record["split"] != "val" or record["source_split"] != "train":
            raise ValueError("Every opened original must belong to the recorded validation split from official train")
        path = (manifest.parent / record["image_path"]).resolve()
        if file_hash(path) != record["sha256"]:
            raise ValueError("Original source hash changed")
        tracked["source_" + record["sample_id"]] = path
        return path

    inputs = []
    for number, scene in enumerate(report["scenes"], 1):
        path = (source / scene["image"]).resolve()
        if not path.is_relative_to(source.resolve()) or file_hash(path) != scene["image_sha256"]:
            raise ValueError("Synthetic scene hash or path mismatch")
        records = [region["source"] for region in scene["regions"]]
        for record in records:
            verify_source(record)
        inputs.append({"id": f"scene_{number:02d}", "path": path, "sha256": scene["image_sha256"],
                       "kind": "synthetic_validation_composite", "sources": records})
        tracked[f"scene_{number:02d}"] = path
    real_source = report["real_example"]["source"]
    if real_source["sample_id"] != "waffles/1043451":
        raise ValueError("The fixed real development example changed")
    real_path = verify_source(real_source)
    inputs.append({"id": "real_waffles_1043451", "path": real_path, "sha256": real_source["sha256"],
                   "kind": "previously_used_development_example", "sources": [real_source]})
    probe = FoodDetector(model_dir)
    if not probe.available:
        raise RuntimeError("Install and verify the pinned local model first")
    for path in model_dir.iterdir():
        if path.is_file() and not path.name.startswith("."):
            tracked["model/" + path.name] = path
    hashes = {key: file_hash(path) for key, path in tracked.items()}
    provenance = json.loads((model_dir / "provenance.json").read_text())
    expected = next(row["upstream_digest"] for row in provenance["files"] if row["file"] == "model.safetensors")
    if hashes["model/model.safetensors"] != expected:
        raise ValueError("Pinned model weight digest does not match provenance")
    image_bytes = {row["id"]: row["path"].read_bytes() for row in inputs}
    if any(hashlib.sha256(image_bytes[row["id"]]).hexdigest() != row["sha256"] for row in inputs):
        raise ValueError("Input changed while preparing benchmark bytes")
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Device latency and numerical agreement only; no ground-truth accuracy or tuning",
                "device_order": ["mps", "cpu"], "repeats": args.repeats, "warmup_per_image": args.warmup,
                "compatibility_input": inputs[-1]["id"], "detector": probe.metadata,
                "software": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": transformers.__version__, "platform": platform.platform(),
                             "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                             "mps_available": torch.backends.mps.is_available(),
                             "mps_cpu_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset (disabled)")},
                "inputs": [{**row, "path": relative(row["path"])} for row in inputs],
                "tracked": {key: {"path": relative(path), "sha256": hashes[key]} for key, path in tracked.items()},
                "timing_scope": "Each measured call decodes cached original bytes, corrects EXIF, converts RGB, preprocesses, runs detector and NMS. MPS synchronizes before/after. File reads, base64/HTTP, MobileNet classification and nutrition are excluded.",
                "load_scope": "New model instance: processor/config/weight load and device transfer. Libraries are imported before timing; filesystem caches are not flushed. Cold first inference is recorded separately.",
                "memory_scope": "MPS live and driver allocation sampled after calls; sampled maximum is not an instrumented peak. One detector instance at a time; deleted and MPS cache emptied between devices.",
                "matching": {"class_aware_greedy_max_iou": MATCH_IOU, "strict_min_iou": STRICT_IOU,
                             "strict_max_score_abs_delta": STRICT_SCORE_DELTA,
                             "interpretation": "Numerical agreement criteria fixed before inference; not correctness thresholds"},
                "deployment_change": False}
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    del probe

    # Import lazy model classes before either timed model load for a fair boundary.
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: F401

    device_results = {}
    for device in ("mps", "cpu"):
        detector = None
        device_report = {"device": device, "status": "running", "calls": [], "warmup": []}
        try:
            if device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("Apple MPS is not available in this environment")
            detector = FoodDetector(model_dir, device=device)
            synchronize(device)
            started = time.perf_counter()
            with detector.lock, torch.inference_mode():
                detector._load()
            synchronize(device)
            device_report["cold_load_seconds"] = time.perf_counter() - started
            device_report["memory_after_load"] = mps_memory() if device == "mps" else None

            def timed_call(row):
                synchronize(device)
                started = time.perf_counter()
                with Image.open(io.BytesIO(image_bytes[row["id"]])) as original:
                    rgb = ImageOps.exif_transpose(original).convert("RGB")
                result = detector.detect_with_summary(rgb)
                synchronize(device)
                elapsed = time.perf_counter() - started
                return {"input": row["id"], "seconds": elapsed, "result": result,
                        "memory": mps_memory() if device == "mps" else None}

            cold = timed_call(inputs[-1])
            device_report["cold_first_inference"] = cold
            compatibility = {"device": device, "compatible": True,
                             "cold_load_seconds": device_report["cold_load_seconds"],
                             "cold_first_inference_seconds": cold["seconds"],
                             "region_count": len(cold["result"]["regions"]), "memory": cold["memory"]}
            write_json(output / f"{device}_compatibility.json", compatibility)
            print(json.dumps({"event": "compatibility", **compatibility}), flush=True)
            for row in inputs:
                for iteration in range(args.warmup):
                    call = timed_call(row)
                    device_report["warmup"].append({"input": row["id"], "iteration": iteration,
                                                     "seconds": call["seconds"], "memory": call["memory"]})
            for iteration in range(args.repeats):
                for row in inputs:
                    call = timed_call(row)
                    device_report["calls"].append({"iteration": iteration, **call})
                write_json(output / f"{device}_progress.json", device_report)
                print(json.dumps({"event": "repeat_complete", "device": device, "repeat": iteration + 1,
                                  "total_repeats": args.repeats}), flush=True)
            device_report["timing"] = summarize([call["seconds"] for call in device_report["calls"]])
            device_report["per_input"] = {}
            for row in inputs:
                calls = [call for call in device_report["calls"] if call["input"] == row["id"]]
                device_report["per_input"][row["id"]] = {
                    **summarize([call["seconds"] for call in calls]),
                    "repeat_agreement": [compare_regions(calls[0]["result"]["regions"], call["result"]["regions"])
                                         for call in calls[1:]]}
            if device == "mps":
                memories = [call["memory"] for call in device_report["calls"]]
                device_report["sampled_max_memory"] = {
                    key: max(memory[key] for memory in memories)
                    for key in ("current_allocated_bytes", "driver_allocated_bytes")}
            device_report["status"] = "completed"
        except Exception as exc:
            device_report["status"] = "failed"
            device_report["error_chain"] = causal_errors(exc)
            compatibility = {"device": device, "compatible": "cold_first_inference" in device_report,
                             "benchmark_status": "failed", "error_chain": device_report["error_chain"]}
            write_json(output / f"{device}_compatibility.json", compatibility)
            print(json.dumps({"event": "device_failed", **compatibility}, ensure_ascii=False), flush=True)
        finally:
            if detector is not None:
                detector.model = detector.processor = None
            del detector
            gc.collect()
            if torch.backends.mps.is_available():
                try:
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
                    device_report["memory_after_cleanup"] = mps_memory()
                except RuntimeError as exc:
                    device_report["cleanup_error"] = str(exc)
            write_json(output / f"{device}.json", device_report)
            device_results[device] = device_report

    comparison = None
    if all(device_results[device]["status"] == "completed" for device in ("cpu", "mps")):
        cpu = {call["input"]: call["result"]["regions"] for call in device_results["cpu"]["calls"] if call["iteration"] == 0}
        mps = {call["input"]: call["result"]["regions"] for call in device_results["mps"]["calls"] if call["iteration"] == 0}
        comparison = {row["id"]: compare_regions(cpu[row["id"]], mps[row["id"]]) for row in inputs}
    changed = [key for key, path in tracked.items() if file_hash(path) != hashes[key]]
    final = {"completed": not changed, "checked_utc": datetime.now(timezone.utc).isoformat(),
             "protocol_sha256": file_hash(output / "protocol.json"),
             "device_status": {device: value["status"] for device, value in device_results.items()},
             "timing": {device: value.get("timing") for device, value in device_results.items()},
             "cold_load_seconds": {device: value.get("cold_load_seconds") for device, value in device_results.items()},
             "cross_device_comparison": comparison, "changed_assets": changed,
             "interpretation": "Completed means the benchmark audit finished, including honestly recorded unsupported-device failures. Numerical agreement is not food accuracy; deployment remains on CPU."}
    if comparison is not None:
        final["cpu_to_mps_median_speedup"] = device_results["cpu"]["timing"]["median_seconds"] / device_results["mps"]["timing"]["median_seconds"]
        final["strict_agreement_inputs"] = sum(row["strict_numerical_agreement"] for row in comparison.values())
        final["input_count"] = len(inputs)
    write_json(output / "verification.json", final)
    print(json.dumps({key: value for key, value in final.items() if key != "cross_device_comparison"}, indent=2), flush=True)
    if changed:
        raise RuntimeError("Benchmark inputs or code changed during inference; result is incomplete")


if __name__ == "__main__":
    main()
