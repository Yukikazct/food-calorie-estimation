"""Audit the locked MPS rankings against the published CUDA results on the same files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/course_submission/evaluation_manifests/unified_test.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run):
    selected = json.loads((run / "selection.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    locked = json.loads((run / "test_metrics.json").read_text())
    for filename, key in (("head.safetensors", "head"), ("class_ids.json", "class_ids"),
                          ("protocol.json", "protocol")):
        if digest(run / filename) != selected[key + "_sha256"]:
            raise ValueError(f"Modified run file: {filename}")
    if digest(MANIFEST) != protocol["test_sha256"]:
        raise ValueError("Unexpected evaluation data or reference predictions")
    labels = json.loads((run / "class_ids.json").read_text())
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    device = protocol["device"]
    params = load_file(str(run / "head.safetensors"))
    report = {"head_sha256": selected["head_sha256"], "manifest_sha256": protocol["test_sha256"],
              "macro_f1_classes": "Labels with ground-truth support in each domain, predictions over all 180.",
              "ranking_changes": "Only rows whose ordered top three differ from unified_test.csv are listed."}
    for name, expected in locked.items():
        cohort = [r for r in rows if r["dataset"] == name]
        cache = run / f"{name}-test.safetensors"
        features = load_file(str(cache))["cls"].to(device, dtype=torch.float32)
        logits = torch.nn.functional.linear(features, params["weight"].to(device), params["bias"].to(device))
        ranks = logits.topk(3).indices.cpu().tolist()
        truth = [r["truth"] for r in cohort]
        predictions = [[labels[k] for k in items] for items in ranks]
        hits = [y in top for y, top in zip(truth, predictions, strict=True)]
        first = [top[0] for top in predictions]
        correct = sum(y == p for y, p in zip(truth, first))
        if (len(truth), correct, sum(hits)) != (expected["n"], expected["top1_correct"], expected["top3_correct"]):
            raise ValueError(f"Rankings disagree with the locked results for {name}")
        f1 = []
        for label in sorted(set(truth)):
            tp = sum(y == p == label for y, p in zip(truth, first))
            f1.append(2 * tp / (truth.count(label) + first.count(label)))
        changed = {row["sha256"]: top for row, top in zip(cohort, predictions)
                   if top != [row["top1"], row["top2"], row["top3"]]}
        report[name] = {**expected, "macro_f1": mean(f1), "classes_present": len(f1),
                        "cache_sha256": digest(cache),
                        "changed_first": sum(r["top1"] != p for r, p in zip(cohort, first)),
                        "changed_rankings": changed}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = summarize(args.run)
    with (args.run / "ranking_audit.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    for domain in ("vireo", "food101"):
        print(domain, result[domain]["macro_f1"], result[domain]["changed_first"],
              len(result[domain]["changed_rankings"]))
