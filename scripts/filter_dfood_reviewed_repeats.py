"""Keep one representative per connected component of reviewed source-fragment repeats."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from prepare_dfood_weighed_masks import OUT, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    args = p.parse_args()
    raw = args.folder / "frozen/accepted.jsonl"
    vis = args.folder / "visual_identity"
    audit = json.loads((vis / "food_sift.json").read_text())
    decisions = json.loads((vis / "visually_reviewed_pairs.json").read_text())
    if audit["manifest_sha256"] != digest(raw.read_bytes()) or decisions["audit_sha256"] != digest((vis / "food_sift.json").read_bytes()):
        raise ValueError("Visual review or source list changed")
    rows = {r["id"]:r for line in raw.read_text().splitlines() if (r:=json.loads(line))}
    all_pairs = [r["ids"] for r in audit["candidate_pairs"]]
    if sorted(decisions["reused_food_fragment"] + decisions["distinct"]) != sorted(all_pairs):
        raise ValueError("Visual review does not cover exactly all the candidate pairs")
    links = {k:{k} for k in rows}
    for a,b in decisions["reused_food_fragment"]:
        cluster = links[a] | links[b]
        for key in cluster:
            links[key] = cluster
    priority = ("held_out", "calibration", "development", "train")
    groups = sorted({tuple(sorted(group)) for group in links.values()})
    removed = set()
    details = []
    for group in groups:
        if len(group) == 1:
            continue
        first = min(group, key=lambda k:(priority.index(rows[k]["role"]), k))
        dropped = set(group)-{first}
        removed.update(dropped)
        details.append({"kept":first, "excluded":sorted(dropped)})
    keep = [r for key,r in rows.items() if key not in removed]
    payload = "".join(json.dumps(r)+"\n" for r in sorted(keep, key=lambda r:r["id"])).encode()
    summary = {
        "manifest_sha256": digest(payload), "parent_manifest_sha256": digest(raw.read_bytes()),
        "raw": len(rows), "retained": len(keep), "removed": len(removed),
        "rule": "One representative per connected component of visually reviewed food-texture reuse. Keep held_out then calibration then development then train; within role keep first blind ID lexically. No gram label or prediction enters this choice.",
        "groups": details, "role_counts": dict(Counter(r["role"] for r in keep)),
        "audit_sha256": decisions["audit_sha256"], "decision_sha256": digest((vis/"visually_reviewed_pairs.json").read_bytes()),
    }
    target = args.folder / "deduplicated"
    target.mkdir(exist_ok=False)
    (target/"accepted.jsonl").write_bytes(payload)
    (target/"overlap_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k not in ("groups","rule")})


if __name__ == "__main__":
    main()
