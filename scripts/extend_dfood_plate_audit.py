"""Complete the food-fragment audit across every verified, locatable source photo."""

import argparse
from itertools import combinations
import json

import cv2

from audit_dfood_plate_reuse import OUT, digest, read, scan


def plan():
    names = sorted(read(OUT/"source.json")["valid"])
    previous = {line for stage in ("global", "allocated")
                for line in (OUT/(stage+"_pairs.tsv")).read_text().splitlines()}
    n = len(names)
    total = n*(n-1)//2
    expected = {
        "parent_protocol_sha256": digest((OUT/"protocol.json").read_bytes()),
        "reason": "Sufficient local processing time for a near-neighbour-recall-independent exhaustive screen of all recoverable foregrounds. No corrected development or held-out scores have been observed. Identical matching criteria and conservative component rules apply.",
        "valid_images": n, "all_pairs": total, "already_planned": len(previous),
        "additional_exhaustive_pairs": total-len(previous),
        "release_condition": "Use the union of all three completed pair scans, earlier visually confirmed links and exact source hashes before fit and correction. Do not release against the partial scan.",
    }
    output = OUT/"exhaustive_extension.json"
    if output.exists():
        if read(output) != expected:
            raise ValueError("Existing extension differs")
    else:
        with output.open("x") as f:
            json.dump(expected,f,indent=2)
    target = OUT/"remainder_pairs.tsv"
    if target.exists():
        with target.open() as f:
            if sum(1 for line in f) != total-len(previous):
                raise ValueError("Incomplete remaining-pair manifest")
    else:
        with target.open("x") as f:
            for a,b in combinations(names, 2):
                key = a+"\t"+b
                if key not in previous:
                    f.write(key+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plan()
    if args.scan:
        scan("remainder",args.workers)
