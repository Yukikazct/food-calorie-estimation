"""Recompute the frozen nine-person reference ranges from original PNGs via the serving implementation."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from study_dfood_candidate_ranges import CAL_WORK, DEV_WORK, OUT, ROOT, digest, put, read, utc
from foodcal.named_portion import GALLERY, NamedPortionReference, nearest_reference


def main():
    saved = read(OUT/"predictions.json")
    if digest(OUT/"predictions.json") != read(OUT/"prediction_lock.json")["predictions_sha256"]:
        raise ValueError("Registered offline ranges differ")
    lookup = {r["photo"]:r for p in (DEV_WORK,CAL_WORK) for r in read(p)}
    if {r["photo"] for r in saved} != set(lookup):
        raise ValueError("Original-image worklists differ")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    engine = NamedPortionReference(device="cpu")
    if not engine.info()["ready"]:
        raise RuntimeError("Serving nine-person model unavailable")
    folder = OUT/"rgb"
    folder.mkdir(exist_ok=True)
    spec = {"range_lock":digest(OUT/"prediction_lock.json"),"served_gallery_sha256":digest(GALLERY),
            "serving_code_sha256":digest(ROOT/"foodcal/named_portion.py"),"audit_code_sha256":digest(Path(__file__)),
            "photos":[[r["photo"],lookup[r["photo"]]["image_sha256"]] for r in saved]}
    if (folder/"protocol.json").exists():
        if read(folder/"protocol.json") != spec:
            raise ValueError("Serving replay protocol changed")
    else:
        put(folder/"protocol.json",spec)
    journal = folder/"responses.jsonl"
    past = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [v["photo"] for v in past] != [r["photo"] for r in saved[:len(past)]]:
        raise ValueError("Serving replay journal order differs")
    with journal.open("a") as stream:
        for number, row in enumerate(saved[len(past):],len(past)+1):
            target = lookup[row["photo"]]
            path = ROOT/target["path"]
            if digest(path)!=target["image_sha256"]:
                raise ValueError("Original photo changed")
            with Image.open(path) as src:
                rgb = ImageOps.exif_transpose(src).convert("RGB")
            similarity = engine._photo_similarity(rgb)
            result = {}
            if similarity is not None:
                for name,j in engine.columns.items():
                    got = nearest_reference(similarity,engine.grams[:,j],engine.people)
                    result[int(name.split("_")[1])] = [got["grams"],*got["range"]]
            print(json.dumps({"photo":row["photo"],"role":row["role"],"sha256":target["image_sha256"],"ranges":result}),
                  file=stream,flush=True)
            if number==1 or number%25==0 or number==len(saved):
                print("source-image nine-person ranges",number,"/",len(saved),flush=True)
    measured = [json.loads(line) for line in journal.read_text().splitlines()]
    checks = {}
    for role in ("development","calibration"):
        checked = proposed = missing = different = candidate_different = narrowed = 0
        differences = []
        for row,actual in zip(saved,measured,strict=True):
            if row["role"]!=role:
                continue
            expected = row["all_supported_ranges"]
            done = actual["ranges"]
            mismatch = set(expected) ^ set(done)
            missing += len(mismatch)
            proposals = set(row["proposed"])
            for code in sorted(expected.keys() & done.keys()):
                checked += 1
                proposed += int(int(code) in proposals)
                ref = [expected[code]["point"],*expected[code]["bounds"]["nine_peer_range"]]
                if not np.array_equal(ref,done[code]):
                    different += 1
                    candidate_different += int(int(code) in proposals)
                    narrowed += int(ref[1:] != done[code][1:])
                    differences.append({"photo":row["photo"],"food":int(code),"cached":ref,"serving":done[code]})
        checks[role] = {"meals":sum(r["role"]==role for r in saved),"supported_ranges_checked":checked,
                        "automatic_candidate_ranges_checked":proposed, "support_set_differences":missing,
                        "point_or_endpoints_different":different,"interval_endpoint_differences":narrowed,
                        "auto_candidate_differences":candidate_different,"all_differences":differences}
    put(folder/"verification.json",{"utc":utc(),"protocol_sha256":digest(folder/"protocol.json"),
                                     "responses_sha256":digest(journal),"result":checks})
    print({k:{field:v for field,v in val.items() if field!="all_differences"} for k,val in checks.items()},flush=True)


if __name__ == "__main__":
    main()
