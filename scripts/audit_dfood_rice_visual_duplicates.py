"""Look for source repeats using spatially matched food texture across sealed photos."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from prepare_dfood_weighed_masks import OUT, ROOT, digest
from fetch_dfood_portion_images import save


def features(row):
    image_bytes = (ROOT / row["image_path"]).read_bytes()
    mask_bytes = (ROOT / row["mask_path"]).read_bytes()
    if digest(image_bytes) != row["image_sha256"] or digest(mask_bytes) != row["mask_sha256"]:
        raise ValueError("Original photo or mask changed")
    gray = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    labels = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if gray.shape != labels.shape:
        raise ValueError("Raw orientation differs")
    yy, xx = np.nonzero(labels)
    region = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
    gray, labels = gray[region], labels[region]
    scale = min(1., 520 / max(gray.shape))
    size = (max(1, round(gray.shape[1]*scale)), max(1, round(gray.shape[0]*scale)))
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    inside = cv2.distanceTransform(np.pad((labels > 0).astype("uint8"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    neutral = np.full(gray.shape, 128, dtype=np.uint8)
    neutral[labels > 0] = gray[labels > 0]
    # Features must be well inside the food. All background, including any scale display, is constant.
    sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=.025)
    points, desc = sift.detectAndCompute(neutral, (inside >= 3).astype("uint8"))
    records = [
        i for i, point in enumerate(points)
        if inside[round(point.pt[1]), round(point.pt[0])] >= max(3., 1.5*point.size)
    ]
    points_xy = np.array([points[i].pt for i in records], dtype=np.float32)
    inst = np.array([labels[round(y),round(x)] for x,y in points_xy], dtype=np.int32)
    return points_xy, desc[records] if records else None, inst, int((labels > 0).sum())


def candidates(pair, features_by_id, *, with_geometry=False):
    left, right = pair
    p, a, ai, left_area = features_by_id[left]
    q, b, bi, right_area = features_by_id[right]
    if min(len(p), len(q)) < 6:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2SQR)
    forward = [(m.queryIdx, m.trainIdx) for m,n in matcher.knnMatch(a,b,k=2) if m.distance < (.77**2)*n.distance]
    if len(forward) < 6:
        return None
    backward = {(m.trainIdx, m.queryIdx) for m,n in matcher.knnMatch(b,a,k=2) if m.distance < (.77**2)*n.distance}
    pairs = sorted(set(forward) & backward)
    if len(pairs) < 6:
        return None
    left_ids, right_ids = np.array(pairs).T
    src, dst = p[left_ids], q[right_ids]
    transform, valid = cv2.findHomography(src, dst, cv2.RANSAC, 3., maxIters=500, confidence=.995)
    if transform is None or valid is None:
        return None
    accepted = valid.ravel().astype(bool)
    ips, iqs = src[accepted], dst[accepted]
    def separated(points):
        return len(set(map(tuple,np.rint(points / 3).astype(int))))
    n = min(separated(ips), separated(iqs))
    if n < 6:
        return None
    cover = min(cv2.contourArea(cv2.convexHull(ips))/left_area, cv2.contourArea(cv2.convexHull(iqs))/right_area)
    if cover < .0075:
        return None
    result = {
        "ids": [left, right], "mutual_matches": len(pairs), "inliers": int(accepted.sum()),
        "distinct_inlier_positions": n, "min_normalized_hull_area": round(cover, 4),
        "instance_pair_support": sorted(Counter(zip(ai[left_ids[accepted]].tolist(), bi[right_ids[accepted]].tolist())).values(), reverse=True),
        "strong": n >= 12 and cover >= .025,
    }
    if with_geometry:
        result["_mapping"] = transform
        result["_dest_points"] = iqs
    return result


def review_sheet(records, hits, dest):
    cell_w, cell_h = 225, 165
    sheet = Image.new("RGB", (4 * cell_w, ((len(hits)+1)//2) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, pair in enumerate(hits):
        for j, key in enumerate(pair["ids"]):
            row = records[key]
            with Image.open(ROOT / row["image_path"]) as source, Image.open(ROOT / row["mask_path"]) as mask:
                original = source.convert("RGB")
                silhouette = mask.point(lambda v: 255 if v else 0)
                tile = Image.composite(original, Image.new("RGB", original.size, "#dedede"), silhouette)
                tile = tile.crop(silhouette.getbbox())
                tile.thumbnail((cell_w-3,cell_h-23))
            x = (2*(i%2)+j)*cell_w
            y = (i//2)*cell_h
            sheet.paste(tile, (x+(cell_w-tile.width)//2,y))
            draw.text((x+10,y+cell_h-18), f"{i+1}. {key}", fill="#222222")
    sheet.save(dest, quality=94)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT / "frozen/accepted.jsonl")
    parser.add_argument("--output", type=Path, default=OUT / "visual_identity")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(20261123)
    records = {r["id"]:r for line in args.manifest.read_text().splitlines() if (r:=json.loads(line))}
    desc = {key:features(row) for key,row in records.items()}
    all_pairs = list(combinations(sorted(records), 2))
    hits = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for hit in pool.map(lambda pair: candidates(pair, desc), all_pairs):
            if hit is None:
                continue
            first, second = (records[k] for k in hit["ids"])
            hit.update(cross_role=first["role"]!=second["role"], cross_group=first["group"]!=second["group"],
                       roles=[first["role"], second["role"]])
            hits.append(hit)
    hits.sort(key=lambda r:(-r["distinct_inlier_positions"], -r["min_normalized_hull_area"]))
    report = {
        "manifest_sha256": digest(args.manifest.read_bytes()), "opencv_version": cv2.__version__,
        "photos": len(records), "pairs_compared": len(all_pairs),
        "scope": "All frozen pairs. SIFT descriptors entirely on food or neutralized outer pixels; mutual two-way 0.77 ratio match, 3-pixel homography RANSAC. Retrieve >=6 coordinate-distinct matches, spanning >=0.75% of the food area on both originals. Strong flag requires >=12 and >=2.5%. Geometric similarity requires visual interpretation. No masses used.",
        "cross_role_strong": sum(r["strong"] and r["cross_role"] for r in hits),
        "cross_group_strong": sum(r["strong"] and r["cross_group"] for r in hits),
        "all_strong": sum(r["strong"] for r in hits),
        "retained": len(hits), "candidate_pairs": hits,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "food_sift.json", (json.dumps(report, indent=2) + "\n").encode())
    if hits:
        review_sheet(records, hits, args.output / "food_sift_pairs.jpg")
    print({k:v for k,v in report.items() if k not in ("candidate_pairs", "scope")})


if __name__ == "__main__":
    main()
