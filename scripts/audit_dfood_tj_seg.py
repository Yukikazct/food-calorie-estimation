"""Inventory the official DFood-TJ V3 segmentation ZIP without extracting images."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

from prepare_dishseg_pilot import ROOT, difference_hash, stable_key, write_json


FILENAME = "DFoodTJ-Seg.zip"
ARCHIVE_BYTES = 2712730800
ARCHIVE_MD5 = "9be5ff1324e0e1db6d320a22cd75e469"
FILE_ID = "dbb36b5994108ea22ba3be3050463c96"
DOI = "10.57760/sciencedb.28012"


def inventory(archive):
    groups = {"img": {}, "maskrcnn_groundtruth": {}}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if (item.is_dir() or len(path.parts) != 3 or path.parts[0] != "DFoodTJ-Seg" or path.parts[1] not in groups):
            continue
        folder, suffix = path.parts[1], path.suffix.casefold()
        allowed = {".jpg", ".jpeg", ".png"} if folder == "img" else {".png"}
        if suffix not in allowed:
            continue
        if path.stem in groups[folder] or not 0 < item.file_size <= 32 * 1024**2:
            raise ValueError(f"Ambiguous or unexpectedly large image entry: {item.filename}")
        groups[folder][path.stem] = item
    images, masks = groups["img"], groups["maskrcnn_groundtruth"]
    if not images or not masks or not images.keys() & masks.keys():
        raise ValueError("Official archive has no pairable image and mask entries")
    return images, masks


def inspect_pairs(archive, limit, *, skip=0):
    images, masks = inventory(archive)
    matched = sorted(images.keys() & masks.keys(), key=stable_key)
    sample, modes = [], Counter()
    for key in matched[skip:skip + limit]:
        image_bytes, mask_bytes = archive.read(images[key]), archive.read(masks[key])
        with Image.open(BytesIO(image_bytes)) as image, Image.open(BytesIO(mask_bytes)) as mask:
            if max(image.width * image.height, mask.width * mask.height) > 20_000_000:
                raise ValueError(f"Unexpected image dimensions: {key}")
            image.load()
            mask.load()
            modes[mask.mode] += 1
            sample.append({"id": key, "image_member": images[key].filename, "mask_member": masks[key].filename,
                           "image_size": image.size, "mask_size": mask.size, "same_dimensions": image.size == mask.size,
                           "mask_mode": mask.mode, "mask_colors": len(colors) if (colors := mask.getcolors(maxcolors=4096)) is not None else None,
                           "image_sha256": sha256(image_bytes).hexdigest(), "mask_sha256": sha256(mask_bytes).hexdigest(),
                           "image_dhash": f"{difference_hash(image):016x}"})
    return {"images": len(images), "masks": len(masks), "same_stem_pairs": len(matched),
            "unpaired_images": len(images.keys() - masks.keys()), "unpaired_masks": len(masks.keys() - images.keys()),
            "sampled_pairs": len(sample), "same_size_sampled": sum(row["same_dimensions"] for row in sample),
            "mask_modes": dict(modes), "sample": sample}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/dfood_tj_v3" / FILENAME)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=80)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "data/processed") or not 1 <= args.sample <= 200:
        parser.error("Use a new path under data/processed and a sample size between 1 and 200")
    if not args.archive.is_file():
        parser.error(f"Verified official ZIP required: {args.archive}")
    with args.archive.open("rb") as stream:
        if args.archive.stat().st_size != ARCHIVE_BYTES or file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("Archive differs from the official V3 size or digest")
        stream.seek(0)
        digest = file_digest(stream, "sha256").hexdigest()
        with ZipFile(stream) as archive:
            report = inspect_pairs(archive, args.sample)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"doi": DOI, "version": "V3", "file_id": FILE_ID, "archive_size": ARCHIVE_BYTES,
               "archive_md5": ARCHIVE_MD5, "archive_sha256": digest, **report,
               "scope": "Pairing and file geometry only; no label mapping, training, re-distribution, or claim of source independence"})


if __name__ == "__main__":
    main()
