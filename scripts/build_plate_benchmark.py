"""Build a fixed synthetic mixed-plate benchmark from the frozen manifest.

The plates are rendered once and reused.  Training, validation and test source
photographs are kept in their original splits; this script never trains.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodcal.data import load_config
from foodcal.plates import (DEFAULT_MIX, DEFAULT_SIZE, EVAL_MIX, json_dump, make_specs,
                            read_specs, render_spec, validate_specs, write_specs)
from foodcal.training import read_manifest


_WORKER = {}


def _init_worker(rows_by_id, size):
    _WORKER["rows"] = rows_by_id
    _WORKER["size"] = size


def _render_one(arg):
    spec, image_path = arg
    image = render_spec(spec, _WORKER["rows"], _WORKER["size"])
    Path(image_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path, format="JPEG", quality=92, optimize=True)
    return image_path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _grid(specs, rows_by_id, class_names, path, size=256, count=12):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    chosen = specs[:count]
    columns = 4
    rows = (len(chosen) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(10, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, spec in zip(axes, chosen):
        axis.imshow(render_spec(spec, rows_by_id, size))
        axis.set_title(" + ".join(class_names[label] for label in spec["labels"]), fontsize=8)
        axis.axis("off")
    for axis in axes[len(chosen):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output", default="runs/plate_benchmark_v1")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--train", type=int, default=12000)
    parser.add_argument("--val", type=int, default=600)
    parser.add_argument("--test", type=int, default=800)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.size < 128:
        raise SystemExit("plate size must be at least 128")
    config = load_config(args.config)
    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit("output already exists; pass --force to rebuild")
    output.mkdir(parents=True, exist_ok=True)
    (output / "specs").mkdir(parents=True, exist_ok=True)
    rows = read_manifest(config["data"]["manifest"], config["classes"], verify_splits=("train", "val", "test"))
    rows_by_id = {row["sample_id"]: row for row in rows}
    specs = {}
    specs["train"] = make_specs(rows, args.train, seed=args.seed, split="train",
                                sizes=[1, 2, 3], probabilities=[p for _, p in DEFAULT_MIX])
    specs["val"] = make_specs(rows, args.val, seed=args.seed, split="val",
                              sizes=[2, 3], probabilities=[p for _, p in EVAL_MIX])
    specs["test"] = make_specs(rows, args.test, seed=args.seed, split="test",
                               sizes=[2, 3], probabilities=[p for _, p in EVAL_MIX])
    for split, values in specs.items():
        validate_specs(values, rows, config["classes"])
        write_specs(output / "specs" / (split + ".csv"), values)
    tasks = []
    for split, values in specs.items():
        for spec in values:
            tasks.append((spec, output / "images" / split / (spec["plate_id"] + ".jpg")))
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(rows_by_id, args.size)) as pool:
            list(pool.map(_render_one, tasks, chunksize=16))
    else:
        _init_worker(rows_by_id, args.size)
        for task in tasks:
            _render_one(task)
    _grid(specs["val"], rows_by_id, config["classes"], output / "val_plates.png", args.size)
    _grid(specs["test"], rows_by_id, config["classes"], output / "test_plates.png", args.size)
    counts = {}
    for split, values in specs.items():
        counts[split] = {"plates": len(values),
                         "classes": {name: sum(label in spec["labels"] for spec in values)
                                     for label, name in enumerate(config["classes"])},
                         "parts": {str(n): sum(len(spec["labels"]) == n for spec in values) for n in (1, 2, 3)}}
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Synthetic mixed plates composed from single-dish Food-101 photographs; not real canteen overlap accuracy",
        "seed": args.seed, "plate_size": args.size, "manifest": config["data"]["manifest"],
        "manifest_sha256": _sha(config["data"]["manifest"]),
        "classes": config["classes"], "class_names_zh": config["class_names_zh"],
        "recipes": {"train": "1/2/3 dishes with probabilities .2/.5/.3; 50% split, 50% blob layout",
                    "val": "2/3 dishes with probabilities .5/.5; both layouts",
                    "test": "2/3 dishes with probabilities .5/.5; both layouts"},
        "source_disjoint": True, "test_used_for_training": False, "counts": counts,
        "implementation_sha256": {name: _sha(ROOT / "foodcal" / name) for name in ("plates.py", "model.py", "training.py")},
        "images": "JPEG quality 92; source images opened with EXIF correction and random cover crop",
    }
    json_dump(output / "protocol.json", protocol)
    print(json.dumps({"output": str(output), "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
