"""Apply the frozen atlas RGB extractor to the reserve after the development gate."""

from collections import Counter
import json
from pathlib import Path

import torch
import ultralytics

import extract_singapore_atlas_rgb_geometry as frozen


DEVELOPMENT = frozen.ROOT / "runs/singapore_atlas_portion_geometry_v1/develop.json"
OUTPUT = frozen.ROOT / "runs/singapore_atlas_rgb_geometry_reserved_v1"


def main():
    protocol_path = frozen.OUT / "protocol.json"
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    source = frozen.SOURCE.read_bytes()
    extractor_sha = frozen.digest(Path(frozen.__file__).read_bytes())
    if (extractor_sha != protocol["extractor_sha256"] or frozen.digest(source) != protocol["input_manifest_sha256"]
            or frozen.digest(frozen.MODEL.read_bytes()) != protocol["checkpoint_sha256"]
            or frozen.PREDICT_OPTIONS != protocol["model_parameters"]
            or str(torch.__version__) != protocol["torch"] or ultralytics.__version__ != protocol["ultralytics"]
            or frozen.cv2.__version__ != protocol["opencv"]):
        raise ValueError("The development extract configuration has changed")

    selected, group_count, photo_count = frozen.plan(source)
    included = {key for key, _ in selected}
    manifest = json.loads(source)
    planned = sorted(((key, row) for key, row in manifest.items() if key not in included),
                     key=lambda pair: pair[1]["image_sha256"])
    group_keys = {row["series_group"] for _, row in planned}
    if len(planned) != photo_count - len(selected) or len(group_keys) != frozen.HOLDOUT_GROUPS:
        raise ValueError("Unexpected reserved group or photo count")
    if group_keys & {manifest[key]["series_group"] for key in included}:
        raise ValueError("The reserve shares a group with development")

    gate_sha = frozen.digest(DEVELOPMENT.read_bytes())
    OUTPUT.mkdir(parents=True, exist_ok=False)
    frozen.write_json(OUTPUT / "protocol.json", {
        **protocol, "planned_photos": len(planned), "excluded_photos": len(selected),
        "eligible_groups": len(group_keys), "total_groups": group_count,
        "role": "reserved", "development_extract_protocol_sha256": frozen.digest(protocol_bytes),
        "frozen_development_gate_sha256": gate_sha,
        "review": "Every eligible reserved JPEG is processed automatically. No manual visual review or selection.",
    })

    torch.set_num_threads(4)
    frozen.cv2.setNumThreads(2)
    model = ultralytics.FastSAM(str(frozen.MODEL))
    batch_size = protocol["batch_size"]
    results = {}
    for start in range(0, len(planned), batch_size):
        rows = planned[start:start + batch_size]
        images = [frozen.open_photo(key, row) for key, row in rows]
        inferred = model(images, device=protocol["device"], **frozen.PREDICT_OPTIONS)
        for (key, row), photo, result in zip(rows, images, inferred, strict=True):
            results[key] = frozen.feature(row, *frozen.measure(photo, result))
        print(f"{len(results)}/{len(planned)}", flush=True)

    feature_file = OUTPUT / "feature.json"
    frozen.write_json(feature_file, results)
    frozen.write_json(OUTPUT / "summary.json", {
        "photos": len(results), "features_sha256": frozen.digest(feature_file.read_bytes()),
        "statuses": dict(Counter(item["status"] for item in results.values())),
        "food_geometry": sum(row["food_area_px"] is not None for row in results.values()),
        "plate_geometry": sum(row["plate_area_px"] is not None for row in results.values()),
    })


if __name__ == "__main__":
    main()
