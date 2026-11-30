"""Preview one local meal photo using the exported public DFood plate bundle."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, default=ROOT / "models/dinov2-small")
    parser.add_argument("--detector", type=Path, default=ROOT / "models/grounding-dino-tiny")
    parser.add_argument("--expected-photo-sha256")
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    try:
        import cv2
        import torch

        from foodcal.public_dfood_preview import PreviewBundle, PublicPlatePreview, read_photo

        image, sha = read_photo(args.photo, args.expected_photo_sha256)
        bundle = PreviewBundle.read(args.bundle, manifest_sha256=args.expected_manifest_sha256)
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        model = PublicPlatePreview(bundle, args.encoder, args.detector)
        print(json.dumps(model.predict(image, sha), ensure_ascii=False, indent=2, allow_nan=False))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"DFood preview: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
