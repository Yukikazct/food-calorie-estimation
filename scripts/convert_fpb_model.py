"""Convert the one reviewed FPB YOLOv12-S release to a local tensor-only artifact.

Original checkpoint loading always uses weights_only=True and a fixed allowlist.
No source repository modules are executed and site-packages is never modified.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
import yaml

from foodcal.fpb import (ARCHITECTURE, CHECKPOINT_SHA256, IMAGE_SIZE, SOURCE_REPOSITORY,
                         SOURCE_REVISION, build_fpb_graph, load_reviewed_source_checkpoint,
                         preprocess, reviewed_checkpoint_globals, sha256_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="models/fpb-food-weight")
    parser.add_argument("--verify-image", help="Optional real image for conversion-equivalence checking")
    args = parser.parse_args()
    source_path = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output already exists; choose a new directory to preserve the previous artifact")
    source, checkpoint = load_reviewed_source_checkpoint(source_path)
    model = build_fpb_graph()
    model.load_state_dict(source.state_dict(), strict=True)
    probes = [("synthetic_zero_structure_check", torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))]
    image_hash = None
    if args.verify_image:
        path = Path(args.verify_image)
        with Image.open(path) as image:
            tensor, _ = preprocess(image)
        probes.append(("real_image_conversion_equivalence", tensor))
        image_hash = sha256_file(path)
    checks = []
    with torch.inference_mode():
        for kind, tensor in probes:
            before, after = source(tensor), model(tensor)
            maximum_difference = float((before - after).abs().max())
            if not torch.isfinite(after).all() or not torch.allclose(before, after, rtol=1e-6, atol=1e-6):
                raise RuntimeError(f"Converted graph disagrees with reviewed source graph: {maximum_difference}")
            checks.append({"kind": kind, "max_absolute_difference": maximum_difference,
                           "output_shape": list(after.shape), "finite": True})
    output.mkdir(parents=True)
    weights = output / "model.safetensors"
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, str(weights),
              metadata={"format": "pt", "architecture": ARCHITECTURE,
                        "source_checkpoint_sha256": CHECKPOINT_SHA256})
    config = {"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "mass_channel": 4,
              "class_start_channel": 5, "mass_unit": "grams", "id2label": source.names,
              "model_class": "FPBFoodWeightEstimator", "source_training_imgsz": checkpoint["train_args"]["imgsz"]}
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    # For auditing only. Runtime graph is hardcoded and does not eval this YAML.
    (output / "source_graph.yaml").write_text(yaml.safe_dump(source.yaml, sort_keys=False))
    roundtrip = build_fpb_graph()
    roundtrip.load_state_dict(load_file(str(weights)), strict=True)
    with torch.inference_mode():
        expected, actual = model(probes[-1][1]), roundtrip(probes[-1][1])
        if not torch.equal(expected, actual):
            raise RuntimeError("Safetensors roundtrip changed inference outputs")
    provenance = {"converted_utc": datetime.now(timezone.utc).isoformat(),
                  "source_repository": SOURCE_REPOSITORY, "source_revision": SOURCE_REVISION,
                  "source_checkpoint_name": source_path.name, "source_checkpoint_sha256": CHECKPOINT_SHA256,
                  "source_load": "torch.load(weights_only=True), fixed reviewed safe_globals and exact hash",
                  "allowed_checkpoint_types": sorted(reviewed_checkpoint_globals()),
                  "runtime_load": "safetensors only; fixed local graph; strict state_dict",
                  "safetensors_sha256": sha256_file(weights), "safetensors_bytes": weights.stat().st_size,
                  "config_sha256": sha256_file(output / "config.json"),
                  "source_graph_sha256": sha256_file(output / "source_graph.yaml"),
                  "adapter_sha256": sha256_file(ROOT / "foodcal/fpb.py"),
                  "conversion_script_sha256": sha256_file(Path(__file__)),
                  "verification_image_sha256": image_hash, "conversion_checks": checks,
                  "safetensors_roundtrip_equal": True, "model_parameters": sum(x.numel() for x in model.parameters()),
                  "torch_version": torch.__version__, "source_code_license": "AGPL-3.0",
                  "dataset_license": "CC-BY-NC-4.0",
                  "scope": "External FPB 138-class model. Conversion checks establish implementation fidelity, not accuracy."}
    (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output), "checks": checks, "safetensors_sha256": provenance["safetensors_sha256"],
                      "parameters": provenance["model_parameters"], "roundtrip_equal": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
