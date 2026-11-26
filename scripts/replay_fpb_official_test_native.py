"""Run the released FPB YOLOv12-S predictor and frozen context blend on official test RGBs."""

import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from prepare_fpb_official_test_replay import OUT, ROOT, read, seal, sha256

REV = "307a903d49ab073ed83f01c527981aafe5da59b3"
TIMM = "timm-1.0.14-py3-none-any.whl"
SOURCES = (
    ("upstream.zip", f"https://codeload.github.com/IS2AI/Multitask-Food-Portion-Estimation/zip/{REV}",
     "cd7e564f1d96302cf20b9a3a5ca92a126dae87af6297abf129857ba66e5f07fa"),
    (TIMM, "https://files.pythonhosted.org/packages/a1/76/b8132f148890427715f9ab2776b71e9c3d736d6406ac80eeccb0948fe8a0/" + TIMM,
     "16653695ff420cf4e87e384c8654f2ee6be2070bcb4a0e840b5c6764ee0547ec"),
)


def library():
    library_path = OUT / "upstream"
    for filename, url, digest in SOURCES:
        archive = OUT / filename
        if not archive.exists():
            tmp = archive.with_suffix(".part")
            subprocess.run(["curl", "-fLsS", "--max-time", "120", "--retry", "2", url, "-o", str(tmp)], check=True)
            if sha256(tmp.read_bytes()) != digest:
                raise ValueError(f"Downloaded source digest differs: {filename}")
            tmp.replace(archive)
        if sha256(archive.read_bytes()) != digest:
            raise ValueError(f"Source digest differs: {filename}")
        with ZipFile(archive) as data:
            prefix = "Multitask-Food-Portion-Estimation-" + REV + "/" if filename == "upstream.zip" else ""
            for member in data.namelist():
                relative = Path(member.removeprefix(prefix))
                if (member.endswith("/") or relative.is_absolute() or ".." in relative.parts
                        or relative.parts[0] not in ("ultralytics", "timm")):
                    continue
                dest = library_path / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                with data.open(member) as source, dest.open("wb") as target:
                    shutil.copyfileobj(source, target)
    sys.path.insert(0, str(library_path))
    os.environ["YOLO_CONFIG_DIR"] = str(OUT / "upstream_conf")


def load_native():
    import torch
    from ultralytics.models.yolo.detect.predict import DetectionPredictor

    plan = read(OUT / "plan.json")
    weights = ROOT / "runs/per_dish_weight_candidates_v2/YOLOv12S.pt"
    provenance = ROOT / "models/fpb-food-weight/provenance.json"
    if (sha256(weights.read_bytes()) != plan["original_checkpoint"]
            or sha256(provenance.read_bytes()) != "d735d5049582f99000d6dd15111e9ab0ef1971b1e4f3b74200e79b936dc7ed33"):
        raise ValueError("Released S weights or reviewed native classes changed")
    allowed = []
    for name in read(provenance)["allowed_checkpoint_types"]:
        module, attr = name.rsplit(".", 1)
        allowed.append(getattr(importlib.import_module(module), attr))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    predictor = DetectionPredictor(overrides={"imgsz": 640, "device": "cpu", "conf": .25, "batch": 1,
                                             "save": False, "mode": "predict", "verbose": False})
    predictor.setup_model(model, verbose=False)
    if predictor.args.iou != .7 or predictor.args.max_det != 300 or not predictor.model.pt:
        raise ValueError("Unexpected inference defaults in the upstream predictor")
    return predictor


def predict():
    library()
    import torch
    from PIL import Image
    from foodcal.context_mass import load_checkpoint
    from study_fpb_detected_mass import context_predict

    torch.set_num_threads(1)
    predictor = load_native()
    # Upstream select_device resets the CPU thread count while setting up its predictor.
    torch.set_num_threads(1)
    plan = read(OUT / "plan.json")
    selection = ROOT / "runs/fpb_detected_mass_v2/selection.json"
    checkpoint = ROOT / "runs/context_mass_v2/best.pt"
    if (sha256(checkpoint.read_bytes()) != plan["context_checkpoint"]
            or sha256(selection.read_bytes()) != plan["selection_sha256"]):
        raise ValueError("Context checkpoint or its selection record changed")
    share = read(selection)["selected_share"]
    context, _ = load_checkpoint(checkpoint, "cpu")
    images = read(OUT / "images.json")
    frozen = {"script_sha256": sha256(Path(__file__).read_bytes()),
              "plan_sha256": sha256((OUT / "plan.json").read_bytes()),
              "images_sha256": sha256((OUT / "images.json").read_bytes()),
              "source_digests": {name: digest for name, _, digest in SOURCES},
              "source_weights_sha256": plan["original_checkpoint"], "context_sha256": plan["context_checkpoint"],
              "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads()}
    seal(OUT / "predictor_lock.json", frozen)
    results = OUT / "predictions_by_sha256"
    results.mkdir(exist_ok=True)
    unique = {r["lfs_sha256"]: r for r in images}
    completed, unavailable = 0, 0
    with torch.inference_mode():
        for digest, row in unique.items():
            target = results / (digest + ".json")
            if target.exists():
                completed += 1
                continue
            path = ROOT / row["local_path"]
            if not path.is_file():
                unavailable += 1
                continue
            if sha256(path.read_bytes()) != digest:
                raise ValueError(f"Changed RGB: {path}")
            prediction = predictor(str(path))[0]
            h, w = prediction.orig_shape
            regions = []
            for i, (x0, y0, x1, y1, score, cls) in enumerate(prediction.boxes.data.tolist()):
                regions.append({"bbox": [x0 / w, y0 / h, x1 / w, y1 / h], "bbox_xyxy": [x0, y0, x1, y1],
                                "source_class_id": int(cls), "score": score,
                                "raw_g": prediction.mtl[i][2].item()})
            rgb = Image.fromarray(prediction.orig_img[:, :, ::-1].copy())
            for region, local in zip(regions, context_predict(context, rgb, regions, "cpu"), strict=True):
                region["context_g"] = local
                region["fused_g"] = region["raw_g"] if local is None else (1-share)*region["raw_g"] + share*local
            seal(target, {"rgb_sha256": digest, "width": w, "height": h, "regions": regions})
            completed += 1
            if completed % 100 == 0:
                print(f"{completed}/{len(unique)} RGB predictions", flush=True)
    print(f"Available {completed}/{len(unique)} predictions; {unavailable} pending downloads", flush=True)
    if completed == len(unique):
        receipt = {k: sha256((results / (k + ".json")).read_bytes()) for k in sorted(unique)}
        seal(OUT / "prediction_digests.json", receipt)
        seal(OUT / "prediction_lock.json", {"photos": len(images), "unique_images": len(receipt),
             "index_sha256": sha256((OUT / "prediction_digests.json").read_bytes()),
             "predictor_sha256": sha256((OUT / "predictor_lock.json").read_bytes())})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    predict()
