"""Prepare pinned DPF/Depth Anything assets, reusing verified local downloads."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.dpf_mass import DEPTH_DIGESTS, DEPTH_DIR, GRAPH_REVISION, GRAPH_SHA256, HUB_REVISION, MODEL_DIR, WEIGHTS_SHA256
from download_chinese_vlm import fetch, verified

CACHE = ROOT / "runs/direct_mass_models_v1/external"
DEPTH_REV = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def prepare(endpoint, model_dir=MODEL_DIR, depth_dir=DEPTH_DIR):
    weights = "dpf_nutrition_food2k.pt"
    graph = "nutrition5k_pkg/models/dpf_nutrition.py"
    assets = [
        (model_dir / weights, CACHE / "T0MYYY--dpf-nutrition" / weights, 365029957, WEIGHTS_SHA256,
         f"{endpoint}/T0MYYY/dpf-nutrition/resolve/{HUB_REVISION}/{weights}"),
        (model_dir / "dpf_nutrition.py", CACHE / "dpf-src" / graph, 7537, GRAPH_SHA256,
         f"https://raw.githubusercontent.com/T0MYYY/Nutrition5k/{GRAPH_REVISION}/{graph}"),
    ]
    depth_sizes = {"config.json":950, "preprocessor_config.json":775, "model.safetensors":99173660}
    for name, size in depth_sizes.items():
        url = f"{endpoint}/depth-anything/Depth-Anything-V2-Small-hf/resolve/{DEPTH_REV}/{name}"
        assets.append((depth_dir / name, CACHE / "depth-anything--Depth-Anything-V2-Small-hf" / name,
                       size, DEPTH_DIGESTS[name], url))
    model_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for target, cached, size, expected, url in assets:
            if verified(target, size, expected):
                print("已核验", target)
                continue
            temporary = target.with_suffix(target.suffix + ".part")
            if verified(cached, size, expected):
                temporary.unlink(missing_ok=True)
                try:
                    os.link(cached, temporary)
                except OSError:
                    shutil.copyfile(cached, temporary)
            else:
                fetch(url, temporary, size)
            if not verified(temporary, size, expected):
                raise ValueError(f"文件校验失败：{temporary}")
            temporary.replace(target)
            print("已准备", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", choices=("https://huggingface.co","https://hf-mirror.com"),
                        default="https://huggingface.co")
    prepare(parser.parse_args().endpoint)
