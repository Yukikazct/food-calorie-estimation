"""Run the trained 172-class single-dish experiment on a local photograph."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.context_mass import letterbox_tensor
from foodcal.runtime import file_sha256


DEFAULT_RUN = ROOT / "runs/vireofood172_dinobase_20261209"


@torch.inference_mode()
def predict(photos, run, device):
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
    translations = {str(row["vireo_id"]): row["legacy_names"][1]
                    for row in result["same_photos_in_both_vocabularies"]["mapping"]}
    encoder_dir = ROOT / "models/dinov2-base"
    head_file = run / "head.safetensors"
    if (file_sha256(encoder_dir / "model.safetensors") != protocol["encoder_sha256"]
            or file_sha256(encoder_dir / "config.json") != protocol["config_sha256"]
            or file_sha256(head_file) != result["head_sha256"]):
        raise ValueError("本机模型文件与训练记录不一致。")
    encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True, use_safetensors=True).to(device).eval()
    head = torch.nn.Linear(encoder.config.hidden_size, len(classes)).to(device).eval()
    head.load_state_dict(load_file(str(head_file)))
    output = []
    for photo in photos:
        with Image.open(photo) as image:
            pixels = letterbox_tensor(ImageOps.exif_transpose(image).convert("RGB"))[None].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            token = encoder(pixel_values=pixels).last_hidden_state[:, 0]
        feature = torch.nn.functional.normalize(token.float(), dim=1).half().float()
        scores, indices = head(feature).softmax(dim=1)[0].topk(3)
        candidates = []
        for score, index in zip(scores.tolist(), indices.tolist(), strict=True):
            key = str(index + 1)
            candidates.append({"id": index + 1, "name": translations.get(key, classes[key][0].replace("_", " ")),
                               "model_score": round(score, 5)})
        output.append({"photo": str(photo), "predictions": candidates})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(predict(args.photos, args.run, args.device), ensure_ascii=False, indent=2))
