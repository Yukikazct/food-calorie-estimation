"""Estimate one user-selected visible ingredient from one RGB meal photo on CPU."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from threading import Lock

from PIL import ImageOps

from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/ingredient-photo-portion"
DINO = ROOT / "models/dinov2-small"
TRAINING_SHA = "d608f3dc561fa550a680bca539cd0c2629714b015b4ab953cc69a85b811c5072"
WEIGHTS_SHA = "c306e7d781467ff759f4e233cdbc09401150bc9dd635cad44b50b632005ff25c"
DINO_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
DINO_CONFIG_SHA = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"

# Keys identify exact existing USDA energy references. Values are the model's
# broader ingredient names. Preparation and edible portion are user choices.
TARGETS = {
    "ingredient_fdc_169757": "white rice",
    "ingredient_fdc_169704": "brown rice",
    "ingredient_fdc_168928": "pasta",
    "ingredient_fdc_168914": "rice noodles",
    "ingredient_fdc_173424": "eggs",
    "ingredient_fdc_171477": "chicken breast",
    "ingredient_fdc_170457": "tomatoes",
    "ingredient_fdc_170379": "broccoli",
    "ingredient_fdc_170393": "carrot",
    "ingredient_fdc_170000": "onions",
    "ingredient_fdc_170427": "bell peppers",
    "ingredient_fdc_169251": "mushroom",
    "ingredient_fdc_170438": "potatoes",
    "ingredient_fdc_168462": "spinach (raw)",
    "ingredient_fdc_169975": "cabbage",
    "ingredient_fdc_169230": "garlic",
}


class IngredientPhotoPortion:
    def __init__(self, model=MODEL, encoder=DINO):
        self.model = Path(model)
        self.encoder_path = Path(encoder)
        self.indices = {}
        self.encoder = self.head = None
        self._photo = self._prediction = None
        self._lock = Lock()
        try:
            config = json.loads((self.model/"config.json").read_text())
            names = config["names"]
            if (config["model"] == "rgb_geometry_25" and config["original_weights_sha256"] == WEIGHTS_SHA
                    and config["training_manifest_sha256"] == TRAINING_SHA
                    and sha256("\n".join(names).encode()).hexdigest() == "a574c16980f7b80c146a70ebc787f961e3987a60b725ab882b7f399ee5310040"
                    and isinstance(config["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", config["sha256"])
                    and file_sha256(self.model/"head.pt") == config["sha256"]
                    and file_sha256(self.encoder_path/"config.json") == DINO_CONFIG_SHA
                    and file_sha256(self.encoder_path/"model.safetensors") == DINO_SHA):
                self.indices = {key:names.index(target) for key,target in TARGETS.items()}
        except (KeyError, OSError, TypeError, ValueError):
            # A missing optional research checkpoint leaves the manual food workflow available.
            self.indices = {}

    def info(self):
        return {"ready":bool(self.indices), "foods":list(self.indices)}

    def _predict_photo(self, rgb):
        import torch
        from transformers import AutoModel
        from .dino_patch_features import encode_single_rgb_batch

        if self.encoder is None:
            head = torch.jit.load(str(self.model/"head.pt"), map_location="cpu").eval()
            encoder = AutoModel.from_pretrained(self.encoder_path, local_files_only=True).eval()
            self.encoder, self.head = encoder, head
        with torch.inference_mode():
            tokens = encode_single_rgb_batch([rgb], self.encoder, "cpu")
            grams = self.head(torch.from_numpy(tokens).float())
        if tuple(grams.shape) != (1,190):
            raise RuntimeError("食材模型输出与训练词表不匹配。")
        return grams[0].tolist()

    def predict(self, image, class_name):
        if not self.indices:
            raise RuntimeError("本机食材照片估重模型尚未就绪。")
        if not isinstance(class_name, str) or class_name not in self.indices:
            raise ValueError("请选择此模型支持的可见食材及其营养条目。")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        identity = (rgb.size, sha256(rgb.tobytes()).digest())
        with self._lock:
            if identity != self._photo:
                self._prediction = self._predict_photo(rgb)
                self._photo = identity
            grams = self._prediction[self.indices[class_name]]
        if not math.isfinite(grams) or not 0 < grams <= 5000:
            raise ValueError("模型未返回有效食材份量，请填写实际克数。")
        return {"class_name":class_name, "target_name":TARGETS[class_name],
                "estimated_g":grams, "confirmation_required":True}
