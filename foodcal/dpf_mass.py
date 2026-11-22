"""Offline DPF-Nutrition whole-meal weight inference with the published Food2K weights."""
import hashlib
import math
from pathlib import Path
import threading
from types import ModuleType

from PIL import Image, ImageOps

from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/dpf-nutrition"
DEPTH_DIR = ROOT / "models/depth-anything-v2-small"
MODEL_ID = "DPF-Nutrition-Food2K"
HUB_REVISION = "05850dd44c18c12e2af4bfd7ff17e570164ea098"
GRAPH_REVISION = "ed37fbefd5582e7963c08c2815761ab4566cd838"
WEIGHTS_SHA256 = "609fe5230c153be4143b83fbc476e7d1b864743772993aad8955abb4623a6b67"
GRAPH_SHA256 = "f58fdb7d2bec2e489d20c9054d7f160434bf483e20a4e3ace3ce185663a34cc5"
DEPTH_DIGESTS = {
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
    "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
}
NOTE = "整餐可食重量的模型估计。507 张 Nutrition5k 俯拍餐盘平均绝对误差约 31 克，482 张中餐开发照片约 106 克；换餐具或拍摄角度会影响结果。"


class DpfMealEstimator:
    def __init__(self, device="auto", model_dir=MODEL_DIR, depth_dir=DEPTH_DIR):
        self.model_dir = Path(model_dir)
        self.depth_dir = Path(depth_dir)
        self.requested_device = device
        self.device = None
        self.model = self.depth = self.processor = self.rgb_transform = None
        self.lock = threading.Lock()
        self._state, self.load_error = "unloaded", None

    @property
    def available(self):
        return (all((self.model_dir / name).is_file() for name in ("dpf_nutrition.py", "dpf_nutrition_food2k.pt"))
                and all((self.depth_dir / name).is_file() for name in DEPTH_DIGESTS))

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "target_scope": "meal_total", "mass_is_measured": False,
                "source": "https://huggingface.co/T0MYYY/dpf-nutrition/tree/" + HUB_REVISION,
                "weight_revision": HUB_REVISION, "checkpoint_sha256": WEIGHTS_SHA256, "license": "CC-BY-NC-4.0",
                "input": "single_rgb_with_predicted_relative_depth", "per_food_mass_available": False,
                "device": self.device or self.requested_device,
                "domain_results": {"nutrition5k_official_test": {"photos": 507, "mae_grams": 30.56},
                                   "dfood_tj_development": {"photos": 482, "mae_grams": 106.02},
                                   "fpb_external": {"photos": 108, "mae_grams": 615.26}}}

    def _load(self):
        if self.model is not None:
            return
        if not self.available:
            raise RuntimeError("尚未安装完整的 DPF 整餐权重与相对深度模型，可运行 scripts/prepare_dpf_meal_model.py 准备本地文件。")
        self._state = "loading"
        try:
            import torch
            from torchvision import transforms
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            from .model import resolve_device
            if self.requested_device == "mps" and not torch.backends.mps.is_available():
                raise ValueError("当前设备不支持 MPS，可以选择 cpu 或 auto")
            device = resolve_device(self.requested_device)
            weights = self.model_dir / "dpf_nutrition_food2k.pt"
            if file_sha256(weights) != WEIGHTS_SHA256:
                raise ValueError("DPF 整餐权重摘要不符")
            for name, expected in DEPTH_DIGESTS.items():
                if file_sha256(self.depth_dir / name) != expected:
                    raise ValueError("相对深度模型文件校验失败：" + name)
            graph = self.model_dir / "dpf_nutrition.py"
            source = graph.read_bytes()
            if hashlib.sha256(source).hexdigest() != GRAPH_SHA256:
                raise ValueError("DPF 网络结构文件校验失败")
            # Use only the reviewed upstream graph. Executing the exact
            # verified bytes also avoids an unchecked pyc in the model directory.
            module = ModuleType("foodcal_pinned_dpf_graph")
            module.__dict__["print"] = lambda *args, **kwargs: None
            exec(compile(source, str(graph), "exec"), module.__dict__)
            scale = module.DPFNutritionNet(["calories", "mass", "fat", "carb", "protein"], pretrained=False)
            state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
            scale.load_state_dict(state, strict=True)
            scale.eval().to(device)
            processor = AutoImageProcessor.from_pretrained(self.depth_dir, local_files_only=True, use_fast=False)
            depth = AutoModelForDepthEstimation.from_pretrained(self.depth_dir, local_files_only=True).eval().to(device)
            rgb_transform = transforms.Compose([
                transforms.Resize((336, 448)),
                transforms.ToTensor(),
                transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
            ])
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
            self._state, self.load_error = "failed", "DPF 整餐模型加载失败：" + str(exc)
            raise RuntimeError(self.load_error) from exc
        self.device = str(device)
        self.model, self.depth, self.processor, self.rgb_transform = scale, depth, processor, rgb_transform
        self._state, self.load_error = "ready", None

    def estimate(self, image):
        import numpy as np
        import torch
        if not isinstance(image, Image.Image) or min(image.size) < 1 or image.width * image.height > 20_000_000:
            raise ValueError("请提供不超过 2000 万像素的餐盘照片")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        with self.lock, torch.inference_mode():
            self._load()
            inp = self.processor(images=rgb, return_tensors="pt").to(self.device)
            depth = self.depth(**inp)
            values = self.processor.post_process_depth_estimation(depth, target_sizes=[(rgb.height, rgb.width)])
            values = values[0]["predicted_depth"].detach().float().cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError("相对深度模型未给出有效数值")
            lo, hi = float(values.min()), float(values.max())
            values = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
            # Match upstream's 16-bit image cache before bilinear resampling.
            quantized = (np.clip(values, 0, 1) * 65535).astype(np.uint16).astype(np.float32)
            maximum = float(quantized.max())
            if maximum > 1:
                quantized /= 65535 if maximum > 255 else 255
            resized = Image.fromarray(quantized).resize((448, 336), Image.Resampling.BILINEAR)
            channel = torch.from_numpy(np.array(resized, dtype=np.float32))[None, None].to(self.device)
            inputs = self.rgb_transform(rgb)[None].to(self.device)
            grams = float(self.model(inputs, channel)["mass"].item())
        if not math.isfinite(grams) or grams <= 0:
            raise RuntimeError("模型未给出有效的正克数")
        return {"grams_estimate": round(grams, 1), "mass_source": "model_prediction", "target_scope": "meal_total",
                "model_id": MODEL_ID, "device": self.device, "note": NOTE}
