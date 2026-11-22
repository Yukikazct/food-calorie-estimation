"""Measured-mass transfer regressor; predicts a whole plate, never each box.

ImageNet features are only an initialization. A deployable checkpoint must
contain a regression head fitted to measured Nutrition5k masses and its
validation evidence. No default grams or recipe masses are returned.
"""
import math
from pathlib import Path
import threading

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from .model import NORMALIZATION, resolve_device
from .runtime import file_sha256

MODEL_ID = "foodcal-nutrition5k-mass-v1"
ARCHITECTURE = "mobilenet_v3_small_frozen_mass_head"
PREPROCESSING = {"input_size": 224, "resize": "full_frame_square_bilinear",
                 "normalization": NORMALIZATION, "exif_transpose": True}


def mass_transform():
    # Keep the whole plate; the classifier's center crop can remove food.
    return transforms.Compose([
        transforms.Lambda(lambda image: ImageOps.exif_transpose(image).convert("RGB")),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(**NORMALIZATION)])


class MassNetwork(nn.Module):
    def __init__(self, hidden=0, pretrained_weights=None):
        super().__init__()
        if type(hidden) is not int or hidden not in (0, 64, 128):
            raise ValueError("Unsupported mass regression head")
        backbone = mobilenet_v3_small(weights=None)
        if pretrained_weights is not None:
            backbone.load_state_dict(torch.load(pretrained_weights, map_location="cpu", weights_only=True), strict=True)
        self.features, self.pool = backbone.features, backbone.avgpool
        self.head = (nn.Linear(576, 1) if hidden == 0 else
                     nn.Sequential(nn.Linear(576, hidden), nn.ReLU(), nn.Linear(hidden, 1)))
        self.register_buffer("feature_mean", torch.zeros(576))
        self.register_buffer("feature_scale", torch.ones(576))
        self.register_buffer("target_mean", torch.tensor(0.))
        self.register_buffer("target_scale", torch.tensor(1.))
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)

    def extract(self, image):
        return self.pool(self.features(image)).flatten(1)

    def predict_features(self, features):
        standardized = (features - self.feature_mean) / self.feature_scale
        return self.head(standardized).squeeze(-1)

    def grams_from_features(self, features):
        log_mass = self.predict_features(features) * self.target_scale + self.target_mean
        return torch.exp(log_mass.clamp(math.log(1.), math.log(5000.)))

    def forward(self, image):
        return self.grams_from_features(self.extract(image))


def load_mass_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != "foodcal-mass-regressor"
            or payload.get("version") != 1 or payload.get("trained") is not True
            or payload.get("architecture") != ARCHITECTURE
            or payload.get("target_scope") != "meal_total"
            or payload.get("preprocessing") != PREPROCESSING
            or payload.get("target_transform") != "standardized_log_grams"):
        raise ValueError("需要经过实测克数训练的整餐重量模型，不能使用分类或随机初始化权重")
    validation = payload.get("validation", {})
    mae = validation.get("mae_grams")
    if type(mae) not in (int, float) or not math.isfinite(mae) or mae < 0 or not validation.get("count"):
        raise ValueError("重量模型缺少有效的独立验证集记录")
    if not isinstance(payload.get("manifest_sha256"), str) or len(payload["manifest_sha256"]) != 64:
        raise ValueError("重量模型缺少固定训练数据来源")
    model = MassNetwork(payload.get("hidden"))
    model.load_state_dict(payload["state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("重量模型包含无效参数")
    if not (model.feature_scale > 0).all() or not model.target_scale > 0:
        raise ValueError("重量模型标准化参数无效")
    model.to(resolve_device(device)).eval()
    return model, {key: value for key, value in payload.items() if key != "state_dict"}


class MassEstimator:
    def __init__(self, model_path="models/food_mass/best.pt", device="cpu"):
        self.model_path, self.device = Path(model_path), device
        self.model = None
        self.lock = threading.Lock()
        self._state, self.load_error = "unloaded", None
        self._metadata = {}
        self.transform = mass_transform()

    @property
    def available(self):
        return self.model_path.is_file()

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "target_scope": "meal_total",
                "mass_source": "model_prediction", "training_dataset": "Nutrition5k",
                "input_scope": "whole_plate_overhead_RGB", "image_processing": "local_only",
                "per_food_mass_available": False, "device": str(self.device),
                **self._metadata}

    def _load(self):
        if self.model is not None:
            return
        self._state, self.load_error = "loading", None
        try:
            if not self.available:
                raise RuntimeError("重量模型尚未训练完成")
            digest = file_sha256(self.model_path)
            model, metadata = load_mass_checkpoint(self.model_path, self.device)
            if file_sha256(self.model_path) != digest:
                raise ValueError("重量权重在加载期间发生变化，请使用稳定文件重试")
            self._metadata = {"checkpoint_sha256": digest,
                              "validation": metadata["validation"],
                              "manifest_sha256": metadata["manifest_sha256"],
                              "training": metadata.get("training", {})}
        except Exception as exc:
            self.model = None
            self._state = "failed"
            self.load_error = "重量模型加载失败；不会返回默认克数，请核对模型文件后重试。"
            raise RuntimeError(self.load_error) from exc
        self.model, self.device, self._state = model, next(model.parameters()).device, "ready"

    def estimate(self, image):
        if not isinstance(image, Image.Image) or min(image.size) <= 0 or image.width * image.height > 20_000_000:
            raise ValueError("重量分析需要不超过2000万像素的有效图片")
        with self.lock, torch.inference_mode():
            self._load()
            grams = float(self.model(self.transform(image).unsqueeze(0).to(self.device)).cpu()[0])
            if not math.isfinite(grams) or not 0 < grams <= 5000:
                raise RuntimeError("重量模型没有产生有效估计，不返回默认克数")
            return {"grams_estimate": round(grams, 1), "mass_source": "model_prediction",
                    "target_scope": "meal_total", "model_id": MODEL_ID,
                    "validation_mae_grams": self._metadata["validation"]["mae_grams"],
                    "checkpoint_sha256": self._metadata["checkpoint_sha256"],
                    "note": "这是用Nutrition5k实测整盘克数训练的RGB模型估计；适用于类似俯拍餐盘。普通食堂照片的角度、餐具和食物分布可能带来较大误差。没有按框分配重量，不代表称重结果或统计置信区间。"}
