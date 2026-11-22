"""Supervised instance mass from its RGB crop, full image and geometry.

The model accepts no dish name, class index or meal-total estimate. It must be
trained on measured per-box grams; no pixel-area allocation is performed.
"""
import math
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.transforms import functional as TF

ARCHITECTURE = "frozen_food_resnet50_full_and_crop_geometry_log_mass_v2"
FEATURE_DIM = 2048 * 2 + 8
PREPROCESSING = {"image_size": 224, "resize": "RGB_letterbox_no_center_crop", "padding": [114, 114, 114],
                 "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]},
                 "geometry": ["cx", "cy", "width", "height", "area", "log_box_aspect", "log_image_aspect", "sqrt_area"],
                 "class_input": False, "reference_object_input": False, "meal_total_input": False}


def valid_bbox(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in box)
            and box[0] < box[2] and box[1] < box[3])


def letterbox_tensor(image):
    if not isinstance(image, Image.Image) or min(image.size) <= 0:
        raise ValueError("An actual RGB image is required")
    image = image.convert("RGB")
    ratio = 224 / max(image.size)
    resized = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.BILINEAR)
    square = Image.new("RGB", (224, 224), (114, 114, 114))
    square.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
    return TF.normalize(TF.to_tensor(square), **PREPROCESSING["normalization"])


def instance_inputs(image, box):
    if not valid_bbox(box):
        raise ValueError("Instance mass needs one normalized, nonempty xyxy box")
    x0, y0, x1, y1 = box
    left, top = math.floor(x0 * image.width), math.floor(y0 * image.height)
    right, bottom = min(image.width, math.ceil(x1 * image.width)), min(image.height, math.ceil(y1 * image.height))
    if right - left < 4 or bottom - top < 4:
        raise ValueError("Visible food instance is smaller than four pixels")
    width, height = x1 - x0, y1 - y0
    area = width * height
    geometry = torch.tensor([(x0 + x1) / 2, (y0 + y1) / 2, width, height, area,
                             math.log(width * image.width / (height * image.height)),
                             math.log(image.width / image.height), math.sqrt(area)], dtype=torch.float32)
    return letterbox_tensor(image), letterbox_tensor(image.crop((left, top, right, bottom))), geometry


class ContextMassNetwork(nn.Module):
    def __init__(self, backbone_config, hidden=64):
        super().__init__()
        if hidden not in (64, 128):
            raise ValueError("Unreviewed context-mass head size")
        from transformers import ResNetConfig, ResNetModel
        self.backbone = ResNetModel(ResNetConfig.from_dict(backbone_config))
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(FEATURE_DIM, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer("feature_mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("feature_scale", torch.ones(FEATURE_DIM))
        self.register_buffer("target_mean", torch.tensor(0.))
        self.register_buffer("target_scale", torch.tensor(1.))

    def extract(self, whole, crops, geometry):
        images = torch.cat((whole, crops), dim=0)
        output = self.backbone(pixel_values=images).pooler_output.flatten(1)
        full_features, crop_features = output.chunk(2, dim=0)
        return torch.cat((full_features, crop_features, geometry), dim=1)

    def normalized_log_mass(self, features):
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
            raise ValueError("Full image, crop and geometry features must remain aligned")
        return self.head((features - self.feature_mean) / self.feature_scale).squeeze(1)

    def grams_from_features(self, features):
        return (self.normalized_log_mass(features) * self.target_scale + self.target_mean).exp()

    def forward(self, whole, crops, geometry):
        return self.grams_from_features(self.extract(whole, crops, geometry))


def load_checkpoint(path, device="cpu", *, require_validation_gate=True):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != "foodcal-context-instance-mass"
            or payload.get("version") != 2 or payload.get("trained") is not True
            or payload.get("architecture") != ARCHITECTURE or payload.get("preprocessing") != PREPROCESSING
            or payload.get("target_scope") != "food_instance"
            or payload.get("class_input") is not False or payload.get("test_used_for_selection") is not False):
        raise ValueError("Expected a genuinely trained class-independent per-instance mass checkpoint")
    if require_validation_gate and payload.get("validation_gate_passed") is not True:
        raise ValueError("Context mass did not pass its frozen validation gate; not deployed")
    model = ContextMassNetwork(payload["backbone_config"], payload["hidden"])
    model.load_state_dict(payload["state_dict"], strict=True)
    if (any(not torch.isfinite(tensor).all() for tensor in model.state_dict().values())
            or not (model.feature_scale > 0).all() or not model.target_scale > 0):
        raise ValueError("Invalid mass weights or train-only normalization")
    model.to(device).eval()
    return model, {key: value for key, value in payload.items() if key != "state_dict"}
