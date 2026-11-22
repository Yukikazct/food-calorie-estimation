"""Research regression for a supplied ECUSTFD food ROI and known class.

This is not detection, Chinese-dish mass estimation, or a web deployment.
Only cropped RGB pixels and a supplied class one-hot enter the regressor.
"""
import math
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from .model import NORMALIZATION, resolve_device, validate_classes

ARCHITECTURE = "frozen_imagenet_mobilenet_v3_small_crop_and_known_class_log_mass"
TARGET_SCOPE = "given_food_roi_and_class"
PREPROCESSING = {"input_size": 224, "resize": "entire_crop_square_bilinear",
                 "normalization": NORMALIZATION, "bbox": "0_based_half_open_xyxy",
                 "orientation": "source_decoded_pixel_coordinates_no_exif_rotation",
                 "numeric_bbox_features": False, "coin_features": False,
                 "whole_image_features": False}


def crop_portion(image, bbox):
    if not isinstance(image, Image.Image) or min(image.size) < 1:
        raise ValueError("An actual food image is required")
    if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
            or any(type(value) is not int for value in bbox)):
        raise ValueError("ROI must contain four integer source-pixel coordinates")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError("ROI must be nonempty and inside the source image")
    return image.crop(tuple(bbox)).convert("RGB")


def portion_transform():
    return transforms.Compose([transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(**NORMALIZATION)])


def regression_head(input_features, hidden):
    if type(hidden) is not int or hidden not in (0, 64, 128):
        raise ValueError("Unsupported portion regression head")
    return (nn.Linear(input_features, 1) if hidden == 0 else
            nn.Sequential(nn.Linear(input_features, hidden), nn.ReLU(), nn.Linear(hidden, 1)))


class PortionMassNetwork(nn.Module):
    def __init__(self, class_names, hidden=0, pretrained_weights=None):
        super().__init__()
        self.class_names = validate_classes(class_names)
        backbone = mobilenet_v3_small(weights=None)
        if pretrained_weights is not None:
            backbone.load_state_dict(torch.load(pretrained_weights, map_location="cpu", weights_only=True), strict=True)
        self.features, self.pool = backbone.features, backbone.avgpool
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)
        self.head = regression_head(576 + len(self.class_names), hidden)
        self.register_buffer("feature_mean", torch.zeros(576))
        self.register_buffer("feature_scale", torch.ones(576))
        self.register_buffer("target_mean", torch.tensor(0.))
        self.register_buffer("target_scale", torch.tensor(1.))

    def extract(self, cropped_images):
        return self.pool(self.features(cropped_images)).flatten(1)

    def head_inputs(self, features, class_indices):
        if (features.ndim != 2 or features.shape[1] != 576
                or class_indices.ndim != 1 or len(features) != len(class_indices)
                or class_indices.dtype != torch.int64
                or (class_indices < 0).any() or (class_indices >= len(self.class_names)).any()):
            raise ValueError("Features require one valid supplied class per ROI")
        standardized = (features - self.feature_mean) / self.feature_scale
        known_class = nn.functional.one_hot(class_indices, len(self.class_names)).to(features.dtype)
        return torch.cat((standardized, known_class), dim=1)

    def grams_from_features(self, features, class_indices):
        normalized = self.head(self.head_inputs(features, class_indices)).squeeze(-1)
        return torch.exp((normalized * self.target_scale + self.target_mean).clamp(0., math.log(5000.)))

    def forward(self, cropped_images, class_indices):
        return self.grams_from_features(self.extract(cropped_images), class_indices)


def load_portion_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != "foodcal-portion-mass-research"
            or payload.get("version") != 1 or payload.get("trained") is not True
            or payload.get("architecture") != ARCHITECTURE
            or payload.get("target_scope") != TARGET_SCOPE
            or payload.get("usage_status") != "research_only_not_deployed"
            or payload.get("preprocessing") != PREPROCESSING
            or payload.get("target_transform") != "train_standardized_log_measured_grams"
            or payload.get("training", {}).get("test_used_for_selection") is not False):
        raise ValueError("Expected a supervised given-ROI/class research checkpoint")
    for key in ("manifest_sha256", "pretrained_sha256", "protocol_sha256"):
        value = payload.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing frozen portion training source")
    validation = payload.get("validation", {})
    mae = validation.get("mae_grams")
    if (type(mae) not in (int, float) or not 0 <= mae <= 5000
            or type(validation.get("count")) is not int or validation["count"] <= 0):
        raise ValueError("Invalid portion validation evidence")
    model = PortionMassNetwork(payload.get("class_names"), payload.get("hidden"))
    model.load_state_dict(payload["state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite portion model state")
    if not (model.feature_scale > 0).all() or not model.target_scale > 0:
        raise ValueError("Invalid train-only normalization")
    model.to(resolve_device(device)).eval()
    return model, {key: value for key, value in payload.items() if key != "state_dict"}
