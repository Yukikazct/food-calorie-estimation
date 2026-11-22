"""Learned image-level ingredient-group mass totals, never dish/box weights.

The component head is fitted to measured Nutrition5k ingredient masses. Its
shares allocate one fixed, supervised whole-plate mass prediction. This is not
segmentation and shares are not probabilities that a food group is correct.
"""
import math
from pathlib import Path
import threading

from PIL import Image
import torch
from torch import nn

from .mass import load_mass_checkpoint, mass_transform
from .model import resolve_device
from .runtime import file_sha256

MODEL_ID = "foodcal-nutrition5k-ingredient-groups-v1"
ARCHITECTURE = "frozen_mobilenet_v3_small_measured_group_share_head"
TARGET_SCOPE = "ingredient_group_totals"
DEFAULT_TOTAL_CHECKPOINT = "models/food_mass/best.pt"


def validate_groups(groups):
    if (not isinstance(groups, list) or not 2 <= len(groups) <= 64
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str)
                   or not row["id"] or not isinstance(row.get("name_zh"), str)
                   or not row["name_zh"] for row in groups)):
        raise ValueError("食材分组目录无效")
    identifiers = [row["id"] for row in groups]
    if len(set(identifiers)) != len(identifiers) or "other" not in identifiers:
        raise ValueError("食材分组必须唯一并包含other残余组")
    return [{"id": row["id"], "name_zh": row["name_zh"]} for row in groups]


def share_head(group_count, hidden=0):
    if type(hidden) is not int or hidden not in (0, 64, 128):
        raise ValueError("不支持的食材份额回归头")
    return (nn.Linear(576, group_count) if hidden == 0 else
            nn.Sequential(nn.Linear(576, hidden), nn.ReLU(), nn.Linear(hidden, group_count)))


class ComponentNetwork(nn.Module):
    def __init__(self, total_model, group_count, hidden=0):
        super().__init__()
        self.total_model = total_model
        for parameter in self.total_model.parameters():
            parameter.requires_grad_(False)
        self.head = share_head(group_count, hidden)

    def shares_from_features(self, features):
        standardized = ((features - self.total_model.feature_mean)
                        / self.total_model.feature_scale)
        return self.head(standardized).softmax(-1)

    def decompose_features(self, features):
        total = self.total_model.grams_from_features(features)
        shares = self.shares_from_features(features)
        return total, shares

    def forward(self, images):
        # The expensive backbone runs once for both total and component heads.
        return self.decompose_features(self.total_model.extract(images))


def _finite_positive(value, allow_zero=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value >= 0 if allow_zero else value > 0))


def load_component_checkpoint(path, total_checkpoint=DEFAULT_TOTAL_CHECKPOINT,
                              device="cpu", *, require_improvement=True):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format") != "foodcal-component-mass"
            or payload.get("version") != 1 or payload.get("trained") is not True
            or payload.get("architecture") != ARCHITECTURE
            or payload.get("target_scope") != TARGET_SCOPE
            or payload.get("share_target") != "measured_group_mass_over_component_mass_sum"):
        raise ValueError("需要真实食材组克数监督训练的分解模型，不能使用逐道菜或随机初始化模型")
    groups = validate_groups(payload.get("food_groups"))
    threshold = payload.get("display_share_threshold")
    if type(threshold) not in (int, float) or not 0 < threshold < 1:
        raise ValueError("缺少验证集固定的食材份额展示阈值")
    for key in ("records_sha256", "taxonomy_sha256", "total_checkpoint_sha256", "features_sha256"):
        value = payload.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("食材分解模型缺少可核查数据或总重模型来源")
    validation = payload.get("validation", {})
    score = validation.get("group_l1_mae_grams")
    baseline = validation.get("train_mean_share_baseline_group_l1_mae_grams")
    if (type(validation.get("count")) is not int or validation["count"] < 1
            or not _finite_positive(score, allow_zero=True)
            or not _finite_positive(baseline, allow_zero=True)):
        raise ValueError("食材分解模型缺少有效的验证记录")
    if require_improvement and not score < baseline:
        raise ValueError("食材分解模型未优于训练平均份额基线，暂不提供网页预测")
    if payload.get("training", {}).get("test_used_for_selection") is not False:
        raise ValueError("食材分解模型必须仅按训练和验证选择")
    mean_shares = payload.get("train_mean_shares")
    if (not isinstance(mean_shares, list) or len(mean_shares) != len(groups)
            or any(not _finite_positive(value, allow_zero=True) for value in mean_shares)
            or not math.isclose(sum(mean_shares), 1., abs_tol=1e-5)):
        raise ValueError("食材分解模型缺少固定训练平均份额基线")
    expected_total = payload["total_checkpoint_sha256"]
    if file_sha256(total_checkpoint) != expected_total:
        raise ValueError("整餐总重模型与分解训练固定的权重不一致")
    total_model, _ = load_mass_checkpoint(total_checkpoint, "cpu")
    if file_sha256(total_checkpoint) != expected_total:
        raise ValueError("整餐总重权重在加载期间变化")
    model = ComponentNetwork(total_model, len(groups), payload.get("hidden"))
    model.head.load_state_dict(payload["head_state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.head.state_dict().values()):
        raise ValueError("食材分解模型包含无效参数")
    model.to(resolve_device(device)).eval()
    return model, {key: value for key, value in payload.items() if key != "head_state_dict"}


def rounded_allocation(total_grams, shares):
    """Conserve the displayed total exactly in tenths of a gram."""
    if (not _finite_positive(total_grams) or total_grams > 5000
            or not isinstance(shares, list) or not shares
            or any(not _finite_positive(value, allow_zero=True) for value in shares)
            or not math.isclose(sum(shares), 1., abs_tol=1e-5)):
        raise ValueError("食材重量分解数值无效")
    ticks = int(round(total_grams * 10))
    normalized = [value / sum(shares) for value in shares]
    raw = [ticks * value for value in normalized]
    counts = [math.floor(value) for value in raw]
    remaining = ticks - sum(counts)
    for index in sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))[:remaining]:
        counts[index] += 1
    return ticks, counts


class ComponentMassEstimator:
    def __init__(self, model_path="models/food_components/best.pt", device="cpu", *,
                 total_checkpoint=DEFAULT_TOTAL_CHECKPOINT):
        self.model_path, self.total_checkpoint = Path(model_path), Path(total_checkpoint)
        self.device = device
        self.model = None
        self.lock = threading.Lock()
        self._state, self.load_error, self._metadata = "unloaded", None, {}
        self.transform = mass_transform()

    @property
    def available(self):
        return self.model_path.is_file() and self.total_checkpoint.is_file()

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "target_scope": TARGET_SCOPE,
                "mass_source": "model_prediction", "training_dataset": "Nutrition5k",
                "input_scope": "whole_plate_overhead_RGB", "image_processing": "local_only",
                "per_dish_mass_available": False, "per_box_mass_available": False,
                "share_meaning": "predicted_fraction_of_total_mass_not_probability_of_correctness",
                "device": str(self.device), **self._metadata}

    def _load(self):
        if self.model is not None:
            return
        self._state, self.load_error = "loading", None
        try:
            if not self.available:
                raise RuntimeError("食材分组重量模型尚未训练完成")
            digest = file_sha256(self.model_path)
            model, metadata = load_component_checkpoint(self.model_path, self.total_checkpoint, self.device)
            if file_sha256(self.model_path) != digest:
                raise ValueError("食材分解权重在加载期间变化")
            self._metadata = {"checkpoint_sha256": digest,
                              "total_checkpoint_sha256": metadata["total_checkpoint_sha256"],
                              "food_groups": metadata["food_groups"], "validation": metadata["validation"],
                              "display_share_threshold": metadata["display_share_threshold"],
                              "records_sha256": metadata["records_sha256"],
                              "taxonomy_sha256": metadata["taxonomy_sha256"]}
        except Exception as exc:
            self.model = None
            self._state = "failed"
            self.load_error = "食材分组重量分析加载失败，不会按框面积或默认份量生成克数；可核查模型后重试。"
            raise RuntimeError(self.load_error) from exc
        self.model, self.device, self._state = model, next(model.parameters()).device, "ready"

    def estimate(self, image):
        if not isinstance(image, Image.Image) or min(image.size) <= 0 or image.width * image.height > 20_000_000:
            raise ValueError("食材分组重量分析需要不超过2000万像素的有效图片")
        with self.lock, torch.inference_mode():
            self._load()
            total, shares = self.model(self.transform(image).unsqueeze(0).to(self.device))
            total = float(total.cpu()[0])
            shares = shares.cpu()[0].tolist()
            ticks, counts = rounded_allocation(total, shares)
            threshold = self._metadata["display_share_threshold"]
            groups, residual = [], 0
            for group, share, count in zip(self._metadata["food_groups"], shares, counts):
                if group["id"] == "other" or share < threshold:
                    residual += count
                else:
                    groups.append({"id": group["id"], "name_zh": group["name_zh"],
                                   "grams_estimate": count / 10, "share": share})
            return {"target_scope": TARGET_SCOPE, "mass_source": "model_prediction",
                    "model_id": MODEL_ID, "learned_model_id": MODEL_ID,
                    "total_checkpoint_sha256": self._metadata["total_checkpoint_sha256"],
                    "checkpoint_sha256": self._metadata["checkpoint_sha256"],
                    "groups": groups, "total_grams_estimate": ticks / 10,
                    "residual_grams_estimate": residual / 10,
                    "display_share_threshold": threshold,
                    "validation_group_l1_mae_grams": self._metadata["validation"]["group_l1_mae_grams"],
                    "note": "按Nutrition5k实测配料克数训练，估计整图中同类食材的聚合重量，不是逐道菜或每个框的重量。份额表示预测质量占比，不是类别正确概率；未显示的小份额和其他食材归入残余。总量来自独立整餐模型，普通中餐实拍可能有较大域差异，不能替代称重。"}
