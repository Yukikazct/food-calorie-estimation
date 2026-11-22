"""Local FPB dish boxes and experimental per-box gram regression.

The released YOLOv12-S checkpoint has a custom mass channel between box and
class outputs. This adapter preserves that channel through filtering and NMS.
FPB has 138 Central Asian food classes; it is not a general Chinese dish model.

Adapted inference equations from IS2AI/Multitask-Food-Portion-Estimation,
commit 307a903d49ab073ed83f01c527981aafe5da59b3 (AGPL-3.0).
No source repository code is executed and no installed package is modified.
"""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

SOURCE_REPOSITORY = "https://github.com/IS2AI/Multitask-Food-Portion-Estimation"
SOURCE_REVISION = "307a903d49ab073ed83f01c527981aafe5da59b3"
CHECKPOINT_SHA256 = "35cde167ab11e4d62a5d87bcf69f88e937972cebaf1a85869b1874e9fbe0eb1c"
MEDIUM_CHECKPOINT_SHA256 = "994ffae97185dad05f8f746b05265640d29a475b37a9922b3f64e31fa67bd260"
NUM_CLASSES = 138
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = .25
NMS_IOU = .45
ARCHITECTURE = "fpb_yolov12s_640_v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FPBAttention(nn.Module):
    """Original FPB area attention, without optional CUDA/flash-attn imports."""

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = height * width
        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(batch * self.area, tokens // self.area, channels * 3)
            batch, tokens, _ = qkv.shape
        q, k, v = qkv.view(batch, tokens, self.num_heads, self.head_dim * 3).split(self.head_dim, dim=3)
        q, k, v = (value.permute(0, 2, 3, 1) for value in (q, k, v))
        attention = ((q.transpose(-2, -1) @ k) * (self.head_dim ** -.5)).softmax(dim=-1)
        output = (v @ attention.transpose(-2, -1)).permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)
        if self.area > 1:
            output = output.reshape(batch // self.area, tokens * self.area, channels)
            v = v.reshape(batch // self.area, tokens * self.area, channels)
            batch = batch // self.area
        output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        v = v.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return self.proj(output + self.pe(v))


class FPBDetect(nn.Module):
    """FPB head: [64 DFL box logits, raw mass in grams, 138 class logits]."""

    def __init__(self, nc=NUM_CLASSES, ch=(128, 256, 512)):
        super().__init__()
        from ultralytics.nn.modules import Conv, DFL
        self.nc, self.nl, self.reg_max = nc, len(ch), 16
        self.no = nc + 65
        self.stride = torch.tensor([8., 16., 32.])
        c2, c3 = max(16, ch[0] // 4, 65), max(ch[0], min(nc, 100))
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(c, c2, 3), Conv(c2, c2, 3),
                                             nn.Conv2d(c2, 65, 1)) for c in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(c, c3, 3), Conv(c3, c3, 3),
                                             nn.Conv2d(c3, nc, 1)) for c in ch)
        self.dfl = DFL(16)

    def forward(self, features):
        from ultralytics.utils.tal import dist2bbox, make_anchors
        raw = [torch.cat((self.cv2[i](x), self.cv3[i](x)), 1) for i, x in enumerate(features)]
        batch = raw[0].shape[0]
        combined = torch.cat([x.view(batch, self.no, -1) for x in raw], 2)
        boxes, grams, classes = combined.split((64, 1, self.nc), 1)
        anchors, strides = (x.transpose(0, 1) for x in make_anchors(raw, self.stride.to(raw[0].device), .5))
        xywh = dist2bbox(self.dfl(boxes), anchors.unsqueeze(0), xywh=True, dim=1) * strides
        # The gram output is linear, never sigmoid-scaled or multiplied by stride.
        return torch.cat((xywh, grams, classes.sigmoid()), 1)


class FPBGraph(nn.Module):
    """Minimal inference graph; bypasses changing Ultralytics prediction APIs."""

    def forward(self, tensor):
        outputs = []
        for layer in self.model:
            source = layer.f
            if source != -1:
                tensor = (outputs[source] if isinstance(source, int)
                          else [tensor if index == -1 else outputs[index] for index in source])
            tensor = layer(tensor)
            outputs.append(tensor)
        return tensor


def build_fpb_graph():
    """Fixed reviewed YOLOv12-S graph, with no eval or remote custom code."""
    from ultralytics.nn.modules.block import AAttn, A2C2f, C3k2
    from ultralytics.nn.modules.conv import Concat, Conv
    layers = [
        Conv(3, 32, 3, 2), Conv(32, 64, 3, 2), C3k2(64, 128, n=1, c3k=False, e=.25),
        Conv(128, 128, 3, 2), C3k2(128, 256, n=1, c3k=False, e=.25), Conv(256, 256, 3, 2),
        A2C2f(256, 256, n=2, a2=True, area=4), Conv(256, 512, 3, 2),
        A2C2f(512, 512, n=2, a2=True, area=1), nn.Upsample(scale_factor=2, mode="nearest"),
        Concat(1), A2C2f(768, 256, n=1, a2=False, area=-1),
        nn.Upsample(scale_factor=2, mode="nearest"), Concat(1), A2C2f(512, 128, n=1, a2=False, area=-1),
        Conv(128, 128, 3, 2), Concat(1), A2C2f(384, 256, n=1, a2=False, area=-1),
        Conv(256, 256, 3, 2), Concat(1), C3k2(768, 512, n=1, c3k=True), FPBDetect(),
    ]
    routes = [-1] * 22
    for index, source in {10: [-1, 6], 13: [-1, 4], 16: [-1, 11], 19: [-1, 8], 21: [14, 17, 20]}.items():
        routes[index] = source
    for layer, source in zip(layers, routes):
        layer.f = source
    model = FPBGraph()
    model.model = nn.Sequential(*layers)
    # Keep the original CPU/MPS attention equation instead of relying on
    # evolving package behavior. Only this model's local modules are replaced.
    for parent in list(model.modules()):
        for name, module in list(parent.named_children()):
            if isinstance(module, AAttn):
                replacement = FPBAttention()
                for key in ("area", "num_heads", "head_dim", "qkv", "pe", "proj"):
                    setattr(replacement, key, getattr(module, key))
                # FPB's Conv signature inserted a bias argument before padding;
                # its positional pe(..., 7, 1, 3) therefore trained a bias.
                # Preserve those eight tensors rather than dropping them.
                replacement.pe.conv.bias = nn.Parameter(torch.zeros(replacement.pe.conv.out_channels))
                setattr(parent, name, replacement)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps, module.momentum = .001, .03
        elif isinstance(module, nn.SiLU):
            module.inplace = True
    return model.eval()


def reviewed_checkpoint_globals():
    """Explicit fixed allowlist, never populated from arbitrary pickle strings."""
    from ultralytics.nn.modules.block import ABlock, A2C2f, Bottleneck, C3k, C3k2, DFL
    from ultralytics.nn.modules.conv import Concat, Conv
    classes = [nn.Upsample, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.SiLU,
               nn.BatchNorm2d, nn.Identity, ABlock, A2C2f, Bottleneck, C3k, C3k2,
               Concat, Conv, DFL]
    mapping = {f"{item.__module__}.{item.__name__}": item for item in classes}
    mapping.update({"ultralytics.nn.tasks.DetectionModel": FPBGraph,
                    "ultralytics.nn.modules.head.Detect": FPBDetect,
                    "ultralytics.nn.modules.block.AAttn": FPBAttention})
    return mapping


def load_reviewed_source_checkpoint(path, *, variant="S"):
    """Conversion only: exact SHA and reviewed names, weights_only=True always."""
    path = Path(path)
    digests = {"S": CHECKPOINT_SHA256, "M": MEDIUM_CHECKPOINT_SHA256}
    if variant not in digests or sha256_file(path) != digests[variant]:
        raise ValueError("FPB checkpoint SHA-256 与选定的已核查权重不一致")
    allowed = reviewed_checkpoint_globals()
    actual = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    unexpected = actual - set(allowed)
    if unexpected:
        raise ValueError(f"FPB checkpoint 包含未审核的对象类型：{sorted(unexpected)}")
    with torch.serialization.safe_globals([(cls, name) for name, cls in allowed.items()]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = checkpoint.get("ema") or checkpoint.get("model")
    if not isinstance(model, FPBGraph) or not isinstance(model.model[-1], FPBDetect):
        raise ValueError("FPB checkpoint 模型结构无效")
    head = model.model[-1]
    if head.nc != NUM_CLASSES or head.no != 203 or any(branch[-1].out_channels != 65 for branch in head.cv2):
        raise ValueError("FPB checkpoint 未包含预期的独立克数回归通道")
    return model.float().eval(), checkpoint


def preprocess(image, image_size=IMAGE_SIZE):
    """RGB square letterbox and exact geometry needed to undo it."""
    import cv2
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("图片尺寸无效")
    ratio = min(image_size / width, image_size / height)
    resized_width, resized_height = round(width * ratio), round(height * ratio)
    left = round((image_size - resized_width) / 2 - .1)
    top = round((image_size - resized_height) / 2 - .1)
    padded = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    padded[top:top + resized_height, left:left + resized_width] = cv2.resize(
        np.asarray(image), (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).float().unsqueeze(0) / 255.
    return tensor, {"image_size": image_size, "width": width, "height": height,
                    "ratio": ratio, "left": left, "top": top}


def postprocess(prediction, names, geometry, *, confidence=CONFIDENCE_THRESHOLD,
                nms_iou=NMS_IOU, max_regions=300):
    """Keep one index through NMS for box, class, score, and raw grams."""
    from torchvision.ops import batched_nms
    if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[1] != 5 + len(names):
        raise ValueError("FPB输出维度与质量通道/类别表不匹配")
    rows = prediction[0].detach().float().cpu().T
    score, label = rows[:, 5:].max(dim=1)
    keep = (score >= confidence) & torch.isfinite(rows[:, :4]).all(dim=1)
    keep &= torch.isfinite(score) & (score <= 1) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    indices = torch.where(keep)[0]
    if not len(indices):
        return []
    xywh = rows[indices, :4]
    boxes = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1)
    chosen = batched_nms(boxes, score[indices], label[indices], nms_iou)[:max_regions]
    width, height = geometry["width"], geometry["height"]
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - geometry["left"]) / geometry["ratio"]
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - geometry["top"]) / geometry["ratio"]
    boxes[:, (0, 2)] = boxes[:, (0, 2)].clamp(0, width)
    boxes[:, (1, 3)] = boxes[:, (1, 3)].clamp(0, height)
    results = []
    for local_index in chosen.tolist():
        anchor_index = int(indices[local_index])
        box = boxes[local_index].tolist()
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        class_id = int(label[anchor_index])
        mass = float(rows[anchor_index, 4])
        valid_mass = bool(np.isfinite(mass) and mass > 0)
        results.append({"id": f"fpb{len(results) + 1}",
                        "bbox": [box[0] / width, box[1] / height, box[2] / width, box[3] / height],
                        "bbox_xyxy": box, "source_class": names[class_id], "source_class_id": class_id,
                        "score": float(score[anchor_index]), "grams_estimate": mass if valid_mass else None,
                        "mass_valid": valid_mass, "anchor_index": anchor_index})
    return results


class FPBFoodWeightEstimator:
    """Load only the converted tensor artifact; never load external pickle at runtime."""

    def __init__(self, model_dir="models/fpb-food-weight", device="cpu"):
        self.model_dir = Path(model_dir)
        self.device = str(device)
        self.model = None
        self.names = None
        self.lock = threading.Lock()
        self._state = "unloaded"
        self.load_error = None

    @property
    def available(self):
        return all((self.model_dir / name).is_file() for name in
                   ("model.safetensors", "config.json", "provenance.json"))

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def metadata(self):
        return {"architecture": ARCHITECTURE, "source": SOURCE_REPOSITORY, "revision": SOURCE_REVISION,
                "checkpoint_sha256": CHECKPOINT_SHA256, "device": self.device, "image_size": IMAGE_SIZE,
                "class_count": NUM_CLASSES, "score_threshold": CONFIDENCE_THRESHOLD, "nms_iou": NMS_IOU,
                "mass_unit": "grams", "mass_source": "external_FPB_regression_head",
                "scope": "FPB 138 classes, predominantly Central Asian dishes; Chinese dish generalization unvalidated",
                "mass_is_measured": False, "project_training": False, "local_only": True,
                "code_license": "AGPL-3.0", "dataset_license": "CC-BY-NC-4.0"}

    def _load(self):
        if self.model is not None:
            return
        if not self.available:
            raise RuntimeError("FPB逐项份量模型尚未准备好")
        self._state = "loading"
        try:
            from safetensors.torch import load_file
            config = json.loads((self.model_dir / "config.json").read_text())
            provenance = json.loads((self.model_dir / "provenance.json").read_text())
            if sha256_file(self.model_dir / "config.json") != provenance.get("config_sha256"):
                raise ValueError("FPB类别与输入配置校验失败")
            if config.get("architecture") != ARCHITECTURE or config.get("image_size") != IMAGE_SIZE:
                raise ValueError("FPB固定推理结构不匹配")
            if provenance.get("source_checkpoint_sha256") != CHECKPOINT_SHA256:
                raise ValueError("FPB来源权重不匹配")
            names = {int(key): value for key, value in config["id2label"].items()}
            if (set(names) != set(range(NUM_CLASSES))
                    or any(not isinstance(value, str) or not value or len(value) > 100 for value in names.values())):
                raise ValueError("FPB类别表无效")
            weights = self.model_dir / "model.safetensors"
            if sha256_file(weights) != provenance.get("safetensors_sha256"):
                raise ValueError("FPB推理权重校验失败")
            model = build_fpb_graph()
            model.load_state_dict(load_file(str(weights)), strict=True)
            model = model.to(self.device).eval()
            self.model, self.names = model, names
            self._state, self.load_error = "ready", None
        except Exception as exc:
            self._state = "failed"
            self.load_error = "FPB逐项份量模型加载失败；请检查已转换权重与依赖"
            raise RuntimeError(self.load_error) from exc

    def predict(self, image, *, max_regions=12):
        if not isinstance(image, Image.Image):
            raise ValueError("FPB推理需要已解码的PIL图片")
        if type(max_regions) is not int or not 1 <= max_regions <= 300:
            raise ValueError("FPB候选数量上限必须为1至300")
        with self.lock, torch.inference_mode():
            self._load()
            tensor, geometry = preprocess(image)
            prediction = self.model(tensor.to(self.device))
            regions = postprocess(prediction, self.names, geometry)
            count = len(regions)
            regions = regions[:max_regions]
            return {"regions": regions, "metadata": self.metadata,
                    "selection": {"candidate_count": count, "returned_count": len(regions),
                                  "truncated": count > len(regions)},
                    "warnings": ["份量为FPB模型推测值，不是称重；类别或拍摄条件不同可能产生较大误差。",
                                 "模型仅覆盖FPB的138类，未识别或被遮挡的食物不会自动计入。"],
                    "note": "请核对每个区域的食物与克数，按实际称重修正后再用于营养估算。"}
