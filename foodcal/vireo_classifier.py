"""The deployed VIREO Food-172 single-dish classifier."""
import hashlib
import json
from pathlib import Path
import threading

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .context_mass import letterbox_tensor
from .model import resolve_device
from .runtime import file_sha256


ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = ROOT / "models/dinov2-base"
HEAD_FILE = ROOT / "models/vireofood172/head.safetensors"
LABELS_FILE = Path(__file__).with_name("vireo_labels.json")
HEAD_SHA256 = "00e93cfae7b610b1679f2f7bc7d8d93554f9cf215d69df33ae532db10dae3d3a"
ENCODER_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
CONFIG_SHA256 = "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70"
CLASS_ORDER_SHA256 = "d9dfbfbe4fa3028f827342e7fc5e7336b9fb722cb523d5b03be406c631ac03ad"


class VireoFoodClassifier:
    head_digest = HEAD_SHA256
    output_count = 172
    model_id = "vireofood172-dinov2-base"
    mps_autocast = False

    def __init__(self, device="cpu", *, head_file=HEAD_FILE, encoder_dir=ENCODER_DIR):
        self.device = device
        self.head_file = Path(head_file)
        self.encoder_dir = Path(encoder_dir)
        self.encoder = self.head = None
        self._state = "unloaded"
        self.load_error = None
        self.lock = threading.Lock()
        labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
        self.labels = [labels[str(i)] for i in range(1, 173)]
        order = "\n".join(row["name_en"] for row in self.labels)
        if len(labels) != 172 or hashlib.sha256(order.encode()).hexdigest() != CLASS_ORDER_SHA256:
            raise ValueError("VIREO 菜品顺序与训练时的标签不一致。")

    @property
    def available(self):
        return all(path.is_file() for path in (self.head_file, self.encoder_dir / "config.json",
                                                self.encoder_dir / "model.safetensors"))

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def classes(self):
        return [{"id": f"vireo_{i:03d}", "name": row["name_zh"], "name_en": row["name_en"],
                 "legacy_class": row["legacy_class"], "nutrition_ready": False}
                for i, row in enumerate(self.labels, start=1)]

    @property
    def metadata(self):
        return {"model_id": self.model_id, "class_count": len(self.labels),
                "device": str(self.device), "weights_sha256": self.head_digest, "encoder_sha256": ENCODER_SHA256,
                "training_dataset": "VIREO Food-172", "project_training": True,
                "image_processing": "local_only", "architecture": "Frozen DINOv2-Base with a linear classifier",
                "score_meaning": "closed-set softmax score, not probability of correctness"}

    def _load(self):
        from safetensors.torch import load_file
        from transformers import AutoModel

        if self.encoder is not None:
            return
        self._state = "loading"
        if (file_sha256(self.head_file) != self.head_digest
                or file_sha256(self.encoder_dir / "config.json") != CONFIG_SHA256
                or file_sha256(self.encoder_dir / "model.safetensors") != ENCODER_SHA256):
            raise ValueError("VIREO 分类头或骨干与通过测试的权重不一致。")
        device = resolve_device(self.device)
        encoder = AutoModel.from_pretrained(self.encoder_dir, local_files_only=True, use_safetensors=True)
        head = torch.nn.Linear(encoder.config.hidden_size, self.output_count)
        head.load_state_dict(load_file(str(self.head_file)))
        self.encoder, self.head = encoder.to(device).eval(), head.to(device).eval()
        self.device, self._state, self.load_error = device, "ready", None

    @torch.inference_mode()
    def _logits(self, images):
        if not isinstance(images, list) or len(images) > 12 or any(not isinstance(im, Image.Image) for im in images):
            raise ValueError("中餐识别每次支持最多12张图片。")
        if not images:
            return torch.empty((0, self.output_count))
        with self.lock:
            try:
                self._load()
                pixels = torch.stack([letterbox_tensor(ImageOps.exif_transpose(im).convert("RGB"))
                                      for im in images]).to(self.device)
                use_amp = self.device.type == "cuda" or (self.device.type == "mps" and self.mps_autocast)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                    tokens = self.encoder(pixel_values=pixels).last_hidden_state
                # The training cache stored normalized CLS vectors at float16 precision.
                features = F.normalize(tokens[:, 0].float(), dim=1).half().float()
                logits = self.head(features)
                if not torch.isfinite(logits).all():
                    raise ValueError("VIREO 分类头返回无效分数。")
                return logits
            except Exception as exc:
                self.encoder = self.head = None
                self._state = "failed"
                self.load_error = f"{self.output_count} 类菜品识别失败，请检查本机模型文件和运行设备。"
                raise RuntimeError(self.load_error) from exc

    def predict(self, images):
        scores, indices = self._logits(images)[:, :172].softmax(dim=-1).topk(3)
        return [[{"class_name": f"vireo_{idx + 1:03d}", "name_zh": self.labels[idx]["name_zh"],
                  "legacy_class": self.labels[idx]["legacy_class"], "probability": score}
                 for idx, score in zip(ids, values, strict=True)]
                for ids, values in zip(indices.tolist(), scores.tolist(), strict=True)]
