"""Verified reference-photo votes and open-set rejection for regional dishes."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as vision

from .regional import CLIP, GRAPH, LABEL_SHA, MENU, RegionalScorer, read
from .runtime import file_sha256

CONFIG = MENU.parents[1] / "models/regional-menu-v2/config.json"
GALLERY_WEIGHT = .45
CONTROL_GAP = 4.
TAIWAN_WEIGHT = 3.


class RegionalGallery:
    def __init__(self, path, baseline_path):
        path = Path(path)
        config = read(path)
        if (config["version"] != 2 or config["menu_sha256"] != file_sha256(MENU)
                or config["baseline_sha256"] != file_sha256(baseline_path)
                or config["implementation_sha256"] != file_sha256(__file__)
                or config["architecture_sha256"] != file_sha256(Path(__file__).with_name("regional.py"))
                or config["vocab_sha256"] != file_sha256(CLIP / "vocab.txt")
                or config["graph_sha256"] != GRAPH or config["labels_sha256"] != LABEL_SHA
                or not config["validation"]["gate"] or not config["passed"]
                or config["weight"] != GALLERY_WEIGHT or config["control_gap"] != CONTROL_GAP):
            raise ValueError("地方菜参考图模型与校验记录不一致")
        model_path = path.with_name("gallery.npz")
        if file_sha256(model_path) != config["gallery_sha256"]:
            raise ValueError("地方菜参考图向量校验失败")
        self.names = len(read(MENU))
        self.info = config["validation"]
        numbers = ("dishes", "photos", "suggested", "correct_suggestions", "in_menu", "controls")
        if any(type(self.info[n]) is not int or self.info[n] <= 0 for n in numbers):
            raise ValueError("地方菜参考图验证计数无效")
        with np.load(model_path, allow_pickle=False) as model:
            self.embeddings = model["embeddings"]
            labels = model["labels"]
            authors = model["authors"]
            self.controls = model["controls"]
        n = len(self.embeddings)
        if (self.embeddings.shape != (n, 512) or not 2 <= n <= 2048
                or labels.shape != (n,) or labels.dtype.kind not in "iu"
                or not ((0 <= labels) & (labels < self.names)).all()
                or authors.shape != (n,) or authors.dtype.kind not in "iu"
                or self.controls.ndim != 2 or self.controls.shape[1] != 512 or not 2 <= len(self.controls) <= 128):
            raise ValueError("地方菜参考图向量形状无效")
        for array in (self.embeddings, self.controls):
            if (array.dtype != np.float32 or not np.isfinite(array).all()
                    or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4)):
                raise ValueError("地方菜参考图向量格式无效")
        self.by_dish = {}
        for label in sorted(set(labels)):
            groups = [np.flatnonzero((labels == label) & (authors == author))
                      for author in sorted(set(authors[labels == label]))]
            if len(groups) >= 2:
                self.by_dish[label] = groups
        if len(self.by_dish) < 2:
            raise ValueError("不同拍摄者的地方菜参考图数量不足")

    def scores(self, embedding):
        """Aggregate nearest reference images from distinct photographers."""
        affinity = (embedding @ self.embeddings.T)[0]
        scores = np.full(self.names, np.nan)
        for label, groups in self.by_dish.items():
            best_by_author = [affinity[group].max() for group in groups]
            nearest = np.sort(best_by_author)[-3:]
            scores[label] = .35 * nearest.mean() + .65 * nearest[-1]
        return np.clip(np.nan_to_num(scores - np.nanmedian(scores)), -.12, .18) * 100


class RegionalGalleryScorer(RegionalScorer):
    def __init__(self, device, gallery):
        super().__init__(device)
        self.gallery = gallery
        self.control_text = torch.from_numpy(gallery.controls).to(self.device)

    @torch.inference_mode()
    def select(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        crop = image.resize((224, 224), Image.Resampling.BICUBIC)
        pixels = vision.normalize(vision.to_tensor(crop), [.48145466, .4578275, .40821073],
                                  [.26862954, .26130258, .27577711])
        outputs = self.model.vision_model(pixel_values=pixels.unsqueeze(0).to(self.device))
        embedding = F.normalize(self.model.visual_projection(outputs.pooler_output), dim=-1)
        clip = (100 * (embedding @ self.text.T)).float().cpu().numpy()[0]
        control = float((100 * (embedding @ self.control_text.T)).max().item())
        rgb = np.asarray(image.resize((299, 299), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        self.net.setInput(rgb.transpose(2, 0, 1)[None])
        probabilities = self.net.forward().reshape(-1)
        if (probabilities.shape != (202,) or not np.isfinite(probabilities).all()
                or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
            raise RuntimeError("地方菜模型输出无效")
        specialist = np.asarray([probabilities[columns].sum() for columns in self.columns], dtype=np.float32)
        fused = clip + TAIWAN_WEIGHT * np.log1p(10 * specialist)
        fused = fused + GALLERY_WEIGHT * self.gallery.scores(embedding.float().cpu().numpy())
        if not np.isfinite(fused).all() or not math.isfinite(control):
            raise RuntimeError("地方菜模型评分无效")
        order = np.argsort(-fused, kind="stable")[:3]
        return order.tolist() if fused[order[0]] - control >= CONTROL_GAP else []
