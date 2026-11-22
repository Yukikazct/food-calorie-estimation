"""Image-based Chinese dish candidates for menu lookup, including regional snacks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .chinese_portions import CLIP_SHA
from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
MENU = ROOT / "data/regional_dishes.json"
CLIP = ROOT / "models/chinese-clip-vit-base-patch16"
TAIWAN = ROOT / "models/taiwan-food-101"
GRAPH = "7a3c5bb3139353964cff06e3e1dfc8a3c4c1a1bc78f440f3aeb57c950ae41691"
LABEL_SHA = "7a141d9931fdaabb84427aa276d49e137ac59c8ffd04d6e084ebe37cd25bd8eb"
TEXT_TEMPLATES = ("一张{}的照片。", "这道菜是{}。", "中餐，{}。")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RegionalScorer:
    def __init__(self, device, *, specialist=True):
        from transformers import BertTokenizerFast, ChineseCLIPModel
        from .model import resolve_device
        self.dishes = read(MENU)
        if file_sha256(CLIP/"pytorch_model.bin") != CLIP_SHA:
            raise ValueError("中餐图文模型权重校验失败")
        self.model = ChineseCLIPModel.from_pretrained(CLIP,local_files_only=True).eval().to(resolve_device(device))
        self.device = next(self.model.parameters()).device
        self.tokenizer = BertTokenizerFast(vocab_file=str(CLIP/"vocab.txt"))
        self.text = self.text_vectors()
        self.net = None
        if specialist:
            import cv2
            if file_sha256(TAIWAN/"inference.pb") != GRAPH or file_sha256(TAIWAN/"labels.json") != LABEL_SHA:
                raise ValueError("地方小吃识别模型权重或菜名顺序校验失败")
            self.net = cv2.dnn.readNetFromTensorflow(str(TAIWAN/"inference.pb"))
            labels = {v:int(k) for k,v in read(TAIWAN/"labels.json").items()}
            self.columns = [[labels[name] for name in row.get("model",())] for row in self.dishes]

    @torch.inference_mode()
    def text_vectors(self):
        features=[]
        for template in TEXT_TEMPLATES:
            labels=[template.format(r.get("description",r["name"])) for r in self.dishes]
            inputs=self.tokenizer(labels,return_tensors="pt",padding=True).to(self.device)
            tokens=self.model.text_model(**inputs).last_hidden_state
            features.append(F.normalize(self.model.text_projection(tokens[:,0]),dim=-1))
        return F.normalize(torch.stack(features).mean(0),dim=-1)

    @torch.inference_mode()
    def scores(self,image):
        from torchvision.transforms import functional as vision
        image=ImageOps.exif_transpose(image).convert("RGB")
        crop=image.resize((224,224),Image.Resampling.BICUBIC)
        pixels=vision.normalize(vision.to_tensor(crop),[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
        outputs=self.model.vision_model(pixel_values=pixels.unsqueeze(0).to(self.device))
        vec=F.normalize(self.model.visual_projection(outputs.pooler_output),dim=-1)
        clip=(100 * vec @ self.text.T).float().cpu().numpy()[0]
        probabilities=np.zeros(len(self.dishes),dtype=np.float32)
        if self.net is not None:
            rgb=np.asarray(image.resize((299,299),Image.Resampling.BILINEAR),dtype=np.float32)/255
            self.net.setInput(rgb.transpose(2,0,1)[None])
            original=self.net.forward().reshape(-1)
            if original.shape!=(202,) or not np.isfinite(original).all() or not np.isclose(original.sum(),1,atol=1e-4):
                raise RuntimeError("地方菜模型输出无效")
            for j,columns in enumerate(self.columns):
                if columns:
                    probabilities[j]=original[columns].sum()
        if not np.isfinite(clip).all():
            raise RuntimeError("中餐图文模型输出无效")
        return clip,probabilities


def rank(clip, probabilities, strength):
    combined=np.asarray(clip)+strength*np.log1p(10*np.asarray(probabilities))
    order=np.argsort(-combined,kind="stable")
    return order[:3].tolist(),float(combined[order[0]]-combined[order[1]])
