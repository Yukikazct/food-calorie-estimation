"""Relative food-height descriptors for a localised plate; units are learned from weighed meals."""
from pathlib import Path

import numpy as np
import torch

from .runtime import file_sha256

DEPTH_DIR = Path(__file__).resolve().parents[1] / "models/depth-anything-v2-small"
DEPTH_SHA = "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"


def height_features(depth, box, size):
    """Estimate a tilted dishware plane from the rim and describe its signed residuals."""
    depth = np.asarray(depth, dtype=np.float64)
    h, w = depth.shape
    yy, xx = np.meshgrid(np.linspace(-1,1,h), np.linspace(-1,1,w), indexing="ij")
    radius = xx**2 + yy**2
    inside = radius < .84**2
    rim = (radius > .84**2) & (radius < .95**2)
    design = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    fit = rim.copy()
    for _ in range(3):
        plane = np.linalg.lstsq(design[fit], depth[fit], rcond=None)[0]
        residual = depth - design @ plane
        distance = np.abs(residual[rim])
        fit = rim & (np.abs(residual) <= np.quantile(distance, .65))
    absolute = residual[inside]
    span = max(np.quantile(depth[radius < .95**2], .95) - np.quantile(depth[radius < .95**2], .05), 1e-4)
    scaled = np.clip(residual / span, -4., 4.)
    x1,y1,x2,y2 = box
    width,height = size
    values = [np.log((x2-x1)*width/((y2-y1)*height)), (x2-x1)*(y2-y1), span,
              plane[0]/span, plane[1]/span, np.median(depth[rim]), np.mean(absolute)]
    edges = np.linspace(-1,1,5)
    cells = [inside]
    for top, bottom in zip(edges[:-1],edges[1:]):
        for left, right in zip(edges[:-1],edges[1:]):
            cells.append(inside & (xx>=left) & (xx<right) & (yy>=top) & (yy<bottom))
    for mask in cells:
        patch = scaled[mask]
        values.extend([np.mean(patch), np.std(patch), np.quantile(patch,.8), np.mean(patch>.15)])
    features = np.asarray(values, dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite relative-depth descriptors")
    return features


class PlateDepth:
    def __init__(self, device):
        from transformers import DPTImageProcessor, DepthAnythingForDepthEstimation
        if file_sha256(DEPTH_DIR / "model.safetensors") != DEPTH_SHA:
            raise RuntimeError("单盘相对深度权重校验失败")
        self.processor = DPTImageProcessor.from_pretrained(DEPTH_DIR, local_files_only=True)
        self.model = DepthAnythingForDepthEstimation.from_pretrained(DEPTH_DIR,local_files_only=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def extract(self, images, boxes, sizes):
        inputs = self.processor(images=images, return_tensors="pt")
        depth = self.model(pixel_values=inputs.pixel_values.to(self.device)).predicted_depth
        reduced = torch.nn.functional.interpolate(depth.unsqueeze(1), size=(64,64), mode="bilinear", align_corners=False)
        return [height_features(d,box,size) for d,box,size in zip(reduced[:,0].cpu().numpy(),boxes,sizes,strict=True)]
