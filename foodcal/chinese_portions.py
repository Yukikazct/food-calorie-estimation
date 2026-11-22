"""Visual inputs for a single Chinese meal on a plate or in a bowl."""
import math

from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from .detection import FoodDetector, intersection_over_union

PLATE_PROMPTS = {"plate": "plate", "bowl": "bowl"}
DINO_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CLIP_SHA = "7b7b583c210c867410bc6bdb8a55fe14eec62999e0a9ea31ff222dc501f9cfbe"


class PlateLocator(FoodDetector):
    def _load(self):
        super()._load()
        self.processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 768}


def plate_box(image, detector):
    rows = detector.detect_with_summary(image, prompts=PLATE_PROMPTS)["regions"]
    candidates = []
    for row in rows:
        x1, y1, x2, y2 = box = row["bbox"]
        area = (x2-x1)*(y2-y1)
        if area >= .12 and x1 <= .60 and x2 >= .40 and y1 <= .60 and y2 >= .40:
            candidates.append((area, box))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    area, best = candidates[0]
    if any(size >= .35*area and intersection_over_union(best, other) < .25 for size, other in candidates[1:]):
        return None
    return best


def plate_image(image, box):
    """Mask outside the dishware ellipse to reduce peripheral scale and background cues."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    left, top, right, bottom = box
    crop = image.crop((math.floor(left*w), math.floor(top*h), math.ceil(right*w), math.ceil(bottom*h)))
    crop = crop.resize((224,224), Image.Resampling.BICUBIC)
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).ellipse((2,2,221,221), fill=255)
    return Image.composite(crop, Image.new("RGB", crop.size, (124,116,104)), mask)


def encoder_tokens(model, views, encoder):
    pixels = torch.stack([TF.to_tensor(im) for im in views]).to(next(model.parameters()).device)
    if encoder == "dino":
        pixels = TF.normalize(pixels, [.485,.456,.406], [.229,.224,.225])
        tokens = model(pixel_values=pixels).last_hidden_state
    elif encoder == "clip":
        pixels = TF.normalize(pixels, [.48145466,.4578275,.40821073], [.26862954,.26130258,.27577711])
        tokens = model.vision_model(pixel_values=pixels).last_hidden_state
        tokens = model.visual_projection(model.vision_model.post_layernorm(tokens))
    else:
        raise ValueError("Unknown plate image encoder")
    n, patches, width = tokens.shape
    side = math.isqrt(patches-1)
    grid = tokens[:,1:].transpose(1,2).reshape(n,width,side,side)
    pooled = F.interpolate(grid, size=(4,4), mode="bilinear", align_corners=False).flatten(2).transpose(1,2)
    return torch.cat((tokens[:,:1], pooled), dim=1)
