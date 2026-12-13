"""DFood-TJ Base crop ensemble shared by local fitting and web inference."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dfood_set import RegionBags, SetDishHead


SEEDS = (26112615, 26112616, 26112617)
THRESHOLD = .45  # Frozen course Base/Small recipe; no tuning on local examples.
WIDTH = 768


def base_head(kind, classes):
    """Use the same layer replacement and initialization order as the CUDA study."""
    model = RegionBags(classes) if kind == "region" else SetDishHead(classes, 4)
    for name, layer in list(model.named_children()):
        if isinstance(layer, nn.Linear) and layer.in_features == 384:
            setattr(model, name, nn.Linear(WIDTH, layer.out_features))
    if kind == "set":
        model.hidden_queries = nn.Parameter(torch.randn(4, WIDTH) * .02)
    return model


@torch.no_grad()
def encode_crops(encoder, pixels):
    """Keep the CLS token and pool the 16 x 16 patch grid to 8 x 8 per crop."""
    features = encoder(pixel_values=pixels).last_hidden_state
    if features.shape[1:] != (257, WIDTH):
        raise ValueError("Unexpected DINOv2-Base crop geometry")
    grid = features[:, 1:].transpose(1, 2).reshape(len(pixels), WIDTH, 16, 16).contiguous()
    patches = F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
    tokens = torch.cat((features[:, :1], patches), dim=1)
    return F.normalize(tokens, dim=-1).cpu().half().float()


def inputs(tokens):
    regions = tokens[:, 1:]
    return regions, torch.ones(regions.shape[:2], dtype=torch.bool, device=tokens.device), tokens[:, 0]


@torch.no_grad()
def scores(heads, tokens):
    features = inputs(tokens)
    predictions = [((pair["region"](*features).sigmoid() + pair["set"].probabilities(*features)) * .5)
                   .cpu().numpy() for pair in heads]
    result = np.mean(predictions, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ensemble scores")
    return result
