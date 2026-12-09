"""DINOv2 Base with the ten-class linear probe used by the course app."""

import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model


def pooled_features(encoder, batch):
    with torch.autocast("cuda", enabled=batch.is_cuda):
        tokens = encoder(pixel_values=batch).last_hidden_state
    return torch.cat((tokens[:, 0].float(), tokens[:, 1:].float().mean(dim=1)), dim=1)


class DinoFoodClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = Dinov2Model(Dinov2Config(image_size=518, patch_size=14, hidden_size=768,
                                                num_hidden_layers=12, num_attention_heads=12, layerscale_value=1.0))
        self.register_buffer("mean", torch.zeros(1536))
        self.register_buffer("scale", torch.ones(1536))
        self.head = nn.Linear(1536, num_classes)

    def forward(self, batch):
        features = pooled_features(self.encoder, batch)
        return self.head((features - self.mean) / self.scale)
