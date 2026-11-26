"""Pool DINOv2 patch embeddings independently for each image on CPU or MPS."""
import numpy as np
import torch
from torch.nn import functional as F

from .context_mass import letterbox_tensor


def encode_single_rgb_batch(images, encoder, device, *, validate=False):
    pixels = torch.stack([letterbox_tensor(image) for image in images]).to(device)
    full = encoder(pixel_values=pixels).last_hidden_state
    if full.shape[1:] != (257,384):
        raise ValueError("Unexpected DINOv2 feature layout")
    n = len(images)
    patches = full[:,1:].transpose(1,2).reshape(n,384,16,16).contiguous()
    pooled = F.avg_pool2d(patches, 2).flatten(2).transpose(1,2)
    if validate:
        # Independently group four positions in the native per-image 16x16 token lattice.
        raw = full[:,1:].detach().cpu().numpy().reshape(n,8,2,8,2,384)
        expected = raw.mean(axis=(2,4)).reshape(n,64,384)
        np.testing.assert_allclose(pooled.cpu().numpy(), expected, atol=4e-6, rtol=1e-6)
    combined = torch.cat([full[:,:1], pooled], dim=1)
    return F.normalize(combined, dim=-1).cpu().numpy().astype(np.float16)
