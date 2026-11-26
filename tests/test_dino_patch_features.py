"""A photograph's DINO patch descriptors must be independent of its batch neighbors."""

from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from foodcal.dino_patch_features import encode_single_rgb_batch


class DeterministicTokens:
    def __call__(self, *, pixel_values):
        # Each spatial position and channel has its own value, even after normalization.
        device = pixel_values.device
        positions = torch.arange(257, dtype=torch.float32, device=device)[None, :, None]
        channels = torch.arange(384, dtype=torch.float32, device=device)[None, None, :]
        red = pixel_values[:, 0, 0, 0, None, None]
        tokens = (positions.remainder(17) - 8) * (channels.remainder(5) + 1) * .02
        tokens = tokens + red * (channels.remainder(11) - 5) * .1
        return SimpleNamespace(last_hidden_state=tokens)


class IndependentImageFeaturesTest(unittest.TestCase):
    def check_device(self, device):
        photos = [Image.new("RGB", (16, 16), (red, 40, 20)) for red in (30, 110, 245)]
        model = DeterministicTokens()
        with torch.inference_mode():
            together = encode_single_rgb_batch(photos, model, device, validate=True)
            separately = np.concatenate([encode_single_rgb_batch([im], model, device, validate=True) for im in photos])
            reordered = encode_single_rgb_batch([photos[2], photos[0], photos[1]], model, device, validate=True)
        np.testing.assert_array_equal(together, separately)
        np.testing.assert_array_equal(reordered, together[[2, 0, 1]])
        self.assertFalse(np.array_equal(together[0], together[2]))

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS unavailable")
    def test_mps(self):
        self.check_device("mps")
