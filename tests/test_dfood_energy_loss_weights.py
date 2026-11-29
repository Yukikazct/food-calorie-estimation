import unittest

import numpy as np
import torch

from foodcal.dfood_set import energy_loss_weights, set_loss


class EnergyLossWeightTests(unittest.TestCase):
    def test_typical_portion_energy_and_clipping(self):
        grams = [[1, 100, 300, 0], [1, 100, 500, 0]]
        weights = energy_loss_weights(grams, [100, 100, 200, 100])
        torch.testing.assert_close(weights, torch.tensor([.5, 1, 2, 1]))

    def test_equal_weights_preserve_the_baseline_exactly(self):
        logits = torch.tensor([[[1., 2., 0.], [2., 1., 0.], [-1., -2., 1.]]])
        valid = torch.ones_like(logits[..., 0], dtype=torch.bool)
        targets = [np.array([0, 1])]
        torch.testing.assert_close(
            set_loss(logits, valid, targets), set_loss(logits, valid, targets, torch.ones(2)), rtol=0, atol=0,
        )

    def test_only_matched_positive_slots_use_the_new_weights(self):
        logits = torch.tensor([[[0., 0., -1.], [2., 0., 1.], [0., 4., 0.], [0., 0., 5.]]])
        valid = torch.tensor([[True, True, True, False]])
        target = [np.array([0, 1])]
        # Original assignment chooses slots 1 and 2; slot 0 gets background and slot 3 is invalid.
        logp = logits.log_softmax(-1)
        weights = torch.tensor([2., .5])
        expected = -(.25 * logp[0, 0, 2] + 2 * logp[0, 1, 0] + .5 * logp[0, 2, 1]) / 2.75
        torch.testing.assert_close(set_loss(logits, valid, target, weights), expected)
