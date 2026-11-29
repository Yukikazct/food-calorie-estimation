from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from study_dfood_independent_dishes import IndependentDishes, counts


class DFoodIndependentScoreTests(unittest.TestCase):
    def test_local_average_excludes_masked_patches(self):
        head = IndependentDishes(1)
        with torch.no_grad():
            head.local.weight.zero_()
            head.local.weight[0, 0] = 1. / 15
            head.whole.weight.zero_()
            head.whole.bias.fill_(1.)
        patches = torch.zeros((2, 6, 384))
        patches[:, :, 0] = torch.tensor([1., 5., 100., 3., 9., 8.])
        mask = torch.tensor([[True, True, False, True, True, True], [False]*6])
        expected = torch.tensor([[7.25], [1.]])
        torch.testing.assert_close(head(patches, mask, torch.zeros((2, 384))), expected)

    def test_meal_cancellation_does_not_hide_missed_dish(self):
        predicted = np.array([[.8, .1, .9]])
        masses = np.array([[10, 11, 30]])
        true_grams = np.array([[15, 25, 0]])
        np.testing.assert_array_equal(counts(predicted, masses, true_grams, np.full(3, 100), .5), [0, 60, 1, 1])
