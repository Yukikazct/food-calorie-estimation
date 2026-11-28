import unittest

import numpy as np

from foodcal.dfood_reporting import reporting_mask


class DFoodReportingTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([0.50, 0.60, 0.48, 0.44, 0.44, 0.45, 0.40, 0.39])
        self.weights = np.array([85, 150, 70, 30, 45, 0, 55, 60])
        self.support = np.array([5, 9, 8, 9, 9, 9, 9, 9])
        self.codes = np.array([8, 9, 1, 11, 10, 3, 5, 4])

    def reported(self, rule, threshold):
        return self.codes[reporting_mask(self.scores, self.weights, self.support, self.codes, rule, threshold)].tolist()

    def test_original_cutoff_preserves_menu_for_all_three_rules(self):
        for rule in ("baseline", "uniform", "one_extra"):
            with self.subTest(rule=rule):
                self.assertEqual(self.reported(rule, 0.50), [8, 9])

    def test_uniform_cutoff_adds_supported_names_at_threshold(self):
        self.assertEqual(self.reported("uniform", 0.40), [8, 9, 1, 11, 10, 5])

    def test_one_extra_skips_insufficient_references_and_breaks_equal_scores_by_food_id(self):
        self.assertEqual(self.reported("one_extra", 0.40), [8, 9, 10])
        self.assertEqual(self.reported("one_extra", 0.45), [8, 9])

    def test_unregistered_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self.reported("baseline", 0.45)
        with self.assertRaises(ValueError):
            self.reported("other", 0.50)


if __name__ == "__main__":
    unittest.main()
