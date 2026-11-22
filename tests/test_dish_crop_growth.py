from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_dish_crop_growth import QUOTAS, TARGETS, selection_reason
    from train_dish_crop_growth import partition, review


def support(recall, targets):
    return {"recall": recall, "targets": targets}


def report(f1, recall, errors, small_group_recall=.5, rice_recall=.6, small_group_support=25):
    return {"overall": {"named_all_boxes": {**support(recall, 100), "f1": f1}, "other_errors": {"named": errors},
                        "per_label": {TARGETS[0]: support(rice_recall, 30), TARGETS[1]: support(.4, 15)}},
            "groups": {"small": {"named_all_boxes": support(small_group_recall, small_group_support)}}}


class DishCropGrowthTests(unittest.TestCase):
    def test_targeted_quota_spills_only_into_an_eligible_category(self):
        objects = [{"source_label": TARGETS[0]}, {"source_label": "Staple-Flatbread"}]
        enrolled = Counter({("a", TARGETS[0]): QUOTAS[TARGETS[0]]})
        self.assertEqual(selection_reason(objects, "a", enrolled), "hard_other")
        self.assertEqual(selection_reason(objects, "b", enrolled), TARGETS[0])
        enrolled["a", "hard_other"] = QUOTAS["hard_other"]
        self.assertIsNone(selection_reason(objects, "a", enrolled))

    def test_overall_f1_gain_cannot_hide_group_or_rice_recall_loss(self):
        baseline = report(.52, .6, 50)
        candidate = report(.61, .61, 30, small_group_recall=.44, rice_recall=.56)
        outcome = review(baseline, candidate)
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["recall_violations"], ["small", TARGETS[0]])

    def test_tiny_group_not_gated_but_other_dish_errors_still_are(self):
        baseline = report(.52, .6, 50, small_group_support=19)
        improved = report(.61, .61, 30, small_group_recall=.2, small_group_support=19)
        self.assertTrue(review(baseline, improved)["passed"])
        self.assertNotIn("small", review(baseline, improved)["recall_delta"])
        self.assertFalse(review(baseline, report(.61, .61, 51))["passed"])

    def test_partition_keeps_crop_scores_aligned_across_interleaved_rows(self):
        rows = [{"group": "first", "predictions": [1, 2]}, {"group": "second", "predictions": [3]},
                {"group": "first", "predictions": []}, {"group": "first", "predictions": [4]}]
        groups = partition(rows)
        self.assertEqual(groups["first"], ([rows[0], rows[2], rows[3]], [0, 1, 3]))
        self.assertEqual(groups["second"], ([rows[1]], [2]))


if __name__ == "__main__":
    unittest.main()
