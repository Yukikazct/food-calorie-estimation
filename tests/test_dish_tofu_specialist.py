from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from train_dish_tofu_specialist import BINARY, TOFU, review, samples, specialist_scores


LABELS = ("Staple-Rice", TOFU, "Vegetarian-BeanSprouts", "Vegetarian-Eggplant", "other_dish")


def scorecard(precision, recall, f1, targets=24):
    return {"overall": {"named_all_boxes": {"f1": f1},
                        "per_label": {TOFU: {"precision": precision, "recall": recall, "targets": targets}}}}


def row(uid, labels):
    return {"id": uid, "objects": [{"source_label": label} for label in labels]}


class TofuSpecialistTests(unittest.TestCase):
    def test_recheck_is_limited_to_related_or_uncertain_candidates(self):
        base = torch.tensor([[.85, .10, .02, .02, .01], [.03, .10, .85, .01, .01],
                             [.04, .01, .03, .89, .03], [.05, .12, .04, .04, .75]])
        scores = specialist_scores(base, torch.tensor([.99, .99, .99, .99]), LABELS, .8, .8, 0., .08)
        self.assertEqual(scores.argmax(1).tolist(), [0, 1, 3, 1])

    def test_low_specialist_score_can_only_abstain_from_existing_tofu(self):
        base = torch.tensor([[.04, .90, .02, .02, .02], [.90, .04, .02, .02, .02]])
        scores = specialist_scores(base, torch.tensor([.10, .10]), LABELS, .8, .8, .2, .08)
        self.assertEqual(scores.argmax(1).tolist(), [4, 0])

    def test_gate_requires_supported_recall_gain_and_does_not_trade_away_precision(self):
        base = scorecard(.60, .30, .63)
        self.assertTrue(review(base, scorecard(.58, .40, .62))["passed"])
        self.assertFalse(review(base, scorecard(.55, .40, .62))["passed"])
        self.assertFalse(review(base, scorecard(.58, .40, .60))["passed"])
        self.assertFalse(review(scorecard(.60, .30, .63, 19), scorecard(.58, .40, .62, 19))["passed"])

    def test_binary_samples_preserve_positives_and_never_train_variants_as_negative(self):
        material = (TOFU, "Vegetarian-TofuDry", "Vegetarian-BeanSprouts", "Vegetarian-Eggplant", "Staple-Rice", "Fruit-Apple")
        original, extra = [row("base", material)], [row("extra", material)]

        def fake_cache(rows, dataset, field):
            selected = [item["class_id"] for entry in rows for item in entry[field]]
            return torch.zeros((len(selected), 1)), torch.tensor(selected)

        with patch("train_dish_tofu_specialist.cache_crops", side_effect=fake_cache):
            for focus in (False, True):
                crops, targets, counts = samples(original, extra, focus)
                self.assertEqual((int(targets.sum()), len(crops), len(BINARY)), (2, 8, 2))
                for cases in counts["cases"].values():
                    self.assertIn(0, cases[0]["box_indices"])
                    self.assertNotIn(1, cases[0]["box_indices"])


if __name__ == "__main__":
    unittest.main()
