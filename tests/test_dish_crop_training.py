from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image
import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from train_dish_crops import SIZE, compare, crop_tensor, evaluate_boxes


LABELS = ("rice", "tofu", "other_dish")


def region(class_id, bbox, score=.9):
    return {"class_id": class_id, "bbox": bbox, "score": score}


class DishCropTrainingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"objects": [region(0, [.1, .1, .3, .3]), region(2, [.4, .4, .7, .7])],
                      "predictions": [region(0, [.1, .1, .3, .3]), region(1, [.4, .4, .7, .7]),
                                      region(1, [.8, .8, 1., 1.])]}]

    def test_fixed_boxes_count_unknown_and_unmatched_names_separately(self):
        original = evaluate_boxes(self.rows, None, LABELS)
        scores = torch.tensor([[.9, .05, .05], [.1, .1, .8], [.3, .5, .2]])
        classified = evaluate_boxes(self.rows, scores, LABELS, "replace", .7)
        self.assertEqual(original["localization"], classified["localization"])
        self.assertEqual(original["named_all_boxes"]["predictions"], 3)
        self.assertEqual(original["other_errors"], {"named": 1, "localized_other": 1, "named_on_unmatched": 1})
        self.assertEqual(classified["named_all_boxes"]["f1"], 1.)
        self.assertEqual(classified["other_errors"], {"named": 0, "localized_other": 1, "named_on_unmatched": 0})

    def test_confident_override_keeps_original_label_on_low_score(self):
        scores = torch.tensor([[.33, .4, .27], [.1, .1, .8], [.3, .5, .2]])
        result = evaluate_boxes(self.rows, scores, LABELS, "confident_override", .7)
        self.assertEqual(result["named_all_boxes"]["matched"], 1)
        self.assertEqual(result["other_errors"]["named"], 0)
        self.assertEqual(result["other_errors"]["named_on_unmatched"], 1)

    def test_gate_rejects_unknown_label_errors_even_if_named_f1_improves(self):
        original = {"named_all_boxes": {"precision": .6, "f1": .55}, "other_errors": {"named": 2}}
        improved = {"named_all_boxes": {"precision": .63, "f1": .62}, "other_errors": {"named": 2}}
        self.assertTrue(compare(original, improved)["passed"])
        self.assertFalse(compare(original, {**improved, "other_errors": {"named": 3}})["passed"])
        self.assertFalse(compare(original, {**improved, "named_all_boxes": {"precision": .55, "f1": .62}})["passed"])

    def test_letterbox_preserves_crop_and_aspect_ratio_at_image_edge(self):
        image = Image.new("RGB", (100, 50), "red")
        crop = crop_tensor(image, [0., 0., 1., 1.])
        self.assertEqual((crop.dtype, tuple(crop.shape)), (torch.uint8, (3, SIZE, SIZE)))
        self.assertEqual(crop[:, 0, 0].tolist(), [124, 116, 104])
        self.assertEqual(crop[:, SIZE // 2, SIZE // 2].tolist(), [255, 0, 0])


if __name__ == "__main__":
    unittest.main()
