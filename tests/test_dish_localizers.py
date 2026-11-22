from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from compare_dish_localizers import calibrate, compare, geometry
    from train_dish_localizers import label_text


def target(name, box, class_id=1):
    return {"source_label": name, "bbox": box, "class_id": class_id}


def snapshot(precision, recall, tofu=.5, overlap=.5):
    return {"localization": {"precision": precision, "recall": recall}, "subgroups": {
        "tofu": {"targets": 20, "recall": tofu}, "strong_overlap": {"targets": 25, "recall": overlap}}}


class DishLocalizerTests(unittest.TestCase):
    def test_one_label_training_keeps_geometry_and_objects(self):
        objects = [target("Vegetarian-Tofu", [.125, .25, .375, .75]), target("other", [.25, .5, .5, 1.], 8)]
        multi = [line.split() for line in label_text(objects, False).splitlines()]
        single = [line.split() for line in label_text(objects, True).splitlines()]
        self.assertEqual([row[0] for row in multi], ["1", "8"])
        self.assertEqual([row[0] for row in single], ["0", "0"])
        self.assertEqual([row[1:] for row in multi], [row[1:] for row in single])

    def test_geometry_ignores_label_but_counts_duplicate_box_as_unmatched(self):
        tofu = target("Vegetarian-Tofu", [.1, .1, .4, .4])
        other = target("other", [.25, .25, .7, .7], 8)
        frames = [{"objects": [tofu, other], "hard_pairs": [(0, 1)]}]
        result = geometry(frames, [[{**tofu, "class_id": 8, "score": .9}, {**tofu, "score": .8}]])
        self.assertEqual(result["subgroups"]["tofu"]["correct"], 1)
        self.assertEqual(result["subgroups"]["strong_overlap"]["recall"], .5)
        self.assertEqual(result["unmatched_predictions"], 1)

    def test_calibration_filters_low_score_box_without_changing_truth(self):
        tofu = target("Vegetarian-Tofu", [.1, .1, .4, .4])
        rows = [{"objects": [tofu]}]
        proposals = [[{**tofu, "score": .81}, {"bbox": [.7, .7, 1., 1.], "score": .22}]]
        baseline = geometry(rows, proposals, .3)
        selected, grid = calibrate(rows, proposals, baseline)
        self.assertEqual(len(grid), 8)
        self.assertEqual(selected["metrics"]["localization"]["f1"], 1.)
        self.assertGreater(selected["threshold"], .22)

    def test_gate_needs_numeric_gain_and_guards_each_prefixed_subgroup(self):
        original = {"numeric": snapshot(.55, .35), "prefixed": snapshot(.85, .90)}
        improved = {"numeric": snapshot(.53, .45), "prefixed": snapshot(.86, .89)}
        self.assertTrue(compare(original, improved)["passed"])
        self.assertFalse(compare(original, {**improved, "numeric": snapshot(.49, .45)})["passed"])
        self.assertFalse(compare(original, {**improved, "prefixed": snapshot(.86, .89, overlap=.45)})["passed"])


if __name__ == "__main__":
    unittest.main()
