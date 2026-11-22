import unittest

from scripts.evaluate_context_mass import overlap_strata, training_medians


class ContextMassEvaluationTests(unittest.TestCase):
    def test_overlap_labels_apply_per_box_within_each_image(self):
        rows = [
            {"image_path": "single", "bbox": [0, 0, .5, .5]},
            {"image_path": "multiple", "bbox": [0, 0, .5, .5]},
            {"image_path": "multiple", "bbox": [.25, .25, .5, .5]},
            {"image_path": "multiple", "bbox": [.5, .5, 1, 1]},
        ]
        self.assertEqual(overlap_strata(rows), [
            ("single_box", 0.), ("overlapping_boxes", .25), ("overlapping_boxes", .25),
            ("nonoverlapping_box_in_multi_box_image", 0.),
        ])

    def test_baselines_ignore_validation_and_test_and_require_three_instances(self):
        rows = [{"split": split, "source_class": label, "measured_grams": grams}
                for split, label, grams in [("train", "rice", 30), ("train", "rice", 10),
                                            ("train", "rice", 20), ("train", "apple", 60),
                                            ("val", "apple", 1), ("test", "apple", 1)]]
        self.assertEqual(training_medians(rows), (25., {"rice": 20.}))
