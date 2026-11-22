from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_dishseg_overlap import hard_pairs, paste_version, positions, rasterize
    from run_dishseg_overlap import gate, metrics


def object_box(label, bounds, class_id=0):
    return {"source_label": label, "bbox": bounds, "class_id": class_id}


class DishSegOverlapTests(unittest.TestCase):
    def test_hard_pairs_exclude_nested_same_label_and_trivial_intersection(self):
        boxes = [object_box("rice", [.1, .1, .6, .6]), object_box("fish", [.36, .1, .8, .6]),
                 object_box("rice", [.2, .2, .4, .4]), object_box("corn", [.11, .11, .18, .18]),
                 object_box("meat", [.79, .55, .99, .95])]
        self.assertEqual(hard_pairs(boxes), [(0, 1)])

    def test_rasterized_masks_map_source_coordinates_to_training_image(self):
        mask = rasterize([[2, 4, 6, 4, 6, 8, 2, 8]], (10, 20), (20, 20))
        self.assertEqual(mask.getbbox(), (4, 4, 13, 9))

    def test_positions_show_control_and_occlusion_with_same_patch(self):
        masks = np.zeros((2, 60, 60), dtype=bool)
        masks[0, 20:40, 20:40] = True
        masks[1, 2:10, 2:10] = True
        patch = np.ones((10, 10), dtype=bool)
        control, foreground = positions(masks, patch, 0, random.Random(16))
        left, top, _ = control
        self.assertFalse(masks[:, top:top+10, left:left+10].any())
        left, top, fraction = foreground
        self.assertGreaterEqual(fraction, .15)
        self.assertLessEqual(fraction, .38)
        self.assertAlmostEqual(masks[0, top:top+10, left:left+10].sum() / 400, fraction)

    def test_recompute_box_on_visible_remainder_only(self):
        image = Image.new("RGB", (10, 10), "white")
        donor = Image.new("RGB", (2, 4), "red")
        alpha = Image.new("L", donor.size, 255)
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 2:6, 2:8] = True
        masks[1, 7:9, 7:9] = True
        objects = [object_box("rice", [.2, .2, .8, .6]), object_box("tofu", [.7, .7, .9, .9])]
        rendered, updated, donor_box = paste_version(image, masks, objects, donor, alpha, (6, 2, 1 / 3), 0)
        self.assertEqual(updated[0]["bbox"], [.2, .2, .6, .6])
        self.assertEqual(updated[1], objects[1])
        self.assertEqual(donor_box, [.6, .2, .8, .6])
        self.assertEqual(rendered.getpixel((6, 2)), (255, 0, 0))
        self.assertEqual(image.getpixel((6, 2)), (255, 255, 255))
        self.assertEqual(objects[0]["bbox"], [.2, .2, .8, .6])

    def test_score_deduplicates_targets_in_multiple_hard_pairs(self):
        targets = [object_box("rice", [.1, .1, .5, .5]), object_box("tofu", [.2, .2, .6, .6]),
                   object_box("other", [.3, .3, .8, .8], 1)]
        answer = metrics([{"objects": targets, "hard_pairs": [(0, 1), (0, 2)],
                           "predictions": [{**targets[0], "score": .9}]}], ["staple", "other"])
        self.assertEqual((answer["hard_matched"], answer["hard_total"]), (1, 3))

    def test_gate_requires_gain_vs_both_controls_without_precision_or_recognition_loss(self):
        reference = {"hard_recall": .50, "hard_total": 36, "localization": {"precision": .80}, "named_only": {"f1": .50}}
        candidate = {**reference, "hard_recall": .56}
        reports = {"prior": reference, "nonoverlap": reference, "overlap": candidate}
        self.assertTrue(gate(reports)["passed"])
        self.assertFalse(gate({**reports, "nonoverlap": {**reference, "hard_recall": .54}})["passed"])
        self.assertFalse(gate({**reports, "overlap": {**candidate, "named_only": {"f1": .46}}})["passed"])
        self.assertFalse(gate({**reports, "overlap": {**candidate, "hard_total": 28}})["passed"])
