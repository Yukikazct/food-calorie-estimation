"""Research-scope and crop/conditioning tests, not model-performance claims."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from foodcal.portion_mass import (ARCHITECTURE, TARGET_SCOPE, PREPROCESSING,
    PortionMassNetwork, crop_portion, load_portion_checkpoint)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("portion_trainer", ROOT / "scripts/train_portion_mass.py")
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)


class PortionMassTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_roi_coordinates_keep_only_requested_pixels(self):
        pixels = np.zeros((7, 9, 3), dtype=np.uint8)
        pixels[2:5, 3:7] = [100, 140, 200]
        cropped = crop_portion(Image.fromarray(pixels), (3, 2, 7, 5))
        self.assertEqual(cropped.size, (4, 3))
        np.testing.assert_array_equal(np.asarray(cropped), pixels[2:5, 3:7])
        for invalid in ((3, 2, 3, 5), (-1, 0, 3, 3), (0, 0, 10, 4), (True, 0, 4, 4), (0., 0, 3, 3)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                crop_portion(Image.fromarray(pixels), invalid)

    def test_supplied_class_one_hot_and_train_normalization(self):
        model = PortionMassNetwork(["apple", "bread"])
        model.feature_mean.fill_(3)
        model.feature_scale.fill_(2)
        inputs = model.head_inputs(torch.full((2, 576), 7.), torch.tensor([0, 1]))
        self.assertEqual(tuple(inputs.shape), (2, 578))
        self.assertTrue(torch.equal(inputs[:, :576], torch.full((2, 576), 2.)))
        self.assertTrue(torch.equal(inputs[:, 576:], torch.eye(2)))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.features.parameters()))
        with self.assertRaises(ValueError):
            model.head_inputs(torch.zeros((1, 576)), torch.tensor([2]))

    def test_baseline_is_train_only_and_low_count_falls_back(self):
        rows = [{"split": "train", "class_name": name, "measured_grams": grams}
                for name, grams in (("apple", 10), ("apple", 20), ("apple", 100), ("bread", 40))]
        rows.append({"split": "test", "class_name": "apple", "measured_grams": 999})
        baseline = TRAIN.train_medians(rows, ["apple", "bread"])
        self.assertEqual(baseline["class_median_grams"], {"apple": 20., "bread": 30.})
        self.assertEqual(baseline["fallback_classes"], ["bread"])

    def test_manifest_rejects_physical_group_or_image_crossing_splits(self):
        rows = []
        for number, split in enumerate(("train", "train", "val", "test")):
            rows.append({"instance_id": str(number), "class_name": "apple" if number != 1 else "bread",
                "split": split, "view": "T", "physical_group_id": "group_" + str(number),
                "image_sha256": str(number) * 64, "image_file": str(number) + ".jpg", "measured_grams": "50",
                "bbox_xmin": "0", "bbox_ymin": "0", "bbox_xmax": "5", "bbox_ymax": "5", "width": "10", "height": "10"})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.csv"
            def write(values):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader(); writer.writerows(values)
            write(rows)
            self.assertEqual(len(TRAIN.read_manifest(path)[0]), 4)
            for key in ("physical_group_id", "image_sha256", "image_file"):
                changed = [dict(row) for row in rows]
                changed[2][key] = changed[0][key]
                write(changed)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    TRAIN.read_manifest(path)

    def test_rejects_wrong_scope_untrained_and_coin_features(self):
        model = PortionMassNetwork(["apple", "bread"])
        payload = {"format": "foodcal-portion-mass-research", "version": 1, "trained": True,
            "architecture": ARCHITECTURE, "target_scope": TARGET_SCOPE,
            "usage_status": "research_only_not_deployed", "preprocessing": PREPROCESSING,
            "class_names": ["apple", "bread"], "hidden": 0,
            "target_transform": "train_standardized_log_measured_grams",
            "training": {"test_used_for_selection": False},
            "manifest_sha256": "0" * 64, "pretrained_sha256": "1" * 64, "protocol_sha256": "2" * 64,
            "validation": {"count": 2, "mae_grams": 10.}, "state_dict": model.state_dict()}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "research.pt"
            torch.save(payload, path)
            loaded, _ = load_portion_checkpoint(path)
            self.assertEqual(loaded.class_names, ("apple", "bread"))
            variants = [{"trained": False}, {"target_scope": "automatic_chinese_food"},
                        {"usage_status": "deployed"}, {"preprocessing": {**PREPROCESSING, "coin_features": True}},
                        {"training": {"test_used_for_selection": True}}]
            for change in variants:
                with self.subTest(change=change):
                    torch.save({**payload, **change}, path)
                    with self.assertRaises(ValueError):
                        load_portion_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
