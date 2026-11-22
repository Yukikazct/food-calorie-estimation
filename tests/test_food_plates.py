"""Software checks for synthetic plates; no food-recognition claims."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from foodcal.plates import (PlateDataset, component_metrics, compose_plate, fit_class_thresholds,
                            fit_global_threshold, make_specs, multi_hot, predict_parts,
                            read_specs, render_spec, single_label_metrics, validate_specs, write_specs)


def _rows():
    rows = []
    for label, name in enumerate(("pizza", "sushi", "gyoza")):
        for split in ("train", "val", "test"):
            rows.append({"sample_id": f"{name}_{split}", "class_name": name, "split": split,
                         "_label": label, "_path": Path(f"/nonexistent/{name}_{split}.png")})
    return rows


class PlateTests(unittest.TestCase):
    def test_compose_shapes_and_layouts(self):
        images = [Image.new("RGB", (80, 120), color) for color in ((20, 20, 20), (120, 60, 20), (200, 200, 200))]
        for count in (1, 2, 3):
            for layout in (("single",) if count == 1 else ("split", "blobs")):
                output = compose_plate(images[:count], np.random.default_rng(4), size=96, layout=layout)
                self.assertEqual(output.size, (96, 96))
                self.assertEqual(output.mode, "RGB")
        with self.assertRaises(ValueError):
            compose_plate(images[:2], np.random.default_rng(0), 96, "unknown")

    def test_specs_are_deterministic_disjoint_and_validated(self):
        rows = _rows()
        first = make_specs(rows, 12, seed=7, split="train", sizes=(2, 3), probabilities=(.5, .5))
        second = make_specs(rows, 12, seed=7, split="train", sizes=(2, 3), probabilities=(.5, .5))
        self.assertEqual(first, second)
        self.assertTrue(all(len(spec["labels"]) in (2, 3) for spec in first))
        self.assertTrue(all(len(set(spec["labels"])) == len(spec["labels"]) for spec in first))
        validate_specs(first, rows, ["pizza", "sushi", "gyoza"])
        bad = [dict(spec) for spec in first]
        bad[0]["sample_ids"] = [row["sample_id"] for row in rows if row["split"] == "test"][:len(bad[0]["labels"])]
        with self.assertRaises(ValueError):
            validate_specs(bad, rows, ["pizza", "sushi", "gyoza"])

    def test_specs_round_trip_and_dataset(self):
        rows = _rows()
        train_rows = [row for row in rows if row["split"] == "train"]
        specs = make_specs(train_rows, 2, seed=2, split="train", sizes=(2,), probabilities=(1.,))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "specs.csv"
            write_specs(path, specs)
            self.assertEqual(read_specs(path), specs)
        # Use real tiny images so the dataset can open them.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            local = []
            for row in train_rows:
                image = Image.new("RGB", (64, 64), (40 + 20 * row["_label"], 30, 70))
                path = root / (row["sample_id"] + ".png")
                image.save(path)
                local.append({**row, "_path": path})
            specs = make_specs(local, 3, seed=3, split="train", sizes=(2, 3), probabilities=(.5, .5))
            dataset = PlateDataset(specs, {row["sample_id"]: row for row in local}, 3, input_size=32, size=64)
            image, target = dataset[0]
            self.assertEqual(image.shape, (3, 32, 32))
            self.assertEqual(target.shape, (3,))
            self.assertIn(int(target.sum()), (2, 3))
            self.assertEqual(torch.equal(dataset[0][0], image), True)
            self.assertEqual(multi_hot([0, 2], 3).tolist(), [1., 0., 1.])

    def test_component_metrics_are_hand_counted(self):
        truth = [[0, 1], [1], [0, 2]]
        probabilities = np.array([[.9, .8, .1], [.2, .7, .6], [.8, .1, .4]])
        result = component_metrics(truth, probabilities, .5, class_names=["a", "b", "c"])
        self.assertEqual(result["component_true_positive"], 4)
        self.assertEqual(result["component_false_positive"], 1)
        self.assertEqual(result["component_false_negative"], 1)
        self.assertAlmostEqual(result["component_precision"], 4 / 5)
        self.assertAlmostEqual(result["component_recall"], 4 / 5)
        self.assertAlmostEqual(result["component_f1"], 4 / 5)
        self.assertAlmostEqual(result["exact_match"], 1 / 3)
        self.assertEqual([row["support"] for row in result["per_class"]], [2, 2, 1])
        self.assertEqual(predict_parts([.9, .8, .7], .5, max_parts=2), [0, 1])
        self.assertEqual(predict_parts([.09, .05], .5, min_prob=.1), [])

    def test_threshold_fitting_and_single_label_baseline(self):
        truth = [[0], [1], [0, 1]]
        probabilities = np.array([[.8, .2], [.3, .7], [.6, .55]])
        threshold = fit_global_threshold(truth, probabilities)
        self.assertGreaterEqual(threshold, .05)
        self.assertLessEqual(threshold, .90)
        self.assertEqual(len(fit_class_thresholds(truth, probabilities)), 2)
        baseline = single_label_metrics(truth, probabilities)
        self.assertEqual(baseline["mean_predicted_parts"], 1.)
        self.assertGreaterEqual(baseline["top3_covers_all"], baseline["top1_in_plate"])

    def test_render_spec_uses_only_declared_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for label, name in enumerate(("pizza", "sushi")):
                path = root / (name + ".png")
                Image.new("RGB", (70, 90), (30 + 100 * label, 40, 60)).save(path)
                rows.append({"sample_id": name, "class_name": name, "split": "val", "_label": label, "_path": path})
            spec = {"plate_id": "val_0", "split": "val", "labels": [0, 1], "sample_ids": ["pizza", "sushi"],
                    "seed": 11, "layout": "split"}
            image = render_spec(spec, {row["sample_id"]: row for row in rows}, 80)
            self.assertEqual(image.size, (80, 80))


if __name__ == "__main__":
    unittest.main()
