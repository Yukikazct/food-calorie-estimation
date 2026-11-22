"""Mass-model integrity and provenance contracts; fixtures are not trained results."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from foodcal.mass import ARCHITECTURE, PREPROCESSING, MassEstimator, MassNetwork, load_mass_checkpoint, mass_transform


class MassTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="food-mass-test-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture.pt"

    def fixture(self):
        model = MassNetwork(0)
        with torch.no_grad():
            model.head.weight.zero_(); model.head.bias.zero_()
            model.target_mean.fill_(math.log(123.))
        return {"format": "foodcal-mass-regressor", "version": 1, "trained": True,
                "architecture": ARCHITECTURE, "hidden": 0, "target_scope": "meal_total",
                "preprocessing": deepcopy(PREPROCESSING), "target_transform": "standardized_log_grams",
                "validation": {"count": 2, "mae_grams": 20.}, "manifest_sha256": "a" * 64,
                "training": {"scope": "Artificial test fixture; no real training claim"},
                "state_dict": model.state_dict()}

    def test_missing_model_never_returns_default_mass(self):
        predictor = MassEstimator(self.path)
        self.assertFalse(predictor.available)
        self.assertEqual(predictor.state, "not_installed")
        with self.assertRaisesRegex(RuntimeError, "加载失败"):
            predictor.estimate(Image.new("RGB", (60, 40)))
        self.assertIsNone(predictor.model)

    def test_non_regression_untrained_and_wrong_scope_weights_are_rejected(self):
        good = self.fixture()
        for changes in ({"format": "foodcal-classifier"}, {"trained": False},
                        {"target_scope": "portion"}, {"hidden": 17},
                        {"validation": {"count": 2, "mae_grams": float("nan")}},
                        {"preprocessing": {}}):
            with self.subTest(changes=changes):
                torch.save({**good, **changes}, self.path)
                with self.assertRaises(ValueError):
                    load_mass_checkpoint(self.path)

    def test_model_source_scope_and_estimate_survive_checkpoint_roundtrip(self):
        torch.save(self.fixture(), self.path)
        predictor = MassEstimator(self.path)
        result = predictor.estimate(Image.new("RGBA", (60, 40)))
        self.assertAlmostEqual(result["grams_estimate"], 123., places=1)
        self.assertEqual(result["target_scope"], "meal_total")
        self.assertEqual(result["mass_source"], "model_prediction")
        self.assertNotIn("items", result)
        self.assertFalse(predictor.metadata["per_food_mass_available"])
        self.assertEqual(predictor.state, "ready")

    def test_invalid_normalization_is_rejected_and_load_can_retry(self):
        payload = self.fixture()
        payload["state_dict"]["feature_scale"].zero_()
        torch.save(payload, self.path)
        predictor = MassEstimator(self.path)
        with self.assertRaises(RuntimeError):
            predictor.estimate(Image.new("RGB", (40, 40)))
        self.assertEqual(predictor.state, "failed")
        torch.save(self.fixture(), self.path)
        self.assertEqual(predictor.estimate(Image.new("RGB", (40, 40)))["grams_estimate"], 123.)
        self.assertIsNone(predictor.load_error)

    def test_full_frame_transform_preserves_edges_and_corrects_exif(self):
        image = Image.new("RGB", (800, 100), "black")
        image.paste("red", (0, 0, 100, 100)); image.paste("green", (700, 0, 800, 100))
        tensor = mass_transform()(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertGreater(float(tensor[0, :, 0].mean()), float(tensor[0, :, 112].mean()))
        self.assertGreater(float(tensor[1, :, -1].mean()), float(tensor[1, :, 112].mean()))

    def test_image_validation_precedes_model_loading(self):
        predictor = MassEstimator(self.path)
        with patch.object(predictor, "_load") as load:
            with self.assertRaises(ValueError):
                predictor.estimate("not an image")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
