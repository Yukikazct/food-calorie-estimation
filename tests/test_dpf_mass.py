import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

from PIL import Image

from foodcal.dpf_mass import DEPTH_DIGESTS, DpfMealEstimator


class DpfMassTests(unittest.TestCase):
    def test_absent_optional_model_stays_unloaded_until_requested(self):
        with tempfile.TemporaryDirectory() as folder:
            estimator = DpfMealEstimator(model_dir=folder, depth_dir=folder)
            self.assertFalse(estimator.available)
            self.assertEqual(estimator.state, "not_installed")
            self.assertEqual(estimator.metadata["target_scope"], "meal_total")
            self.assertFalse(estimator.metadata["per_food_mass_available"])
            with self.assertRaisesRegex(RuntimeError, "prepare_dpf_meal_model"):
                estimator.estimate(Image.new("RGB",(16,16)))
            self.assertIsNone(estimator.model)

    def test_upstream_graph_cannot_run_if_its_bytes_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in DEPTH_DIGESTS:
                (root / name).write_bytes(b"mocked depth")
            (root / "dpf_nutrition_food2k.pt").write_bytes(b"mocked weights")
            (root / "dpf_nutrition.py").write_bytes(b"raise AssertionError('must not run')")
            # Only the final graph digest is real; exercise rejection prior to
            # either executing code or deserializing a model.
            fingerprints = iter(["609fe5230c153be4143b83fbc476e7d1b864743772993aad8955abb4623a6b67",
                                 *DEPTH_DIGESTS.values()])
            estimator = DpfMealEstimator(device="cpu",model_dir=root,depth_dir=root)
            with patch("foodcal.dpf_mass.file_sha256",side_effect=lambda _: next(fingerprints)):
                with self.assertRaisesRegex(RuntimeError, "网络结构"):
                    estimator.estimate(Image.new("RGB",(16,16)))
            self.assertEqual(estimator.state, "failed")
            self.assertIsNone(estimator.model)

    def test_invalid_input_has_no_inference_side_effect(self):
        estimator = DpfMealEstimator()
        with self.assertRaisesRegex(ValueError, "餐盘照片"):
            estimator.estimate(None)
        self.assertIsNone(estimator.model)

    def test_explicit_unavailable_mps_explains_the_cpu_option(self):
        estimator = DpfMealEstimator(device="mps")
        with patch.object(DpfMealEstimator, "available", new_callable=PropertyMock, return_value=True):
            with patch("torch.backends.mps.is_available", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "cpu 或 auto"):
                    estimator.estimate(Image.new("RGB", (16, 16)))
        self.assertIsNone(estimator.model)
