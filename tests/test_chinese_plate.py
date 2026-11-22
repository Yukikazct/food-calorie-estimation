import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from foodcal.chinese_plate import ChinesePlateEstimator, band
from foodcal.chinese_portions import plate_box
from foodcal.plate_correction import apply, fit
from foodcal.plate_depth import height_features
from foodcal.web import FoodApp


class PlateInferenceTests(unittest.TestCase):
    def test_ambiguous_or_absent_dishware_withholds_grams(self):
        detector = Mock()
        image = Image.new("RGB", (120,80))
        for boxes in ([], [[.03,.15,.53,.87],[.48,.15,.98,.87]]):
            detector.detect_with_summary.return_value = {"regions":[{"bbox":b} for b in boxes]}
            self.assertIsNone(plate_box(image,detector))
            with TemporaryDirectory() as folder:
                model = ChinesePlateEstimator(Path(folder))
                model.config = {"heads":{"total":{}}}
                model.detector = detector
                result = model.predict(image)
                self.assertFalse(result["located"])
                self.assertIsNone(result["total"])
                self.assertEqual(result["portions"],{})
                self.assertEqual(result["suggestions"],[])

    def test_only_validated_names_receive_weight_bands(self):
        image = Image.new("RGB", (120,100))
        with TemporaryDirectory() as folder:
            model = ChinesePlateEstimator(Path(folder))
            model.detector = Mock()
            model.detector.detect_with_summary.return_value = {"regions":[{"bbox":[.1,.05,.9,.95]}]}
            model.config = {"heads":{"portion":{"encoder":"dino"}}, "codes":["dfood_000","dfood_001"],
                            "portion_radii":{"dfood_001":22.5}}
            model.encoders = {"dino":Mock()}
            model.heads = {"portion":lambda _: (torch.tensor([88.]),torch.tensor([[40.,20.]]),torch.tensor([[0.,0.]]))}
            with patch("foodcal.chinese_portions.encoder_tokens",return_value=torch.zeros(1,17,384)):
                result = model.predict(image)
        self.assertEqual(result["portions"],{"dfood_001":{"grams":20., "range":[0.,42.5]}})
        self.assertTrue(result["located"])
        self.assertIsNone(result["total"])
        self.assertEqual(result["suggestions"],[])

    def test_invalid_band_rejected(self):
        for grams, radius in ((0,2),(float("nan"),1),(10,-1),(10,float("inf"))):
            with self.assertRaises(ValueError):
                band(grams,radius)

    def test_named_plate_prediction_is_independent_of_user_mass(self):
        estimator = Mock()
        estimator.predict.return_value = {"located":False, "total":None, "portions":{}, "suggestions":[]}
        app = FoodApp(checkpoint="missing-plate-test.pt",chinese_plate_estimator=estimator)
        data = BytesIO()
        Image.new("RGB", (8,9)).save(data,format="PNG")
        result = app.estimate_chinese_plate({"image":base64.b64encode(data.getvalue()).decode(), "grams":120})
        self.assertIsNone(result["total"])
        self.assertEqual(estimator.predict.call_args.args[0].size, (8,9))
        self.assertNotIn("calories", result)
        self.assertNotIn("grams", result)


class PlateDepthTests(unittest.TestCase):
    def test_flat_and_tilted_surfaces_have_finite_descriptors(self):
        yy, xx = np.mgrid[:64,:64]
        for depth in (np.ones((64,64)), 2+.01*xx+.02*yy):
            features = height_features(depth,[.1,.15,.9,.85],(400,300))
            self.assertEqual(features.shape,(75,))
            self.assertTrue(np.isfinite(features).all())
            self.assertAlmostEqual(float(features[7]),0,places=5)

    def test_geometry_control_excludes_relative_depth_columns(self):
        rng = np.random.default_rng(4)
        grams = np.linspace(20,120,30)
        features = rng.normal(size=(len(grams),75))
        correction = fit(grams,features,grams+10*features[:,0],"geometry",10)
        original = apply(grams,features,correction)
        features[:,2:] += 500
        np.testing.assert_allclose(original,apply(grams,features,correction))
        np.testing.assert_array_equal(grams,apply(grams,features,None))


if __name__ == "__main__":
    unittest.main()
