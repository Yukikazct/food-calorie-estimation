import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from foodcal.fused_portion import FusedPortionEstimator
from foodcal.web import FoodApp
from tests.test_food_annotations import fixture
from tests.test_open_food_web import OpenFixture, WeightFixture


class FixedContextHead:
    def __call__(self, whole, crop, geometry):
        assert whole.shape == crop.shape == (1, 3, 224, 224)
        assert geometry.shape == (1, 8)
        return torch.tensor([200.])


class FusedPortionTests(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            self.checkpoint = Path(handle.name)
        self.addCleanup(self.checkpoint.unlink, missing_ok=True)
        self.fused = FusedPortionEstimator(self.checkpoint)
        self.open_model = OpenFixture()
        self.weight_model = WeightFixture()
        self.app = FoodApp(checkpoint="models/nonexistent-open-unit.pt", device="cpu",
                           open_recognizer=self.open_model, instance_mass_estimator=self.weight_model,
                           fused_portion_estimator=self.fused)
        raw, _ = fixture(False)
        self.payload = {"profile": "open_food", "image": base64.b64encode(raw).decode()}

    def match(self):
        with patch.object(self.fused, "_load", side_effect=AssertionError("must be opt-in")):
            rice, chicken = self.app.detect(self.payload)["regions"]
        self.assertIsNone(chicken["mass_estimate"])
        self.assertNotIn("fused_match_key", chicken)
        self.assertEqual(rice["mass_estimate"]["grams_estimate"], 123.4)
        return self.payload | {"match_key":rice["fused_match_key"], "region_id":rice["id"], "class_name":"dfood_000"}

    def test_original_match_and_source_required_and_inputs_come_from_detector(self):
        query = self.match()
        with patch.object(self.fused, "_load", return_value=FixedContextHead()):
            result = self.app.compare_fused_portion(query | {"source_bbox":[0, 0, 1, 1], "original_g":1000})
            self.assertEqual(result["class_name"], "dfood_000")
            self.assertEqual(result["original_g"], 123.4)
            self.assertAlmostEqual(result["estimated_g"], 180.85)
            self.assertEqual(result["context_share"], .75)
            self.assertFalse(result["confirmed"])
            for changed in ({"region_id":"some_other_region"}, {"match_key":"unknown"}, {"class_name":"pizza"},
                            {"class_name":None}, {"class_name":"open_food_something"}, {"image":query["image"] + "AAAA"}):
                with self.subTest(changed=list(changed)), self.assertRaises(ValueError):
                    self.app.compare_fused_portion(query | changed)

    def test_fpb_menu_keeps_individual_boxes_without_open_names_or_nutrition(self):
        region = {"source_class": "unknown_dish", "source_class_id": 28, "bbox": [.1, .1, .6, .8],
                  "grams_estimate": 100.0, "id": "fpb1"}
        detections = [region, region | {"id": "fpb2", "grams_estimate": None},
                      region | {"id": "fpb3", "bbox": [0, 0, .0001, .0001]}]
        result = {"regions": detections, "selection": {"candidate_count": 3, "truncated": False}}
        with patch.object(self.weight_model, "predict", return_value=result), \
             patch.object(self.open_model, "predict", side_effect=AssertionError("no second recognizer")), \
             patch.object(self.fused, "_load", return_value=FixedContextHead()):
            menu = self.app.detect(self.payload | {"method": "fpb_portions"})
        self.assertEqual(menu["selection"], {"candidate_count": 3, "returned_count": 2, "truncated": True, "too_small": 1})
        self.assertEqual(len(menu["catalog"]), 1)
        self.assertFalse(menu["catalog"][0]["nutrition_ready"])
        first, second = menu["regions"]
        self.assertEqual(first["detected_name"], "unknown dish")
        self.assertEqual(first["mass_estimate"]["grams_estimate"], 175.0)
        self.assertFalse(first["mass_estimate"]["confirmed"])
        self.assertIsNone(second["mass_estimate"])
        self.assertEqual(first["detected_class"], second["detected_class"])

    def test_missing_or_modified_checkpoint_does_not_hide_the_original(self):
        query = self.match()
        with self.assertRaises(RuntimeError):
            self.app.compare_fused_portion(query)
        self.checkpoint.unlink()
        with self.assertRaisesRegex(RuntimeError, "缺少"):
            self.app.compare_fused_portion(query)
        fresh = self.app.detect(self.payload)["regions"][0]
        self.assertNotIn("fused_match_key", fresh)
        self.assertEqual(fresh["mass_estimate"]["grams_estimate"], 123.4)

    def test_ambiguous_empty_and_truncated_detections_offer_no_fusion(self):
        normal = self.weight_model.predict(None)
        duplicate = normal["regions"][0] | {"grams_estimate":None}
        for detections in ({"regions":[]}, {"regions":[*normal["regions"], duplicate]},
                           normal | {"selection":{"truncated":True}}):
            with self.subTest(detections=detections), patch.object(self.weight_model, "predict", return_value=detections):
                self.assertTrue(all("fused_match_key" not in r for r in self.app.detect(self.payload)["regions"]))
        open_dishes = self.open_model.predict(self.app._decode_image(self.payload))
        open_dishes["selection"].update(candidate_count=3, truncated=True)
        with patch.object(self.open_model, "predict", return_value=open_dishes):
            self.assertTrue(all("fused_match_key" not in r for r in self.app.detect(self.payload)["regions"]))

    def test_tiny_box_has_no_fused_estimate(self):
        from PIL import Image
        with self.assertRaisesRegex(ValueError, "区域太小"):
            self.fused.compare_region(Image.new("RGB", (10, 10)), [0,0,.1,.1], 30)
