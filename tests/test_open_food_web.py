"""API contracts and independent-model matching; fixtures are not accuracy data."""
import base64
from copy import deepcopy
import json
import io
import threading
import unittest
import urllib.request
from unittest.mock import patch
from PIL import Image

from foodcal.instance_mass import associate_masses
from foodcal.open_food import parse_foods
from foodcal.web import FoodApp, create_server
from tests.test_food_annotations import fixture


class OpenFixture:
    available, state, load_error = True, "unloaded", None
    metadata = {"model_id": "unit-fixture"}

    def predict(self, image):
        return {**parse_foods(json.dumps([
            {"label": "米饭", "bbox_2d": [100, 100, 600, 800]},
            {"label": "宫保鸡丁", "bbox_2d": [620, 100, 1000, 900]}]), image.size),
                "metadata": self.metadata}


class WeightFixture:
    available, state, load_error = True, "unloaded", None
    metadata = {"architecture": "unit-fixture"}

    def predict(self, image):
        return {"regions": [
            {"bbox": [.1, .1, .6, .8], "source_class": "rice", "score": .9, "grams_estimate": 123.4},
            {"bbox": [.62, .1, 1., .9], "source_class": "pop_corn", "score": .99, "grams_estimate": 234.5}],
                "warnings": []}


class OpenWebTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.doc = fixture(False)
        self.payload = {"profile": "open_food", "image": base64.b64encode(self.raw).decode()}
        self.app = FoodApp(checkpoint="models/nonexistent-open-unit.pt", device="cpu",
                           open_recognizer=OpenFixture(), instance_mass_estimator=WeightFixture())

    def test_open_recognition_is_independent_and_never_invents_classification_scores(self):
        with patch.object(self.app, "_classify_images", side_effect=AssertionError("old model")):
            result = self.app.detect(self.payload)
        self.assertEqual([row["detected_name"] for row in result["regions"]], ["米饭", "宫保鸡丁"])
        self.assertFalse(self.app.info()["model_ready"])
        self.assertTrue(self.app.info()["open_food_recognizer"]["ready"])
        for row in result["regions"]:
            self.assertNotIn("probability", row["predictions"][0])
            self.assertNotIn("detection_score", row)
            self.assertTrue(row["needs_review"])

    def test_mass_requires_the_same_food_and_position(self):
        result = self.app.detect(self.payload)
        self.assertEqual(result["regions"][0]["mass_estimate"]["grams_estimate"], 123.4)
        self.assertIsNone(result["regions"][1]["mass_estimate"], "Popcorn mass cannot be assigned to Kung Pao chicken")
        self.assertEqual(result["instance_mass"]["matched_count"], 1)
        self.assertNotIn("grams", result["regions"][0], "An estimate is not a user weight or training truth")

    def test_position_ambiguity_and_nonfinite_mass_cannot_create_assignments(self):
        output = OpenFixture().predict(Image.open(io.BytesIO(self.raw)))
        weights = WeightFixture().predict(None)
        weights["regions"][0]["bbox"] = [0., 0., .1, .1]
        self.assertTrue(all(row is None for row in associate_masses(output["foods"], weights)))
        weights = WeightFixture().predict(None)
        self.assertTrue(all(row is None for row in associate_masses([output["foods"][0]] * 2, weights)))
        weights["regions"][0]["grams_estimate"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "克数"):
            associate_masses(output["foods"], weights)

    def test_mass_failure_keeps_real_food_names(self):
        with patch.object(self.app.instance_mass_estimator, "predict", side_effect=RuntimeError("fixture")):
            result = self.app.detect(self.payload)
        self.assertEqual(result["instance_mass"]["state"], "failed")
        self.assertEqual(len(result["regions"]), 2)
        self.assertTrue(all(row["mass_estimate"] is None for row in result["regions"]))
        self.app.instance_mass_estimator.available = False
        self.assertEqual(self.app.detect(self.payload)["instance_mass"]["state"], "not_installed")

    def test_missing_open_model_does_not_fallback(self):
        self.app.open_recognizer.available = False
        for method in (self.app.detect, self.app.predict):
            with self.assertRaisesRegex(RuntimeError, "开放菜品模型尚未安装"):
                method(self.payload)

    def test_whole_image_and_manual_regions_return_dynamic_names(self):
        result = self.app.predict(self.payload)
        self.assertEqual([row["name_zh"] for row in result["predictions"]], ["米饭", "宫保鸡丁"])
        result = self.app.predict({**self.payload, "regions": [{"id": "manual", "polygon": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}]})
        self.assertEqual(result["regions"][0]["id"], "manual")
        self.assertEqual(len(result["regions"][0]["predictions"]), 2)
        self.assertIsNone(result["regions"][0]["mass_estimate"])

    def test_region_suggestions_require_returned_boxes_inside_the_visible_polygon(self):
        # A concave ROI excludes its upper right corner, including pixels inside its bounding rectangle.
        polygon = [[.1,.1], [.4,.1], [.4,.6], [.9,.6], [.9,.9], [.1,.9]]
        rows = [{"label": "填充区", "bbox_2d": [0, 0, 220, 100]},
                {"label": "缺口处", "bbox_2d": [600, 150, 830, 350]},
                {"label": "跨边界", "bbox_2d": [300, 200, 700, 480]},
                {"label": "跨边界", "bbox_2d": [320, 200, 730, 470]},
                {"label": "主菜", "bbox_2d": [300, 180, 750, 480]},
                {"label": "小份", "bbox_2d": [100, 220, 270, 420]},
                {"label": "主菜", "bbox_2d": [100, 660, 870, 900]},
                {"label": "主菜", "bbox_2d": [110, 680, 750, 885]}]
        def recognize(image):
            result = parse_foods(json.dumps(rows), image.size)
            result["catalog"] += parse_foods('[{"label":"无返回框","bbox_2d":[50,50,950,950]}]', image.size)["catalog"]
            return result
        with patch.object(self.app.open_recognizer, "predict", side_effect=recognize):
            result = self.app.predict({**self.payload, "regions": [{"id": "cut", "polygon": polygon}]})
        self.assertEqual([p["name_zh"] for p in result["regions"][0]["predictions"]], ["主菜", "小份"])
        self.assertEqual(result["regions"][0]["uncertain_names"], ["跨边界"])
        self.assertEqual([food["name"] for food in result["catalog"]], ["主菜", "小份"])
        self.assertIsNone(result["regions"][0]["mass_estimate"])

    def test_annotation_names_and_ids_are_validated_and_not_given_nutrition(self):
        output = self.app.detect(self.payload)
        identifier = output["catalog"][0]["id"]
        self.doc.update(catalog_version="open_food_v1", open_food_catalog=output["catalog"])
        self.doc["regions"][0]["class_name"] = identifier
        self.doc["portions"][0]["class_name"] = identifier
        result = self.app.validate_annotations({**self.payload, "annotation": self.doc})["annotation"]
        self.assertEqual(result["open_food_catalog"], output["catalog"])
        self.assertEqual(result["label_status"], "draft")
        self.assertIsNone(result["portions"][0]["grams"])
        for change in ({"name": "冒充其他食物"}, {"nutrition_ready": True}):
            bad = deepcopy(self.doc)
            bad["open_food_catalog"][0].update(change)
            with self.assertRaises(ValueError):
                self.app.validate_annotations({**self.payload, "annotation": bad})
        with self.assertRaisesRegex(ValueError, "营养来源尚待核验"):
            self.app.estimate({"class_name": identifier, "grams": 100})

    def test_explicit_chinese_reference_uses_user_grams_and_survives_annotation_validation(self):
        catalog = self.app.info()["chinese_reference_foods"]
        rice, = [entry for entry in catalog if entry["name"] == "米饭"]
        self.assertEqual(len([entry for entry in catalog if entry["id"].startswith("dfood_")]), 94)
        self.assertEqual(len([entry for entry in catalog if entry["id"].startswith("cfs_")]), 455)
        self.assertEqual(len([entry for entry in catalog if entry["id"].startswith("cfs_regional_")]), 100)
        self.assertEqual(len({entry["name"] for entry in catalog}), len(catalog))
        dumpling, = [entry for entry in catalog if entry["name"] == "虾饺"]
        weighed = self.app.estimate({"class_name": dumpling["id"], "grams": 75})
        self.assertEqual((weighed["kcal_low"], weighed["kcal_high"]), (120, 120))
        self.assertEqual(weighed["sources"], ["https://www.cfs.gov.hk/resources/Nutrient%20profiles_FRL.xlsx"])
        item = {"id":"p1", "region_ids":["r1"], "class_name":rice["id"], "grams":120, "confirmed":True}
        result = self.app.estimate_meal({"items":[item]})
        self.assertEqual((result["kcal_low"], result["kcal_high"]), (139.2, 139.2))
        single = self.app.estimate(item)
        self.assertEqual(single["sources"], ["https://doi.org/10.57760/sciencedb.28012"])
        self.assertEqual(single["range_kind"], "single_reference_food")
        with self.assertRaisesRegex(ValueError, "确认"):
            self.app.estimate_meal({"items":[{**item, "confirmed":False}]})
        self.doc.update(catalog_version="open_food_v1", open_food_catalog=[])
        self.doc["regions"][0]["class_name"] = self.doc["portions"][0]["class_name"] = rice["id"]
        self.assertEqual(self.app.validate_annotations({**self.payload,"annotation":self.doc})["annotation"]["portions"][0]["class_name"], rice["id"])

    def test_cfs_regional_references_keep_recipe_and_serving_units(self):
        catalog = {food["name"]: food for food in self.app.info()["chinese_reference_foods"]}
        chicken = catalog["盐酥鸡"]
        self.assertIn("鹽酥雞", chicken["search_names"])
        fried = self.app.estimate({"class_name": chicken["id"], "grams": 80})
        self.assertEqual((fried["kcal_low"], fried["kcal_high"]), (248, 248))
        tea = catalog["珍珠奶茶（原味，2018）"]
        self.assertEqual((tea["serving"]["grams"], tea["serving"]["unit"]), (520, "杯"))
        self.assertIn("第36页", tea["serving"]["source_label"])
        with self.assertRaisesRegex(ValueError, "克"):
            self.app.estimate({"class_name": tea["id"]})
        weighed = self.app.estimate({"class_name": tea["id"], "grams": 250})
        self.assertEqual((weighed["kcal_low"], weighed["kcal_high"]), (145, 235))
        self.assertEqual(weighed["sources"], [tea["serving"]["source"]])
        self.assertEqual(weighed["mass_source"], "user_input")
        meal = self.app.estimate_meal({"items": [
            {"id": "drink", "class_name": tea["id"], "grams": 250, "confirmed": True},
            {"id": "rice", "class_name": catalog["米饭"]["id"], "grams": 120, "confirmed": True},
        ]})
        self.assertEqual((meal["kcal_low"], meal["kcal_high"]), (284.2, 374.2))
        self.assertEqual(meal["range_kind"], "sum_of_reference_ranges")
        self.assertEqual(meal["items"][0]["range_kind"], "observed_sample_range")
        self.assertIn("参考能量密度换算后相加", meal["note"])

    def test_branded_pineapple_label_preserves_reference_serving_and_choice(self):
        food, = [row for row in self.app.info()["chinese_reference_foods"] if row["id"].startswith("tw_brand_")]
        self.assertEqual(food["name"], "凤梨酥（微热山丘，新加坡标签）")
        self.assertEqual((food["serving"]["grams"], food["serving"]["unit"]), (50, "个"))
        self.assertEqual(food["kcal_per_100g_low"], 400)
        with self.assertRaisesRegex(ValueError, "克"):
            self.app.estimate({"class_name": food["id"]})
        estimate = self.app.estimate({"class_name": food["id"], "grams": 25})
        self.assertEqual((estimate["kcal_low"], estimate["kcal_high"]), (100, 100))
        self.assertEqual(estimate["sources"][0], food["serving"]["source"])

    def test_http_token_and_worker_thread_contract(self):
        server = create_server(self.app, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)
            request = urllib.request.Request(url + "/api/detect", data=json.dumps(self.payload).encode(),
                                             headers={"X-Food-Token": info["token"]})
            with urllib.request.urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["instance_mass"]["matched_count"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main()
