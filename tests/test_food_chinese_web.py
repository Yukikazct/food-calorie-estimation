"""Profile, source and mass-scope contracts; fixtures are not model scores."""
import base64
import io
import json
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from PIL import Image

from foodcal.detection import CHINESE_PROMPTS, PROMPTS, select_regions
from foodcal.web import FoodApp, create_server


def image_payload():
    stream = io.BytesIO()
    Image.new("RGB", (100, 80), "red").save(stream, "PNG")
    return {"image": base64.b64encode(stream.getvalue()).decode()}


class ChineseFixture:
    available = True
    state = "unloaded"
    load_error = None
    metadata = {"model_id": "fake-chinese-unit-fixture", "weights_source": "test_only"}
    classes = [{"id": f"chinese_{i:03d}", "name": name, "nutrition_ready": False}
               for i, name in enumerate(("测试豆腐", "测试青菜", "测试鸡肉"))]

    def __init__(self):
        self.calls = []

    def predict(self, images):
        self.calls.extend((image.size, image.mode) for image in images)
        return [[{"class_name": item["id"], "name_zh": item["name"], "probability": score}
                 for item, score in zip(self.classes, (.6, .3, .1))] for image in images]


class DetectorFixture:
    available = True
    state = "unloaded"
    load_error = None
    metadata = {"model_id": "fake-localizer-unit-fixture"}

    def __init__(self):
        self.prompts = []

    def detect_with_summary(self, image, *, prompts=None):
        self.prompts.append(dict(prompts or {}))
        candidates = [{"bbox": [.05, .05, .45, .9], "detected_class": "chinese_dish_tofu", "detection_score": .8},
                      {"bbox": [.55, .05, .95, .9], "detected_class": "chinese_staple_rice", "detection_score": .7}]
        return select_regions(candidates, image.size, return_summary=True, prompts=prompts)


class MassFixture:
    available = True
    state = "ready"
    metadata = {"model_id": "fake-mass-unit-fixture", "target_scope": "meal_total"}

    def estimate(self, image):
        return {"grams_estimate": 321.5, "mass_source": "model_prediction", "target_scope": "meal_total",
                "model_id": "fake-mass-unit-fixture", "validation_mae_grams": 12, "note": "Fixture only"}


class ChineseWebTests(unittest.TestCase):
    def make_app(self, **kwargs):
        return FoodApp(checkpoint="models/nonexistent-chinese-test.pt", device="cpu", detector=DetectorFixture(),
                       chinese_classifier=kwargs.pop("chinese_classifier", ChineseFixture()), **kwargs)

    def test_chinese_profile_has_independent_readiness_without_food101(self):
        app = self.make_app()
        info = app.info()
        self.assertFalse(info["model_ready"])
        self.assertFalse(info["detector_ready"])
        self.assertTrue(info["chinese_recognizer"]["ready"])
        self.assertTrue(info["chinese_recognizer"]["detector_ready"])
        self.assertEqual(len(info["classes"]), 10)
        self.assertEqual(len(info["chinese_classes"]), 9)
        self.assertTrue(all(not item["nutrition_ready"] for item in info["chinese_classes"]))

    def test_chinese_whole_image_and_regions_do_not_call_old_classifier(self):
        app = self.make_app()
        with patch.object(app, "_classify_images", side_effect=AssertionError("No old-class fallback")):
            output = app.predict({**image_payload(), "profile": "chinese"})
            self.assertEqual(output["predictions"][0]["class_name"], "chinese_000")
            self.assertTrue(output["needs_review"])
            output = app.predict({**image_payload(), "profile": "chinese",
                                  "regions": [{"id": "r1", "polygon": [[.1, .1], [.8, .1], [.8, .8]]}]})
            self.assertEqual(output["regions"][0]["id"], "r1")
            self.assertEqual(output["profile"], "chinese")

    def test_chinese_detect_keeps_staple_distinct_from_dish_classifier(self):
        app = self.make_app()
        original = dict(PROMPTS)
        output = app.detect({**image_payload(), "profile": "chinese"})
        self.assertEqual(PROMPTS, original, "Per-request prompts must not mutate the Food-101 profile")
        self.assertEqual(app.detector.prompts, [CHINESE_PROMPTS])
        self.assertEqual(len(app.chinese_classifier.calls), 2,
                         "Classify the full image and dish crop, but never the separate rice crop")
        self.assertEqual(app.chinese_classifier.calls[0], ((100, 80), "RGB"))
        self.assertEqual(output["image_predictions"][0]["class_name"], "chinese_000")
        self.assertEqual(output["regions"][0]["suggested_class"], "chinese_000")
        self.assertEqual(output["regions"][1]["suggested_class"], "chinese_staple_rice")
        self.assertEqual(output["regions"][1]["predictions"], [])
        self.assertTrue(all(row["needs_review"] for row in output["regions"]))

    def test_empty_chinese_detection_keeps_full_image_candidates_without_fabricated_regions(self):
        app = self.make_app()
        app.detector.detect_with_summary = lambda image, **kwargs: {
            "regions": [], "selection": {"candidate_count": 0, "returned_count": 0, "truncated": False}}
        with patch.object(app, "_classify_images", side_effect=AssertionError("No Food-101 fallback")):
            output = app.detect({**image_payload(), "profile": "chinese"})
        self.assertEqual(output["regions"], [])
        self.assertEqual(output["selection"]["returned_count"], 0)
        self.assertEqual(len(output["image_predictions"]), 3)
        self.assertEqual(output["image_predictions"][0]["class_name"], "chinese_000")
        self.assertEqual(app.chinese_classifier.calls, [((100, 80), "RGB")])
        self.assertNotIn("grams", output)
        self.assertNotIn("items", output)

    def test_invalid_full_image_candidates_are_rejected_even_with_no_boxes(self):
        app = self.make_app()
        app.detector.detect_with_summary = lambda image, **kwargs: {
            "regions": [], "selection": {"candidate_count": 0, "returned_count": 0, "truncated": False}}
        app.chinese_classifier.predict = lambda images: [[{
            "class_name": "pizza", "name_zh": "invalid old class", "probability": 1.0}]]
        with self.assertRaisesRegex(RuntimeError, "无效候选"):
            app.detect({**image_payload(), "profile": "chinese"})

    def test_failed_chinese_and_mass_models_are_retryable_but_not_ready(self):
        chinese, mass = ChineseFixture(), MassFixture()
        chinese.state, chinese.load_error = "failed", "测试中餐加载错误"
        mass.state, mass.load_error = "failed", "测试重量加载错误"
        app = self.make_app(chinese_classifier=chinese, mass_estimator=mass)
        info = app.info()
        for field, expected_error in (("chinese_recognizer", chinese.load_error), ("mass_model", mass.load_error)):
            self.assertFalse(info[field]["ready"])
            self.assertTrue(info[field]["retryable"])
            self.assertEqual(info[field]["error"], expected_error)
            self.assertIn(expected_error, info[field]["message"])
            self.assertIn("重试", info[field]["message"])
        self.assertFalse(info["chinese_recognizer"]["detector_ready"])
        self.assertTrue(info["chinese_recognizer"]["detector_retryable"])
        self.assertEqual(app.estimate_mass(image_payload())["grams_estimate"], 321.5,
                         "An explicit request may retry an installed model")

    def test_loading_models_are_not_ready_or_retryable(self):
        chinese, mass = ChineseFixture(), MassFixture()
        chinese.state = mass.state = "loading"
        app = self.make_app(chinese_classifier=chinese, mass_estimator=mass)
        info = app.info()
        for field in ("chinese_recognizer", "mass_model"):
            self.assertFalse(info[field]["ready"])
            self.assertFalse(info[field]["retryable"])
            self.assertIn("加载", info[field]["message"])

    def test_missing_chinese_weights_do_not_fall_back_to_old_classes(self):
        classifier = ChineseFixture(); classifier.available = False
        app = self.make_app(chinese_classifier=classifier)
        with patch.object(app, "_classify_images") as old:
            for method in (app.predict, app.detect):
                with self.assertRaisesRegex(RuntimeError, "中餐模型尚未安装"):
                    method({**image_payload(), "profile": "chinese"})
            old.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "尚未训练"):
            app.predict(image_payload())  # Missing profile preserves old API contract.
        with self.assertRaisesRegex(ValueError, "识别范围"):
            app.predict({**image_payload(), "profile": "invalid"})

    def test_chinese_without_verified_nutrition_cannot_use_old_values(self):
        app = self.make_app()
        with self.assertRaisesRegex(ValueError, "营养来源尚待核验"):
            app.estimate({"class_name": "chinese_000", "grams": 100})

    def test_mass_scope_is_whole_meal_and_does_not_change_portions(self):
        app = self.make_app(mass_estimator=MassFixture())
        output = app.estimate_mass(image_payload())
        self.assertEqual(output["grams_estimate"], 321.5)
        self.assertEqual(output["target_scope"], "meal_total")
        self.assertNotIn("items", output)
        app.mass_estimator.estimate = lambda image: {**output, "target_scope": "portion"}
        with self.assertRaisesRegex(RuntimeError, "无效结果"):
            app.estimate_mass(image_payload())

    def test_mass_http_requires_token_and_preserves_model_source(self):
        app = self.make_app(mass_estimator=MassFixture())
        server = create_server(app, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)
            def request(token):
                return urllib.request.Request(url + "/api/estimate-mass", data=json.dumps(image_payload()).encode(),
                                              headers={"X-Food-Token": token})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request("bad"))
            self.assertEqual(caught.exception.code, 403)
            with urllib.request.urlopen(request(info["token"])) as response:
                output = json.load(response)
            self.assertEqual(output["mass_source"], "model_prediction")
            self.assertEqual(output["target_scope"], "meal_total")
        finally:
            server.shutdown(); server.server_close(); thread.join(2)

    def test_explicit_dpf_keeps_legacy_requests_on_the_original_estimator(self):
        default, dpf = MassFixture(), MassFixture()
        dpf.metadata = {**dpf.metadata, "model_id": "dpf-fixture"}
        dpf.estimate = lambda image: {**default.estimate(image), "grams_estimate": 159.5,
                                      "model_id": "dpf-fixture"}
        app = self.make_app(mass_estimator=default, dpf_estimator=dpf)
        self.assertEqual(app.info()["dpf_mass_model"]["metadata"], dpf.metadata)
        payload = image_payload()
        self.assertEqual(app.estimate_mass(payload)["grams_estimate"], 321.5)
        self.assertEqual(app.estimate_mass({**payload, "model": "dpf"})["grams_estimate"], 159.5)
        with self.assertRaisesRegex(ValueError, "整餐估重模型"):
            app.estimate_mass({**payload, "model": "unknown"})
        dpf.available = False
        self.assertFalse(app.info()["dpf_mass_model"]["available"])
        with self.assertRaisesRegex(RuntimeError, "DPF-Nutrition"):
            app.estimate_mass({**payload, "model": "dpf"})
        self.assertEqual(app.estimate_mass(payload)["grams_estimate"], 321.5)


if __name__ == "__main__":
    unittest.main()
