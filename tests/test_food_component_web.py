"""Ingredient aggregates must remain separate from portions and calorie truth."""
from copy import deepcopy
import json
import threading
import unittest
import urllib.error
import urllib.request

from foodcal.web import FoodApp, create_server
from test_food_chinese_web import ChineseFixture, DetectorFixture, image_payload


class ComponentFixture:
    available = True
    state = "ready"
    load_error = None
    metadata = {"target_scope": "ingredient_group_totals", "fixture_only": True}

    def estimate(self, image):
        return {"mass_source": "model_prediction", "target_scope": "ingredient_group_totals",
                "groups": [{"id": "rice", "name_zh": "米饭", "grams_estimate": 100., "share": .5}],
                "total_grams_estimate": 200., "residual_grams_estimate": 100.,
                "note": "Artificial fixture, not measured performance", "model_id": "unit-fixture"}


class ComponentWebTests(unittest.TestCase):
    def make_app(self, component=None):
        return FoodApp(checkpoint="models/nonexistent-component-test.pt", device="cpu",
                       detector=DetectorFixture(), chinese_classifier=ChineseFixture(),
                       component_estimator=component or ComponentFixture())

    def test_group_scope_and_retry_readiness(self):
        app = self.make_app()
        info = app.info()["component_mass_model"]
        self.assertTrue(info["ready"])
        self.assertEqual(info["target_scope"], "ingredient_group_totals")
        self.assertFalse(info["automatic_chinese_mass_available"])
        self.assertEqual(info["usage_status"], "research_preview")
        result = app.estimate_components(image_payload())
        self.assertFalse(result["automatic_chinese_mass_available"])
        self.assertNotIn("items", result)
        self.assertNotIn("regions", result)
        app.component_estimator.state = "failed"
        app.component_estimator.load_error = "组件模型出错"
        info = app.info()["component_mass_model"]
        self.assertFalse(info["ready"])
        self.assertTrue(info["retryable"])
        self.assertIn("重试", info["message"])
        # An explicit retry may call the estimator again after a failed load.
        self.assertEqual(app.estimate_components(image_payload())["total_grams_estimate"], 200.)
        app.component_estimator.state = "loading"
        self.assertFalse(app.info()["component_mass_model"]["retryable"])

    def test_invalid_group_results_rejected(self):
        app = self.make_app()
        good = app.estimate_components(image_payload())
        variants = [dict(good, target_scope="portion"), dict(good, mass_source="user_input"),
                    dict(good, total_grams_estimate=float("nan")),
                    dict(good, total_grams_estimate=10 ** 1000),
                    dict(good, residual_grams_estimate=-2), dict(good, groups="not a list"),
                    dict(good, groups=good["groups"] * 2)]
        for key, value in (("share", float("inf")), ("grams_estimate", True), ("id", "")):
            bad = deepcopy(good)
            bad["groups"][0][key] = value
            variants.append(bad)
        for bad in variants:
            with self.subTest(bad=bad):
                app.component_estimator.estimate = lambda image, value=bad: value
                with self.assertRaises(RuntimeError):
                    app.estimate_components(image_payload())

    def test_component_http_token_and_invalid_image(self):
        server = create_server(self.make_app(), 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(url + "/api/info") as response:
                token = json.load(response)["token"]
            def request(payload, session=token):
                return urllib.request.Request(url + "/api/estimate-components", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "X-Food-Token": session})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request(image_payload(), "wrong"))
            self.assertEqual(caught.exception.code, 403)
            with urllib.request.urlopen(request(image_payload())) as response:
                self.assertEqual(json.load(response)["target_scope"], "ingredient_group_totals")
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request({"image": "invalid"}))
            self.assertEqual(caught.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main()
