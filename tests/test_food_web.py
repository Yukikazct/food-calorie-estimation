"""Local API readiness and input boundary checks, without fabricated predictions."""
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch, MagicMock
import urllib.error
import urllib.request

from PIL import Image

from foodcal.web import FoodApp, create_server


class FoodWebTests(unittest.TestCase):
    def test_single_dish_reference_range_preserves_the_chosen_recipe_and_mass(self):
        app = FoodApp(checkpoint="models/nonexistent-range-test.pt")
        for food, grams, point, bounds, basis in (
            ("pizza", 86, 224.03, (201.24, 246.82), "listed_reference_foods"),
            ("fdc_2708615", 86, 228.76, (201.24, 246.82), "same_dish_recipes"),
            ("fdc_2708615", 43, 114.38, (100.62, 123.41), "same_dish_recipes"),
            ("cfs_46c61010c721", 100, 130, (130, 191.2), "same_dish_recipes"),
            ("omni_recipe_1", 100, 191.2, (130, 191.2), "same_dish_recipes"),
            ("gyoza", 100, 192, (192, 240), "same_dish_recipes"),
        ):
            with self.subTest(food=food, grams=grams):
                result = app.estimate({"class_name": food, "grams": grams})
                comparison = result["kcal_reference_range"]
                self.assertEqual(result["estimated_kcal"], point)
                self.assertEqual((comparison["low"], comparison["high"]), bounds)
                self.assertEqual(comparison["basis"], basis)
                self.assertGreaterEqual(len(comparison["references"]), 2)
                self.assertTrue(all(ref["url"].startswith("https://") for ref in comparison["references"]))
                if basis == "same_dish_recipes":
                    self.assertEqual((result["kcal_low"], result["kcal_high"]), (point, point))

    def test_single_recipe_without_comparable_records_retains_only_its_point(self):
        app = FoodApp(checkpoint="models/nonexistent-range-test.pt")
        for payload, point in (
            ({"class_name": "cfs_ae0c32c0e9f8", "grams": 150}, 141),  # 红烧豆腐
            ({"class_name": "label_" + "2" * 32, "grams": 150,
              "package_label": {"name": "测试标签", "unit": "kcal", "energy": 80, "basis_grams": 100}}, 120),
        ):
            with self.subTest(food=payload["class_name"]):
                result = app.estimate(payload)
                self.assertEqual(result["estimated_kcal"], point)
                self.assertIsNone(result["kcal_reference_range"])

    def test_recipe_rounds_the_same_portion_consistently_in_a_meal(self):
        app = FoodApp(checkpoint="models/nonexistent-recipe-test.pt")
        payload = {"class_name": "recipe_" + "2" * 32, "grams": 135, "recipe": {
            "name": "白粥", "yield_grams": 216,
            "ingredients": [{"class_name": "dfood_000", "grams": 25}],
        }}
        self.assertEqual(app.estimate(payload)["kcal_low"], 18.12)
        meal = app.estimate_meal({"items": [{**payload, "id": "one", "confirmed": True}]})
        self.assertEqual(meal["kcal_low"], 18.12)

    def test_recipe_preserves_packaged_ingredient_label_and_unrounded_energy(self):
        app = FoodApp(checkpoint="models/nonexistent-recipe-test.pt")
        label_id = "label_" + "3" * 32
        recipe_id = "recipe_" + "3" * 32
        label = {"name": "FDA 示例椒盐卷饼", "unit": "kcal", "energy": 110, "basis_grams": 28}
        recipe = {"name": "米饭配脆片", "yield_grams": 200, "ingredients": [
            {"class_name": "dfood_000", "grams": 100},
            {"class_name": label_id, "grams": 10, "package_label": label},
        ]}
        payload = {"class_name": recipe_id, "recipe": recipe, "grams": 100, "confirmed": True}
        result = app.estimate(payload)
        self.assertEqual(result["kcal_low"], 77.64)
        self.assertEqual(result["recipe_batch_kcal_low"], 155.29)
        self.assertEqual(result["recipe"]["ingredients"][1]["package_label"], {**label, "package_grams": None})
        self.assertEqual(result["recipe_ingredients"][1]["kcal_low"], 39.29)
        self.assertNotIn("sources", result["recipe_ingredients"][1])
        meal = app.estimate_meal({"items": [{**payload, "id": "one"}, {**payload, "id": "two"}]})
        self.assertEqual(meal["kcal_low"], 155.29)
        recipe["ingredients"][1].pop("package_label")
        with self.assertRaisesRegex(ValueError, "包装上的营养标签"):
            app.estimate(payload)

    def test_recipe_estimate_uses_cooked_yield_and_retains_references(self):
        app = FoodApp(checkpoint="models/nonexistent-recipe-test.pt")
        recipe_id = "recipe_" + "8" * 32
        recipe = {"name": " 米饭肉丸 ", "yield_grams": 240, "ingredients": [
            {"class_name": "dfood_000", "grams": 150},
            {"class_name": "dfood_039", "grams": 80},
        ]}
        payload = {"class_name": recipe_id, "recipe": recipe, "grams": 120}
        result = app.estimate(payload)
        self.assertEqual(result["recipe"]["name"], "米饭肉丸")
        self.assertEqual(result["recipe_batch_kcal_low"], 381.39)
        self.assertEqual(result["kcal_low"], 190.70)
        self.assertEqual(result["kcal_high"], 190.70)
        self.assertEqual([row["class_name"] for row in result["recipe_ingredients"]], ["dfood_000", "dfood_039"])
        self.assertTrue(all(row["references"][0]["url"] in result["sources"] for row in result["recipe_ingredients"]))

        half = {**payload, "id": "half", "confirmed": True}
        mixed = app.estimate_meal({"items": [half, {**half, "id": "another-half"},
            {"id": "rice", "class_name": "dfood_000", "grams": 1, "confirmed": True}]})
        self.assertEqual(mixed["grams"], 241)
        self.assertEqual(mixed["kcal_low"], 382.55)
        self.assertEqual(mixed["kcal_high"], 382.55)

    def test_recipe_rejects_invalid_yield_ingredients_and_portions(self):
        app = FoodApp(checkpoint="models/nonexistent-recipe-test.pt")
        recipe_id = "recipe_" + "1" * 32
        base = {"name": "自制米饭", "yield_grams": 100, "ingredients": [{"class_name": "dfood_000", "grams": 95}]}
        cases = [
            ({**base, "yield_grams": 0}, 5, "成品可食净重"),
            ({**base, "yield_grams": 1}, 1, "超过 1000"),
            ({**base, "ingredients": [{"class_name": "made_up", "grams": 2}]}, 5, "没有可用营养条目"),
            ({**base, "ingredients": [{"class_name": recipe_id, "grams": 2}]}, 5, "营养参考"),
            ({**base, "ingredients": base["ingredients"] * 2}, 5, "合并"),
            ({**base, "ingredients": [{**base["ingredients"][0], "grams": True}]}, 5, "有限数值"),
            (base, 101, "食用重量不能超过"),
        ]
        for recipe, grams, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                app.estimate({"class_name": recipe_id, "recipe": recipe, "grams": grams})

    def test_different_model_routes_share_cold_start_lock(self):
        first_entered, finish_first, second_entered = (threading.Event() for _ in range(3))
        app = MagicMock()
        app.info.return_value = {}
        app.estimate.return_value = {"accepted": True}
        def plate(_):
            first_entered.set()
            if not finish_first.wait(3):
                raise RuntimeError("test timed out")
            return {}
        def regional(_):
            second_entered.set()
            return {}
        app.estimate_chinese_plate.side_effect = plate
        app.lookup_regional_dish.side_effect = regional
        with create_server(app,0) as server, ThreadPoolExecutor(max_workers=2) as pool:
            worker = threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            origin = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(origin+"/api/info",timeout=3) as response:
                    token = json.load(response)["token"]
                def post(path):
                    request = urllib.request.Request(origin+path,data=b"{}",headers={"X-Food-Token":token})
                    with urllib.request.urlopen(request,timeout=3) as response:
                        return json.load(response)
                active = pool.submit(post,"/api/estimate-chinese-plate")
                self.assertTrue(first_entered.wait(2))
                next_request = pool.submit(post,"/api/lookup-regional-dish")
                self.assertEqual(post("/api/estimate"),{"accepted": True})
                self.assertFalse(second_entered.wait(.2))
                finish_first.set()
                self.assertEqual(active.result(),{})
                self.assertEqual(next_request.result(),{})
                self.assertTrue(second_entered.is_set())
            finally:
                finish_first.set()
                server.shutdown()
                worker.join(timeout=2)

    def test_annotation_validation_binds_to_uploaded_image_and_requires_token(self):
        from foodcal.annotations import image_identity
        image = io.BytesIO()
        Image.new("RGB", (100, 80), "red").save(image, format="PNG")
        raw = image.getvalue()
        document = {"schema_version": 1, "image": image_identity(raw, "fixture.png"),
                    "source": {"split": "unassigned", "domain": "other"},
                    "review": {"complete": False}, "regions": [], "portions": []}
        payload = {"image": base64.b64encode(raw).decode("ascii"), "annotation": document}
        app = FoodApp(checkpoint="models/nonexistent-annotation-test.pt")
        server = create_server(app, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)

            def request(body, token=info["token"]):
                return urllib.request.Request(url + "/api/annotations/validate", data=json.dumps(body).encode(),
                                              headers={"X-Food-Token": token})

            with urllib.request.urlopen(request(payload)) as response:
                result = json.load(response)["annotation"]
            self.assertEqual(result["image"]["sha256"], document["image"]["sha256"])
            self.assertEqual(result["label_status"], "draft")
            mismatched = {**document, "image": {**document["image"], "sha256": "0" * 64}}
            for req, status in ((request(payload, "wrong"), 403),
                                (request({**payload, "annotation": mismatched}), 400),
                                (request({"annotation": document}), 400),
                                (request({**payload, "image": "invalid-base64"}), 400)):
                with self.subTest(status=status), self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(req)
                self.assertEqual(caught.exception.code, status)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_model_becomes_available_after_atomic_deployment(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "trained.pt"
            app = FoodApp(checkpoint=checkpoint, device="cpu")
            self.assertFalse(app.info()["model_ready"])
            checkpoint.write_bytes(b"mock checkpoint for lifecycle test only")
            metadata = {"class_names": app.config["classes"], "input_size": 224}
            with patch('foodcal.model.load_classifier', return_value=(MagicMock(), metadata)) as loader:
                self.assertTrue(app.info()["model_ready"])
                self.assertTrue(app.info()["model_ready"])
                loader.assert_called_once()

    def test_missing_checkpoint_has_no_fake_food_predictions(self):
        app = FoodApp(checkpoint="models/nonexistent-food-test-checkpoint.pt")
        self.assertIsNone(app.model)
        self.assertFalse(app.info()["model_ready"])
        with self.assertRaisesRegex(RuntimeError, "尚未训练"):
            app.predict({"image": ""})
        with self.assertRaises(ValueError):
            app.estimate({"class_name": "pizza", "grams": True})

    def test_single_item_grams_rejects_extreme_values_without_float_overflow(self):
        app = FoodApp(checkpoint="models/nonexistent-food-test-checkpoint.pt")
        for grams in (10 ** 400, float("inf"), float("nan"), 0, -1, 5001, True, "100"):
            with self.subTest(grams=grams), self.assertRaises(ValueError):
                app.estimate({"class_name": "pizza", "grams": grams})

    def test_local_api_serves_page_requires_token_and_protects_paths(self):
        app = FoodApp(checkpoint="models/nonexistent-food-test-checkpoint.pt")
        server = create_server(app, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)
            self.assertEqual(info["app"], "food-calorie")
            for path, content_type in (("/", "text/html"), ("/app.js", "text/javascript"), ("/personal-portions.js", "text/javascript"),
                                       ("/weighed-history.js", "text/javascript"), ("/meal-log-backup.js", "text/javascript"),
                                       ("/app.css", "text/css"), ("/meal-example.jpg", "image/jpeg"),
                                       ("/mixed-plate", "text/html"), ("/mixed-plate.js", "text/javascript"),
                                       ("/meal-examples.js", "text/javascript"), ("/meal-example-pizza.png", "image/png"),
                                       ("/meal-example-mixed.png", "image/png")):
                with urllib.request.urlopen(url + path) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers.get_content_type(), content_type)
                    self.assertTrue(response.read())
            with urllib.request.urlopen(url + "/portion-photos/catalog.json") as response:
                catalog = json.load(response)["references"]
            self.assertEqual(info["portion_photo_guides"], {ref["class_name"]:ref["url"] for ref in catalog})
            self.assertIn("dfood_039", info["portion_photo_guides"])
            for ref in catalog:
                with urllib.request.urlopen(url + ref["url"]) as response:
                    guide = json.load(response)
                self.assertEqual(guide["class_name"], ref["class_name"])
                weights = [photo["grams"] for photo in guide["photos"]]
                self.assertEqual(weights, sorted(set(weights)))
                if guide["class_name"] == "dfood_000":
                    self.assertEqual(weights, [100, 155, 219])
                for entry in guide["photos"]:
                    with urllib.request.urlopen(url + entry["url"]) as response:
                        self.assertEqual(response.headers.get_content_type(), "image/jpeg")
                        content = response.read()
                    self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])
                    with Image.open(io.BytesIO(content)) as image:
                        self.assertEqual(image.size, (360, 360))
            for request, expected in (
                (urllib.request.Request(url + "/api/info", headers={"Host": "outside.invalid"}), 403),
                (urllib.request.Request(url + "/api/estimate", data=b"{}"), 403),
                (urllib.request.Request(url + "/../../README.md"), 404),
                (urllib.request.Request(url + "/api/predict", data=b"{}", headers={"X-Food-Token": info["token"]}), 503),
                (urllib.request.Request(url + "/api/estimate", data=b'[]', headers={"X-Food-Token": info["token"]}), 400),
            ):
                with self.subTest(expected=expected), self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(request)
                self.assertEqual(caught.exception.code, expected)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
