"""Region geometry and meal API checks; artificial images test plumbing only."""

import base64
from decimal import Decimal
import io
import json
import struct
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zlib

from PIL import Image, ImageDraw
import torch

from foodcal.model import image_transform
from foodcal.nutrition import load_nutrition
from foodcal.regions import BACKGROUND, isolate_region, overlap_warnings, validate_regions
from foodcal.web import FoodApp, create_server


def rectangle(identifier="region-1", left=0.1, top=0.1, right=0.9, bottom=0.9):
    return {"id": identifier, "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]]}


def encode(image, exif=None):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG" if exif else "PNG", **({"exif": exif} if exif else {}))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def oversized_png_header():
    """A valid huge PNG header, without allocating a huge image."""
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    data = struct.pack(">IIBBBBB", 50000, 50000, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + data
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(data))
                            + chunk + struct.pack(">I", zlib.crc32(chunk))
                            + buffer.getvalue()[33:]).decode("ascii")


class ProtocolModel(torch.nn.Module):
    """Deliberately artificial output for request association checks only."""
    def forward(self, batch):
        result = torch.zeros((len(batch), 10))
        for index in range(len(batch)):
            result[index, index % 10] = 5
        return result


def protocol_app():
    app = FoodApp(checkpoint="models/nonexistent-region-test.pt", device="cpu")
    app.model = ProtocolModel()
    app.metadata = {"input_size": 224}
    app.transform = image_transform(224)
    return app


class RegionGeometryTests(unittest.TestCase):
    def test_polygon_masks_other_visible_content_and_retains_tight_bounds(self):
        region = validate_regions([{"id": "triangle", "polygon": [[.1, .1], [.9, .1], [.1, .9]]}], (100, 100))[0]
        self.assertEqual(region["bbox"], [.1, .1, .9, .9])
        image = Image.new("RGB", (100, 100), (250, 0, 0))
        result = isolate_region(image, region)
        self.assertEqual(result.size[0], result.size[1])
        self.assertEqual(result.getpixel((15, 15)), (250, 0, 0))
        self.assertEqual(result.getpixel((75, 75)), BACKGROUND)
        self.assertEqual(result.getpixel((0, 0)), BACKGROUND)

    def test_padded_crop_keeps_both_extremes_through_classifier_center_crop(self):
        image = Image.new("RGB", (400, 80), "red")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 9, 79), fill="blue")
        draw.rectangle((390, 0, 399, 79), fill="blue")
        region = validate_regions([rectangle(left=0, top=0, right=1, bottom=1)], image.size)[0]
        tensor = image_transform(224)(isolate_region(image, region))
        rgb = tensor * torch.tensor([.229, .224, .225])[:, None, None] + torch.tensor([.485, .456, .406])[:, None, None]
        blue = (rgb[2] > .7) & (rgb[0] < .3)
        self.assertTrue(blue[:, :12].any())
        self.assertTrue(blue[:, -12:].any())

    def test_extreme_aspect_ratio_does_not_allocate_unbounded_square(self):
        image = Image.new("RGB", (10000, 4), "red")
        region = validate_regions([rectangle(left=0, top=0, right=1, bottom=1)], image.size)[0]
        result = isolate_region(image, region)
        self.assertLessEqual(max(result.size), 588)

    def test_invalid_polygons_are_rejected(self):
        valid = rectangle()
        polygons = [None, [], [[0, 0], [1, 1]], [[0, 0]] * 33,
                    [[0, 0], [1, 1], [0, 1], [1, 0]],  # Bowtie.
                    [[0, 0], [1, 0], [.5, 0], [0, 1]],  # Backtracking.
                    [[0, 0], [.5, .5], [1, 1]],
                    [[0, 0], [1, 0], [1, 1], [0, 0]],
                    [[0, 0], [1, 0], [1, float("nan")]],
                    [[0, 0], [1, 0], [1, 10 ** 400]],
                    [[0, 0], [1, 0], [True, 1]],
                    [[-.1, 0], [1, 0], [1, 1]],
                    [[0, 0], [1, 0], [1, 1.1]],
                    [[0, 0], [.01, 0], [0, .01]],
                    [[0, 0], [.01, 0], [.01, 1], [0, 1]]]
        for polygon in polygons:
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                validate_regions([{**valid, "polygon": polygon}], (100, 100))
        for regions in (None, [], [valid] * 13, [valid, valid], [None], [{**valid, "id": "<script>"}]):
            with self.subTest(regions=regions), self.assertRaises(ValueError):
                validate_regions(regions, (100, 100))

    def test_concave_polygons_and_both_winding_orders_are_valid(self):
        polygon = [[.1, .1], [.9, .1], [.9, .9], [.5, .5], [.1, .9]]
        for points in (polygon, polygon[::-1]):
            self.assertEqual(len(validate_regions([{"id": "food", "polygon": points}], (100, 100))), 1)

    def test_overlap_warning_and_disjoint_regions(self):
        overlapping = validate_regions([rectangle("a"), rectangle("b", .5, .5, 1, 1)], (100, 100))
        self.assertIn("同一份", overlap_warnings(overlapping)[0])
        separate = validate_regions([rectangle("a", 0, 0, .4, 1), rectangle("b", .6, 0, 1, 1)], (100, 100))
        self.assertEqual(overlap_warnings(separate), [])


class RegionPredictionTests(unittest.TestCase):
    def test_candidates_stay_associated_with_regions_without_automatic_confirmation(self):
        app = protocol_app()
        result = app.predict({"image": encode(Image.new("RGB", (100, 100))),
                              "regions": [rectangle("first"), rectangle("second")]})
        self.assertEqual([row["id"] for row in result["regions"]], ["first", "second"])
        self.assertEqual(result["regions"][0]["predictions"][0]["class_name"], "pizza")
        self.assertEqual(result["regions"][1]["predictions"][0]["class_name"], "hamburger")
        self.assertTrue(all(len(row["predictions"]) == 3 for row in result["regions"]))
        self.assertTrue(all("confirmed" not in row for row in result["regions"]))
        self.assertIn("并非自动", result["note"])

    def test_region_coordinates_are_applied_after_exif_rotation(self):
        app = protocol_app()
        image = Image.new("RGB", (80, 40), "red")
        exif = Image.Exif()
        exif[274] = 6
        with patch("foodcal.web.isolate_region", wraps=isolate_region) as isolate:
            app.predict({"image": encode(image, exif), "regions": [rectangle()]})
        self.assertEqual(isolate.call_args.args[0].size, (40, 80))

    def test_legacy_whole_image_prediction_remains_available(self):
        result = protocol_app().predict({"image": encode(Image.new("RGB", (80, 100)))})
        self.assertEqual(len(result["predictions"]), 3)
        self.assertNotIn("regions", result)

    def test_oversized_uploads_fail_before_image_decode_or_inference(self):
        app = protocol_app()
        for image in (oversized_png_header(), base64.b64encode(b"x" * 8_000_001).decode("ascii")):
            with self.subTest(image_length=len(image)), self.assertRaisesRegex(ValueError, "尺寸过大|8MB"):
                app.predict({"image": image, "regions": [rectangle()]})


class MealEstimateTests(unittest.TestCase):
    def setUp(self):
        self.app = FoodApp(checkpoint="models/nonexistent-region-test.pt")
        self.items = [{"id": "a", "class_name": "waffles", "grams": 125.3, "confirmed": True},
                      {"id": "b", "class_name": "ice_cream", "grams": 53.7, "confirmed": True}]

    def test_sums_confirmed_user_masses_and_preserves_individual_sources(self):
        result = self.app.estimate_meal({"items": self.items})
        self.assertEqual(result["grams"], 179)
        data = load_nutrition(self.app.config["nutrition"]["path"])
        for bound in ("low", "high"):
            expected = sum(Decimal(str(data["entries"][row["class_name"]][f"kcal_per_100g_{bound}"]))
                           * Decimal(str(row["grams"])) / 100 for row in self.items)
            self.assertEqual(result[f"kcal_{bound}"], float(expected.quantize(Decimal(".01"))))
        for row, source in zip(result["items"], self.items):
            self.assertEqual(row["id"], source["id"])
            self.assertEqual(row["mass_source"], "user_input")
            self.assertTrue(row["sources"])
            self.assertTrue(row["reference_foods"])

    def test_unconfirmed_missing_duplicate_or_invalid_items_are_rejected(self):
        first = self.items[0]
        cases = [None, [], [first] * 13, [first, first], [None],
                 [{**first, "confirmed": False}], [{**first, "confirmed": 1}],
                 [{key: value for key, value in first.items() if key != "confirmed"}],
                 [{**first, "class_name": "unknown"}], [{**first, "id": ""}]]
        cases.extend([{**first, "grams": grams}] for grams in (0, -1, 5001, True, "100", float("nan"), float("inf"), 10 ** 400))
        for items in cases:
            with self.subTest(items=items), self.assertRaises(ValueError):
                self.app.estimate_meal({"items": items})

    def test_same_food_may_have_separate_confirmed_portions(self):
        result = self.app.estimate_meal({"items": [self.items[0], {**self.items[0], "id": "second-portion"}]})
        self.assertEqual(result["grams"], 250.6)

    def test_multiple_visible_regions_share_one_user_entered_portion(self):
        item = {**self.items[0], "grams": 100, "region_ids": ["waffle1", "waffle2", "waffle3"]}
        result = self.app.estimate_meal({"items": [item]})
        single = self.app.estimate({"class_name": "waffles", "grams": 100})
        self.assertEqual(result["grams"], 100)
        self.assertEqual(result["estimated_count"], 1)
        self.assertEqual(result["items"][0]["region_ids"], item["region_ids"])
        self.assertEqual(result["kcal_low"], single["kcal_low"])
        self.assertEqual(result["kcal_high"], single["kcal_high"])
        self.assertFalse(result["is_partial"])

    def test_region_ownership_is_unique_across_estimated_and_excluded_portions(self):
        first = {**self.items[0], "region_ids": ["region1"]}
        bad = [[first, {**self.items[1], "region_ids": ["region1"]}],
               [first, {"id": "other", "region_ids": ["region1"], "status": "excluded", "reason": "不支持"}],
               [{**first, "region_ids": ["region1", "region1"]}],
               [{**first, "region_ids": "region1"}],
               [{**first, "region_ids": [None]}],
               [{**first, "region_ids": [str(i) for i in range(13)]}]]
        for items in bad:
            with self.subTest(items=items), self.assertRaises(ValueError):
                self.app.estimate_meal({"items": items})
        # Equal classes are valid when they refer to genuinely separate portions.
        result = self.app.estimate_meal({"items": [first, {**first, "id": "other", "region_ids": ["region2"]}]})
        self.assertEqual(result["grams"], 250.6)

    def test_unknown_food_remains_visible_without_invented_zero_calories(self):
        excluded = {"id": "unknown", "status": "excluded", "reason": "当前类别不支持", "region_ids": ["unknown-region"]}
        result = self.app.estimate_meal({"items": [self.items[0], excluded]})
        self.assertEqual(result["estimated_count"], 1)
        self.assertEqual(result["excluded_count"], 1)
        self.assertTrue(result["is_partial"])
        self.assertEqual(result["excluded"], [excluded])
        self.assertEqual(result["grams"], self.items[0]["grams"])
        self.assertNotIn("kcal_low", result["excluded"][0])
        self.assertNotIn("sources", result["excluded"][0])
        empty = self.app.estimate_meal({"items": [excluded]})
        self.assertEqual(empty["items"], [])
        self.assertEqual(empty["estimated_count"], 0)
        for key in ("grams", "kcal_low", "kcal_high"):
            self.assertIsNone(empty[key])
        self.assertIn("不是零热量", empty["note"])
        for reason in (None, "", "  ", True, "x" * 201):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.app.estimate_meal({"items": [{**excluded, "reason": reason}]})
        with self.assertRaises(ValueError):
            self.app.estimate_meal({"items": [{**self.items[0], "status": "unexpected"}]})

    def test_not_eaten_is_separate_from_unknown_and_cannot_carry_positive_intake(self):
        skipped = {"id": "left-on-plate", "region_ids": ["untouched"], "status": "excluded", "reason": "not_eaten"}
        pending = {"id": "waiting", "status": "excluded", "reason": "pending_weighing"}
        ordinary = self.app.estimate_meal({"items": [self.items[0]]})
        result = self.app.estimate_meal({"items": [self.items[0], skipped]})
        self.assertEqual(result["not_eaten"], [{**skipped, "grams": 0}])
        self.assertEqual(result["not_eaten_count"], 1)
        self.assertFalse(result["is_partial"])
        self.assertEqual(result["excluded_count"], 0)
        for key in ("items", "grams", "kcal_low", "kcal_high"):
            self.assertEqual(result[key], ordinary[key])
        partial = self.app.estimate_meal({"items": [self.items[0], skipped, pending]})
        self.assertTrue(partial["is_partial"])
        self.assertEqual(partial["not_eaten_count"], partial["excluded_count"])
        empty = self.app.estimate_meal({"items": [skipped]})
        self.assertFalse(empty["is_partial"])
        self.assertIsNone(empty["grams"])
        self.assertIsNone(empty["kcal_low"])
        self.assertIn("没有食用记录", empty["note"])
        for invalid in (1, -2, True, "0"):
            with self.subTest(grams=invalid), self.assertRaises(ValueError):
                self.app.estimate_meal({"items": [{**skipped, "grams": invalid}]})

    def test_local_meal_endpoint_and_invalid_region_requests(self):
        app = protocol_app()
        server = create_server(app, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)
            self.assertTrue(info["capabilities"]["automatic_food_detection"])
            def request(route, payload, token=info["token"]):
                return urllib.request.Request(url + route, data=json.dumps(payload).encode(),
                                              headers={"X-Food-Token": token})
            with urllib.request.urlopen(request("/api/estimate-meal", {"items": self.items})) as response:
                self.assertEqual(json.load(response)["grams"], 179)
            for req, code in ((request("/api/estimate-meal", {"items": self.items}, "wrong"), 403),
                              (request("/api/estimate-meal", {"items": [{**self.items[0], "confirmed": False}]}), 400),
                              (request("/api/predict", {"image": encode(Image.new("RGB", (100, 100))), "regions": []}), 400),
                              (request("/api/predict", {"image": oversized_png_header(), "regions": [rectangle()]}), 400),
                              (request("/api/estimate", {"class_name": "pizza", "grams": 10 ** 400}), 400)):
                with self.subTest(code=code), self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(req)
                self.assertEqual(caught.exception.code, code)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
