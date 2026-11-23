"""Packaged-food estimates retain the label and use the reported basis."""

import unittest

from foodcal.web import FoodApp


LABEL_ID = "label_" + "1" * 32
LABEL = {"name": "测试包装食品", "energy": 418.4, "unit": "kJ", "basis_grams": 50, "package_grams": 120}


class PackagedFoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = FoodApp(checkpoint="models/nonexistent-package-label-test.pt")

    def test_kilojoules_per_serving_and_zero_label(self):
        result = self.app.estimate({"class_name": LABEL_ID, "grams": 30, "package_label": LABEL})
        self.assertEqual(result["package_label"], LABEL)
        self.assertEqual(result["range_kind"], "user_package_label")
        self.assertEqual(result["kcal_per_100g_low"], 200)
        self.assertEqual((result["kcal_low"], result["kcal_high"]), (60, 60))
        zero = self.app.estimate({"class_name": LABEL_ID, "grams": 50, "package_label": {**LABEL, "energy": 0}})
        self.assertEqual(zero["kcal_low"], 0)

    def test_meal_combines_package_and_reference_food(self):
        result = self.app.estimate_meal({"items": [
            {"id": "package", "class_name": LABEL_ID, "package_label": LABEL, "grams": 30, "confirmed": True},
            {"id": "rice", "class_name": "dfood_000", "grams": 120, "confirmed": True},
        ]})
        self.assertEqual(result["estimated_count"], 2)
        self.assertEqual(result["grams"], 150)
        self.assertEqual((result["kcal_low"], result["kcal_high"]), (199.2, 199.2))
        self.assertEqual(result["range_kind"], "sum_of_package_labels_and_references")
        self.assertEqual(result["items"][0]["package_label"], LABEL)

    def test_rejects_missing_or_invalid_labels_and_grams(self):
        bad = [
            {"package_label": None}, {"package_label": {**LABEL, "name": " "}},
            {"package_label": {**LABEL, "basis_grams": 0}}, {"package_label": {**LABEL, "unit": "kJ/100mL"}},
            {"package_label": {**LABEL, "energy": True}}, {"package_label": {**LABEL, "energy": float("nan")}},
            {"package_label": {**LABEL, "energy": 99999}},
            {"package_label": {**LABEL, "package_grams": 5001}}, {"grams": True}, {"grams": 5001},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.app.estimate({"class_name": LABEL_ID, "grams": 30, "package_label": LABEL, **change})
        with self.assertRaises(ValueError):
            self.app.estimate_meal({"items": [{"id": "package", "class_name": LABEL_ID, "grams": 30, "confirmed": True}]})

    def test_ordinary_food_keeps_its_published_source(self):
        result = self.app.estimate({"class_name": "dfood_000", "grams": 120, "package_label": LABEL})
        self.assertEqual(result["kcal_low"], 139.2)
        self.assertNotIn("package_label", result)
