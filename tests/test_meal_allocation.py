from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from foodcal.meal_allocation import allocate_meal, conditional_masses, read_model, rounded_ticks


class WeighedMealAllocationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": str(i), "class_name": "food_" + str(i)} for i in range(4)]
        self.model = {"scopes": ["4/1"], "arm": {"context": False, "power": 1},
                      "foods": {r["class_name"]: {"median": g, "spread": s}
                                for r, g, s in zip(self.rows, [80, 60, 40, 20], [30, 15, 8, 3])}}

    def test_exact_residual_preserves_supplied_grams_and_works_without_model(self):
        rows = [{"id": "left", "class_name": "自定义菜", "measured_grams": 100.01},
                {"id": "right", "class_name": "自定义菜"}]
        result = allocate_meal(173.33, rows, complete=True)
        self.assertEqual([r["grams"] for r in result["items"]], [100.01, 73.32])
        self.assertEqual([r["method"] for r in result["items"]], ["weighed", "net_difference"])
        self.assertIsNone(result["source"])
        self.assertNotIn("grams", rows[1])

    def test_all_estimated_items_sum_to_exact_residual_and_input_is_immutable(self):
        self.rows[1]["measured_grams"] = 65.02
        original = deepcopy(self.rows)
        result = allocate_meal(226.39, self.rows, complete=True, model=self.model)
        self.assertTrue(result["available"])
        self.assertEqual(sum(round(r["grams"]*100) for r in result["items"]), 22639)
        self.assertEqual(result["items"][1]["grams"], 65.02)
        self.assertEqual(result["items"][1]["method"], "weighed")
        self.assertEqual(result["items"][0]["method"], "conditional_menu")
        self.assertEqual(self.rows, original)

    def test_abstains_for_unvalidated_scope_unseen_recipe_duplicate_or_extreme_remaining_weight(self):
        self.assertFalse(allocate_meal(200, self.rows, complete=True, model=self.model)["available"])
        self.rows[0]["measured_grams"] = 80
        for value in ("food_0", "unseen"):
            self.rows[1]["class_name"] = value
            result = allocate_meal(200, self.rows, complete=True, model=self.model)
            self.assertFalse(result["available"])
            self.assertEqual(result["items"], [])
            self.assertEqual(result["total_grams"], 200)
        self.rows[1]["class_name"] = "food_1"
        self.assertFalse(allocate_meal(3000, self.rows, complete=True, model=self.model)["available"])

    def test_validation_denominators_follow_the_number_of_supplied_dishes(self):
        self.model["validation"] = {
            "participants": 12, "four_dish_meals": 90, "covered_four_dish_meals": 80,
            "by_weighed_count": {"1": {"participants": 10, "distinct_meals": 72,
                                       "mae_g": 15.0, "p90_absolute_error_g": 31.5}},
        }
        self.rows[0]["measured_grams"] = 80
        result = allocate_meal(200, self.rows, complete=True, model=self.model)
        self.assertEqual(result["validation"]["participants"], 10)
        self.assertEqual(result["validation"]["covered_four_dish_meals"], 72)
        self.assertEqual(result["validation"]["four_dish_meals"], 90)

    def test_rejects_incomplete_or_inconsistent_weighings(self):
        for total in (True, 0, -1, 1.234, float("inf"), float("nan"), 5001):
            with self.subTest(total=total), self.assertRaises(ValueError):
                allocate_meal(total, self.rows, complete=True, model=self.model)
        with self.assertRaises(ValueError):
            allocate_meal(200, self.rows, complete=False, model=self.model)
        self.rows[1]["measured_grams"] = 200
        with self.assertRaises(ValueError):
            allocate_meal(200, self.rows, complete=True, model=self.model)
        self.rows[1]["measured_grams"] = False
        with self.assertRaises(ValueError):
            allocate_meal(200, self.rows, complete=True, model=self.model)
        self.rows[1]["measured_grams"] = 100
        self.rows[1]["id"] = self.rows[0]["id"]
        with self.assertRaises(ValueError):
            allocate_meal(200, self.rows, complete=True, model=self.model)

    def test_large_negative_adjustment_keeps_every_estimate_positive(self):
        foods = ["a", "b", "c"]
        stats = {code: {"median": 100, "spread": spread} for code, spread in zip(foods, [1, 2, 100])}
        estimates = conditional_masses(foods, foods, 50, stats, {"context": False, "power": 2})
        ticks = rounded_ticks(estimates, 5000)
        self.assertEqual(sum(ticks), 5000)
        self.assertGreaterEqual(min(ticks), 1)

    def test_absent_release_model_allows_arithmetic_only(self):
        with TemporaryDirectory() as temp:
            self.assertIsNone(read_model(Path(temp)/"absent.json"))


if __name__ == "__main__":
    unittest.main()
