from pathlib import Path
import unittest

from foodcal.nutrition import estimate_calories, load_nutrition
from foodcal.recipe import recipe_energy


class RecipeIngredientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.data = load_nutrition(root / "data/recipe_ingredients.json")

    def test_every_item_cites_its_original_row_or_nutrient_record(self):
        entries = self.data["entries"]
        self.assertEqual(len(entries), 64)
        self.assertEqual(len({item["name_zh"] for item in entries.values()}), len(entries))
        for key, item in entries.items():
            with self.subTest(key=key):
                evidence, = item["references"]
                self.assertEqual(evidence["basis_grams"], 100)
                self.assertEqual(evidence["nutrient_unit"], "KCAL")
                self.assertEqual(item["kcal_per_100g_low"], item["kcal_per_100g_high"])
                self.assertEqual(item["kcal_per_100g_low"], evidence["kcal_per_100g"])
                self.assertIn(evidence["url"], item["source_urls"])
                if key.startswith("ingredient_fdc_"):
                    self.assertEqual(key, f"ingredient_fdc_{evidence['fdc_id']}")
                    self.assertRegex(evidence["ndb_number"], r"^[0-9]{5}$")
                    self.assertEqual(evidence["nutrient_id"], 1008)
                    self.assertIsInstance(evidence["energy_record_id"], int)
                else:
                    self.assertTrue(key.startswith("ingredient_cfs_"))
                    self.assertEqual(evidence["source_sheet"], "简")
                    self.assertEqual(evidence["energy_cell"], f"E{evidence['source_row']}")

    def test_raw_and_cooked_weights_have_separate_energy_values(self):
        pairs = [
            (169756, 365, 169757, 130),  # unfortified long-grain white rice
            (169755, 384, 168926, 138),  # unfortified egg noodles
            (169742, 364, 168914, 108),  # rice noodles
            (171077, 120, 171477, 165),  # raw and roasted chicken breast
        ]
        for raw_id, raw_energy, cooked_id, cooked_energy in pairs:
            with self.subTest(raw_id=raw_id, cooked_id=cooked_id):
                raw = estimate_calories(self.data, f"ingredient_fdc_{raw_id}", 100)
                cooked = estimate_calories(self.data, f"ingredient_fdc_{cooked_id}", 100)
                self.assertEqual(raw["kcal_low"], raw_energy)
                self.assertEqual(cooked["kcal_low"], cooked_energy)
                self.assertRegex(raw["name_zh"], "生|干")
                self.assertRegex(cooked["name_zh"], "熟")

    def test_plain_and_sweetened_beverages_keep_their_own_reference(self):
        entries = self.data["entries"]
        expected = {171890: 1, 171891: 9, 171917: 1, 173227: 1, 172217: 61, 174852: 42, 168746: 43}
        for source_id, energy in expected.items():
            with self.subTest(source_id=source_id):
                identifier = f"ingredient_fdc_{source_id}"
                self.assertEqual(entries[identifier]["category"], "饮品")
                self.assertEqual(estimate_calories(self.data, identifier, 100)["kcal_low"], energy)

    def test_fpb_menu_references_preserve_named_preparation_and_source_identity(self):
        variants = (
            ("ingredient_cfs_butter", 740, "energy_cell", "E92", "乳制牛油"),
            ("ingredient_cfs_croissant", 440, "energy_cell", "E58", "原味可颂"),
            ("ingredient_fdc_168556", 101, "ndb_number", "11935", "番茄沙司"),
            ("ingredient_fdc_169640", 304, "ndb_number", "19296", "蜂蜜"),
            ("ingredient_fdc_173941", 241, "ndb_number", "09032", "未炖煮"),
            ("ingredient_fdc_168165", 299, "ndb_number", "09298", "无籽"),
            ("ingredient_fdc_170187", 654, "ndb_number", "12155", "普通核桃仁（去壳）"),
            ("ingredient_fdc_170567", 579, "ndb_number", "12061", "原味扁桃仁（去壳）"),
        )
        for food, energy, provenance_key, provenance, name in variants:
            with self.subTest(food=food):
                item = self.data["entries"][food]
                reference, = item["references"]
                self.assertIn(name, item["name_zh"])
                self.assertEqual(reference[provenance_key], provenance)
                self.assertEqual(estimate_calories(self.data, food, 100)["kcal_low"], energy)
        self.assertNotIn("杏仁", self.data["entries"]["ingredient_fdc_170567"]["search_names"])

    def test_mixed_source_recipe_uses_each_ingredient_and_cooked_batch_yield(self):
        recipe = {"name": "鸡蛋薄饼", "yield_grams": 240, "ingredients": [
            {"class_name": "ingredient_fdc_169761", "grams": 100},
            {"class_name": "ingredient_cfs_peanut_oil", "grams": 10},
            {"class_name": "ingredient_fdc_171287", "grams": 50},
            {"class_name": "ingredient_fdc_169655", "grams": 20},
        ]}
        result, _ = recipe_energy(self.data, "recipe_" + "1" * 32, recipe, 120)
        self.assertEqual(result["recipe_batch_kcal_low"], 602.9)
        self.assertEqual(result["kcal_low"], 301.45)
        self.assertEqual(result["kcal_high"], 301.45)
        self.assertEqual(len(result["recipe_ingredients"]), 4)
        self.assertTrue(all(item["references"] for item in result["recipe_ingredients"]))


if __name__ == "__main__":
    unittest.main()
