import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("prepare_components", Path(__file__).resolve().parents[1] / "scripts/prepare_food_components.py")
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


class IngredientTargetTests(unittest.TestCase):
    def test_seven_column_grams_and_duplicate_aggregation(self):
        raw = b'dish_1,100,21,0,0,0,ingr_1,white rice,10,999,0,0,0,ingr_1,white rice,11,888,0,0,0\n'
        record = PREP.parse_ingredients(raw)['dish_1']
        taxonomy = PREP.build_taxonomy([record])
        masses, unknown = PREP.group_masses(record, taxonomy)
        self.assertEqual(sum(masses), 21)
        self.assertEqual(masses[0], 21)
        self.assertEqual(unknown, [])

    def test_unknown_test_id_stays_other_and_names_exact(self):
        train = {'ingredients': [{'id': 'ingr_1', 'name': 'chicken', 'grams': 12}]}
        taxonomy = PREP.build_taxonomy([train])
        record = {'ingredients': [{'id': 'ingr_2', 'name': 'chicken', 'grams': 18}]}
        masses, unknown = PREP.group_masses(record, taxonomy)
        self.assertEqual(masses[-1], 18)
        self.assertEqual(unknown, ['ingr_2'])
        salad = {'ingredients': [{'id': 'ingr_3', 'name': 'chicken salad', 'grams': 20}]}
        taxonomy = PREP.build_taxonomy([salad])
        self.assertEqual(taxonomy['ingredient_mapping']['ingr_3']['group_id'], 'mixed_prepared')

    def test_reject_invalid_measured_mass_and_name_conflict(self):
        with self.assertRaises(ValueError):
            PREP.parse_ingredients(b'dish_1,100,21,0,0,0,ingr_1,chicken,nan,0,0,0,0\n')
        with self.assertRaises(ValueError):
            PREP.parse_ingredients(b'dish_1,100,nan,0,0,0,ingr_1,chicken,21,0,0,0,0\n')
        taxonomy = PREP.build_taxonomy([{'ingredients': [{'id': 'ingr_1', 'name': 'tofu', 'grams': 10}]}])
        with self.assertRaises(ValueError):
            PREP.group_masses({'ingredients': [{'id': 'ingr_1', 'name': 'beef', 'grams': 10}]}, taxonomy)


if __name__ == '__main__':
    unittest.main()
