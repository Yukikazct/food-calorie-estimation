import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import study_personal_weighed_history as history


def serving(person, ordinal, grams, food=0):
    identifier = f"{person}_{ordinal:03d}"
    return {"id": identifier, "component": identifier, "person": person, "meal": f"{person}-m{ordinal:03d}",
            "ordinal": ordinal, "food_id": food, "grams": grams}


class TestPersonalWeighedHistory(unittest.TestCase):
    def test_reference_is_fixed_at_earliest_real_meals(self):
        observations = [serving("g001", i, g) for i, g in [(6, 800.), (1, 100.), (4, 120.), (8, 130.)]]
        priors = {0: {"median_g": 90.}}
        one = history.predictions(observations, 1, priors, alpha=1.)
        two = history.predictions(observations, 2, priors, alpha=1.)
        self.assertEqual([row["estimate_g"] for row in one], [100., 100., 100.])
        self.assertEqual([row["estimate_g"] for row in two], [110., 110.])
        self.assertEqual(two[-1]["ref_meals"], ["g001-m001", "g001-m004"])

    def test_different_people_or_dishes_never_share_history(self):
        rows = [serving("g001", 1, 120.), serving("g002", 2, 160.), serving("g001", 3, 150., food=15)]
        self.assertEqual(list(history.fixed_history(rows, 1, {0: {}, 15: {}})), [])

    def test_duplicate_target_meal_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "More than one capture"):
            list(history.fixed_history([serving("g001", 1, 120.), serving("g001", 1, 99.)], 1, {0: {}}))

    def test_repeated_foreground_component_is_rejected(self):
        ref, new = serving("g001", 2, 90.), serving("g001", 3, 89.)
        new["component"] = ref["component"]
        with self.assertRaisesRegex(ValueError, "foreground"):
            list(history.fixed_history([new, ref], 1, {0: {}}))

    def test_unapproved_weight_record_is_never_decoded(self):
        kept = {"id": "000002", "patient_group": "g002", "grams": 80.}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            text = json.dumps([{"id": "000001", "grams": 1.}, kept], indent=2)
            path.write_text(text.replace('"grams": 1.0', '"grams": IRRECOGNIZABLE'))
            with patch.object(history, "PHOTOS", path):
                self.assertEqual(list(history.allowed_photos({"000002"})), [kept])

    def test_conflicting_role_components_are_rejected(self):
        first = serving("g001", 3, 90.)
        second = serving("g002", 1, 100.)
        second["component"] = first["component"]
        with self.assertRaisesRegex(ValueError, "component"):
            history.verify_disjoint({"train": [first], "development": [second]})

    def test_personal_weight_fit_is_bounded_and_requires_population_support(self):
        rows = [serving(f"g{p:03d}", t, 100. + 50 * p + t) for p in range(4) for t in range(4)]
        fit = history.fit_history_weight(rows, 1)
        self.assertEqual(fit["training_people"], 4)
        self.assertEqual(fit["training_queries"], 12)
        self.assertGreaterEqual(fit["alpha"], 0.)
        self.assertLessEqual(fit["alpha"], 1.)
        self.assertEqual(history.fit_history_weight(rows[:4], 1)["training_queries"], 0)


if __name__ == "__main__":
    unittest.main()
