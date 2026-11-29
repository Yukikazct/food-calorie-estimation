from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from diagnose_dfood_energy_errors import summarize
    from score_dfood_set_prediction_heldout import evaluate_photo


class EnergyErrorDiagnosticsTests(unittest.TestCase):
    def test_cancellation_and_gram_bands_use_distinct_denominators(self):
        measured = {0: 100, 1: 50, 2: 100}
        proposed = [
            {"food_id": 0, "estimated_g": 110},
            {"food_id": 1, "estimated_g": 30},
            {"food_id": 3, "estimated_g": 65},
        ]
        densities = {0: 1, 1: 2, 2: 1, 3: 2}
        errors = evaluate_photo(measured, proposed, densities)
        row = {"person": "p1", "photo": "img", "weighed": measured,
               "proposals": {"baseline": proposed}, "errors": {"baseline": errors}}
        menu = {code: {"name": str(code), "kcal_per_100g": density * 100} for code, density in densities.items()}
        score = errors | {"meal_mae_kcal": 0}
        result = summarize([row], menu, score, "baseline", supported_codes={0, 1, 3})

        self.assertEqual(result["dish_absolute_kcal_sums"], {"matched_abs": 50, "missed": 100, "extra": 130})
        self.assertEqual(result["absolute_dish_error_cancelled_in_meal_totals_kcal"], 280)
        for counterfactual in result["counterfactuals"].values():
            self.assertEqual(counterfactual["meal_mae_kcal"], 30)
        self.assertEqual(result["by_measured_portion_grams"]["100_to_under_150"]["missed_rate_of_measured"], .5)
        self.assertEqual(result["by_measured_portion_grams"]["50_to_under_100"]["matched_mae_g"], 20)
        self.assertEqual(result["extras_by_predicted_grams"]["50_to_under_100"]["extra"], 1)
        self.assertEqual(result["by_vocabulary_support"]["out_of_fitting_vocabulary"]["missed"], 1)
