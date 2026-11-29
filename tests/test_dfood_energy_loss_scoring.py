import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from score_dfood_energy_loss import digest, require_development_gate, score_predictions, seal_predictions


class EnergyLossScoringTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.menu = self.root / "menu.json"
        self.menu.write_text(json.dumps([
            {"id": 0, "name": "rice", "kcal_per_100g": 100.0},
            {"id": 2, "name": "pork", "kcal_per_100g": 300.0},
        ]), encoding="utf-8")
        self.provenance = {"weights": "unchanged"}
        self.development = self.root / "development"
        self.heldout = self.root / "heldout"
        self.development_rows = [self.forecast("development", "p1"), self.forecast("calibration", "p2")]
        self.truth = self.root / "evaluation_truth.json"

    def forecast(self, role, person):
        path = self.root / f"{person}.png"
        path.write_bytes(person.encode())
        return {
            "role": role, "person": person, "photo": person, "meal": f"{person}-1",
            "image_path": str(path), "image_sha256": digest(path),
            "proposals": {
                "baseline": [{"food_id": 2, "estimated_g": 30.0}],
                "energy_weighted": [{"food_id": 0, "estimated_g": 100.0}],
            },
        }

    def write_truth(self, path, rows):
        path.write_text(json.dumps([
            {"id": r["photo"], "patient_group": r["person"], "portions": [
                {"food_id": 0, "grams": 100.0},
            ]} for r in rows
        ]), encoding="utf-8")

    def seal_development(self):
        seal_predictions(
            self.development, self.development_rows, self.provenance,
            menu=self.menu, truth=self.truth,
            expected={"development": (1, 1, 1), "calibration": (1, 1, 1)},
        )

    def test_totals_distinguish_missed_and_extra_from_meal_error(self):
        self.seal_development()
        self.write_truth(self.truth, self.development_rows)
        report = score_predictions(self.development)
        cohort = report["cohorts"]["development"]
        self.assertTrue(report["eligible"])
        base = cohort["metrics"]["baseline"]
        self.assertEqual(base["inclusive_g"], 130)
        self.assertEqual(base["missed_kcal"], 100)
        self.assertEqual(base["extra_kcal"], 90)
        self.assertEqual(base["meal_mae_kcal"], 10)
        difference = cohort["paired_weighted_minus_baseline_95"]["meal_mae_kcal"]
        self.assertEqual(difference["ci95"], [-10, -10])
        self.assertTrue((self.development / "per_meal.csv").is_file())
        self.assertEqual(len(report["examples"]["recovered_dish"]), 2)

    def test_heldout_requires_both_development_cohorts_to_pass(self):
        self.development_rows[1]["proposals"]["energy_weighted"] = []
        self.seal_development()
        self.write_truth(self.truth, self.development_rows)
        report = score_predictions(self.development)
        self.assertFalse(report["eligible"])
        with self.assertRaisesRegex(ValueError, "Both development and calibration"):
            require_development_gate(self.development, self.provenance)

    def test_heldout_checks_provenance_and_cohort_disjointness(self):
        self.seal_development()
        self.write_truth(self.truth, self.development_rows)
        score_predictions(self.development)
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            require_development_gate(self.development, {"weights": "other"})
        held_truth = self.root / "heldout_truth.json"
        with self.assertRaisesRegex(ValueError, "cohorts share"):
            seal_predictions(
                self.heldout, [self.forecast("heldout", "p1")], self.provenance,
                phase="heldout", development=self.development,
                menu=self.menu, truth=held_truth, expected={"heldout": (1, 1, 1)},
            )
        independent = [self.forecast("heldout", "p3")]
        seal_predictions(
            self.heldout, independent, self.provenance, phase="heldout", development=self.development,
            menu=self.menu, truth=held_truth, expected={"heldout": (1, 1, 1)},
        )
        self.write_truth(held_truth, independent)
        report = score_predictions(self.heldout, phase="heldout", development=self.development)
        self.assertTrue(report["eligible"])

    def test_score_detects_edits_to_predictions_before_reading_truth(self):
        self.seal_development()
        forecasts = self.development / "predictions.json"
        forecasts.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "match the original lock"):
            score_predictions(self.development)

    def test_fixed_estimates_of_common_dishes_are_enforced(self):
        self.development_rows[0]["proposals"]["energy_weighted"] = [{"food_id": 2, "estimated_g": 31.0}]
        with self.assertRaisesRegex(ValueError, "identical estimates"):
            self.seal_development()
