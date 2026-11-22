"""Nutrition5k mass supervision and group-split contracts, artificial fixtures."""
from copy import deepcopy
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_nutrition5k_mass", ROOT / "scripts/prepare_nutrition5k_mass.py")
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)
VERIFY_SPEC = importlib.util.spec_from_file_location("verify_nutrition5k_mass", ROOT / "scripts/verify_nutrition5k_mass.py")
VERIFY = importlib.util.module_from_spec(VERIFY_SPEC)
VERIFY_SPEC.loader.exec_module(VERIFY)


class Nutrition5kDataTests(unittest.TestCase):
    def test_mass_is_third_metadata_column_not_calories_or_ingredient_mass(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["dish_1556572657", 0, 132.5, 0, 0, 0, "ingr_0001", "test-only", 17])
                writer.writerow(["dish_1556572658", 200, "nan", 1, 2, 3])
            masses, exclusions = DATA.parse_masses([path])
            self.assertEqual(masses, {"dish_1556572657": 132.5})
            self.assertEqual(exclusions[0]["reason"], "invalid_measured_total_mass")

    def test_conflicting_measured_supervision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows([["dish_1556572657", 0, mass, 0, 0, 0] for mass in (100, 101)])
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                DATA.parse_masses([path])

    def test_capture_sessions_conservatively_keep_incremental_scans_together(self):
        ids = ["dish_1556572657", "dish_1556572757", "dish_1556576357", "dish_1556580358"]
        groups = DATA.capture_groups(reversed(ids))
        self.assertEqual(len({groups[x] for x in ids[:3]}), 1)
        self.assertNotEqual(groups[ids[2]], groups[ids[3]])

    def test_validation_is_reproducible_grouped_and_never_reassigns_test(self):
        rows = [{"dish_id": f"dish_{1556572657 + index}", "official_split": "train",
                 "group_id": f"train_group_{index // 2}", "sha256": str(index), "total_mass_grams": index + 100}
                for index in range(12)]
        # A duplicate joins two otherwise distinct capture groups.
        rows[3]["sha256"] = rows[8]["sha256"]
        rows.append({"dish_id": "dish_1556589999", "official_split": "test", "group_id": "test_group", "sha256": "test"})
        first = DATA.assign_validation(deepcopy(rows), seed=42)
        changed_weights = deepcopy(rows)
        for index, row in enumerate(changed_weights):
            row["total_mass_grams"] = 5000 - index
        second = DATA.assign_validation(changed_weights, seed=42)
        self.assertEqual([row["split"] for row in first], [row["split"] for row in second])
        self.assertEqual(first[-1]["split"], "test")
        self.assertEqual(first[3]["split"], first[8]["split"])
        for group in {row["group_id"] for row in first}:
            self.assertEqual(len({row["split"] for row in first if row["group_id"] == group}), 1)
        self.assertEqual({row["split"] for row in first}, {"train", "val", "test"})

    def test_independent_verifier_reproduces_literal_frozen_validation_ids(self):
        rows = [{"dish_id": f"dish_{index:010d}", "source_name": f"images/dish_{index:010d}/rgb.png",
                 "official_split": "train", "group_id": f"group_{index // 2}", "sha256": str(index)}
                for index in range(6)]
        rows.append({"dish_id": "dish_9999999999", "source_name": "test/rgb.png",
                     "official_split": "test", "group_id": "official_test", "sha256": "test"})
        selected = VERIFY.expected_validation_ids(list(reversed(rows)), seed=42, fraction=.2)
        self.assertEqual(selected, {"dish_0000000002", "dish_0000000003"})


if __name__ == "__main__":
    unittest.main()
