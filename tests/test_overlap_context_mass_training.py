import unittest

from scripts.train_overlap_context_mass import OVERLAP, group_safe_priors, select_mass, weights_for


class OverlapContextMassTrainingTests(unittest.TestCase):
    def test_priors_do_not_include_target_capture_group_or_validation(self):
        rows = [{"split": "train", "source_class": "rice", "physical_group_id": group, "measured_grams": grams}
                for group, grams in [("repeated", 100), ("repeated", 100), ("repeated", 100),
                                     ("other", 20), ("other", 30), ("other", 40)]]
        anchors, (overall, classes) = group_safe_priors(rows)
        self.assertEqual(anchors.tolist(), [30., 30., 30., 100., 100., 100.])
        self.assertEqual((overall, classes), (70., {"rice": 70.}))
        with self.assertRaises(ValueError):
            group_safe_priors(rows + [{**rows[0], "split": "val"}])

    def test_overlap_weight_is_applied_after_downweighting_repeated_groups(self):
        rows = [{"source_class": "rice", "physical_group_id": "one"},
                {"source_class": "beans", "physical_group_id": "one"},
                {"source_class": "rice", "physical_group_id": "two"}]
        strata = [(OVERLAP, .3), ("single_box", 0.), ("single_box", 0.)]
        weights = weights_for(rows, strata, class_balance=True, overlap_balance=True).tolist()
        self.assertAlmostEqual(weights[0], 1.)
        self.assertAlmostEqual(weights[1], 2**-.5)
        self.assertAlmostEqual(weights[2], 2**-.5)

    def test_validation_gate_rejects_improvement_that_worsens_overall_mae(self):
        report = {
            "all": {"metrics": {"candidate": {"mae_grams": 30.}, "control": {"mae_grams": 25.}}},
            OVERLAP: {"metrics": {"candidate": {"mae_grams": 9., "group_macro_mae_grams": 12.},
                                   "control": {"mae_grams": 10., "group_macro_mae_grams": 13.}}},
        }
        self.assertFalse(select_mass(report, ["candidate"], ["control"])["baseline_gate_passed_on_validation"])
        report["all"]["metrics"]["candidate"]["mae_grams"] = 25.
        self.assertTrue(select_mass(report, ["candidate"], ["control"])["baseline_gate_passed_on_validation"])
