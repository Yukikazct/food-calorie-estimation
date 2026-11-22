"""Component-model scope and conservation contracts; fixtures are not results."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from foodcal.components import (ARCHITECTURE, TARGET_SCOPE, ComponentMassEstimator,
                                load_component_checkpoint, rounded_allocation, share_head)
from foodcal.mass import ARCHITECTURE as MASS_ARCHITECTURE, PREPROCESSING, MassNetwork
from foodcal.runtime import file_sha256


class ComponentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="food-components-test-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.total_path, self.path = self.root / "total.pt", self.root / "components.pt"
        total = MassNetwork(0)
        with torch.no_grad():
            total.head.weight.zero_(); total.head.bias.zero_()
            total.target_mean.fill_(math.log(100.))
        torch.save({"format": "foodcal-mass-regressor", "version": 1, "trained": True,
                    "architecture": MASS_ARCHITECTURE, "hidden": 0, "target_scope": "meal_total",
                    "preprocessing": deepcopy(PREPROCESSING), "target_transform": "standardized_log_grams",
                    "validation": {"count": 2, "mae_grams": 20.}, "manifest_sha256": "a" * 64,
                    "training": {"scope": "Artificial fixture only"}, "state_dict": total.state_dict()}, self.total_path)

    def fixture(self, shares=(.3, .6, .1)):
        head = share_head(3)
        with torch.no_grad():
            head.weight.zero_(); head.bias.copy_(torch.tensor(shares).log())
        return {"format": "foodcal-component-mass", "version": 1, "trained": True,
                "architecture": ARCHITECTURE, "hidden": 0, "target_scope": TARGET_SCOPE,
                "share_target": "measured_group_mass_over_component_mass_sum",
                "food_groups": [{"id": "rice", "name_zh": "米饭"},
                                {"id": "vegetables", "name_zh": "蔬菜"}, {"id": "other", "name_zh": "其他"}],
                "display_share_threshold": .2, "records_sha256": "a" * 64,
                "taxonomy_sha256": "b" * 64, "features_sha256": "c" * 64,
                "total_checkpoint_sha256": file_sha256(self.total_path),
                "train_mean_shares": [.2, .5, .3],
                "validation": {"count": 2, "group_l1_mae_grams": 20.,
                               "train_mean_share_baseline_group_l1_mae_grams": 30.},
                "training": {"test_used_for_selection": False, "scope": "Artificial fixture only"},
                "head_state_dict": head.state_dict()}

    def estimator(self):
        return ComponentMassEstimator(self.path, total_checkpoint=self.total_path)

    def test_missing_model_never_returns_default_allocation(self):
        model = self.estimator()
        self.assertFalse(model.available)
        with self.assertRaisesRegex(RuntimeError, "加载失败"):
            model.estimate(Image.new("RGB", (40, 30)))
        self.assertIsNone(model.model)

    def test_component_checkpoint_does_not_accept_dish_scope_or_untrained_weights(self):
        for changes in ({"trained": False}, {"target_scope": "per_dish"},
                        {"share_target": "box_area"}, {"display_share_threshold": 0.},
                        {"food_groups": [{"id": "rice", "name_zh": "米饭"}]},
                        {"total_checkpoint_sha256": "d" * 64},
                        {"training": {"test_used_for_selection": True}}):
            with self.subTest(changes=changes):
                torch.save({**self.fixture(), **changes}, self.path)
                with self.assertRaises(ValueError):
                    load_component_checkpoint(self.path, self.total_path)

    def test_failed_baseline_gate_prevents_web_estimates_but_allows_explicit_audit(self):
        payload = self.fixture()
        payload["validation"]["group_l1_mae_grams"] = 40.
        torch.save(payload, self.path)
        with self.assertRaisesRegex(ValueError, "未优于"):
            load_component_checkpoint(self.path, self.total_path)
        audited, _ = load_component_checkpoint(self.path, self.total_path, require_improvement=False)
        self.assertIsNotNone(audited)

    def test_one_backbone_pass_produces_group_totals_without_portion_ids(self):
        torch.save(self.fixture(), self.path)
        model = self.estimator(); model._load()
        with patch.object(model.model.total_model, "extract", wraps=model.model.total_model.extract) as extract:
            result = model.estimate(Image.new("RGBA", (80, 40)))
        extract.assert_called_once()
        self.assertEqual(result["target_scope"], "ingredient_group_totals")
        self.assertEqual(result["mass_source"], "model_prediction")
        self.assertEqual([(row["id"], row["grams_estimate"]) for row in result["groups"]],
                         [("rice", 30.), ("vegetables", 60.)])
        self.assertEqual(result["residual_grams_estimate"], 10.)
        self.assertEqual(result["total_grams_estimate"], 100.)
        self.assertNotIn("items", result)
        self.assertFalse(model.metadata["per_dish_mass_available"])
        self.assertFalse(model.metadata["per_box_mass_available"])

    def test_hidden_groups_and_rounding_preserve_total_exactly(self):
        torch.save(self.fixture((.4996, .4996, .0008)), self.path)
        result = self.estimator().estimate(Image.new("RGB", (40, 40)))
        self.assertAlmostEqual(sum(row["grams_estimate"] for row in result["groups"])
                               + result["residual_grams_estimate"], result["total_grams_estimate"])
        total, counts = rounded_allocation(1.1, [.3333, .3333, .3334])
        self.assertEqual(sum(counts), total)
        self.assertTrue(all(value >= 0 for value in counts))
        for total, shares in ((float("nan"), [.5, .5]), (100, [.5, .6]), (100, [1., -.1]), (0, [.5, .5])):
            with self.assertRaises(ValueError):
                rounded_allocation(total, shares)

    def test_invalid_images_fail_before_loading_and_failed_load_can_retry(self):
        model = self.estimator()
        with patch.object(model, "_load") as load:
            with self.assertRaises(ValueError):
                model.estimate("not an image")
            load.assert_not_called()
        payload = self.fixture(); payload["head_state_dict"]["weight"].fill_(float("nan"))
        torch.save(payload, self.path)
        with self.assertRaises(RuntimeError):
            model.estimate(Image.new("RGB", (40, 40)))
        self.assertEqual(model.state, "failed")
        torch.save(self.fixture(), self.path)
        self.assertEqual(model.estimate(Image.new("RGB", (40, 40)))["total_grams_estimate"], 100.)
        self.assertIsNone(model.load_error)


if __name__ == "__main__":
    unittest.main()
