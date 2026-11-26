import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.score_market_photo_comparison import ROUTE, load_submission, score


def dish(name, **weights):
    return {"name": name, "weights_g": weights}


def processed(*items):
    return {"status": "processed", "items": list(items)}


def product(name, observations):
    return {"product": name, "observations": observations}


class MarketPhotoComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cases = {
            case_id: {"reference_rice_grams": grams, "image_sha256": f"fixture-{case_id}"}
            for case_id, grams in {"a": 100, "b": 120, "c": 140, "d": 160, "e": 180, "zero": 0}.items()
        }

    def test_missing_and_unsupported_inputs_do_not_become_negative_outputs(self):
        observations = {
            "a": processed(dish(" 白米飯 ", single_rgb_auto=90)),
            "b": processed(dish("米饭", default=130, manual=120)),
            "c": {"status": "input_unsupported"},
            "d": {"status": "processing_failed"},
            "zero": {"status": "input_unsupported"},
        }
        result = score(self.cases, [{"product": "fixture", "observations": observations}])["products"]["fixture"]
        self.assertEqual(result["status_counts"], {"processed": 2, "input_unsupported": 2,
                                                   "processing_failed": 1, "not_tested": 1})
        auto = result["by_weight_basis"]["single_rgb_auto"]
        self.assertEqual(auto["positive_unique_over_planned"]["denominator"], 5)
        self.assertEqual(auto["positive_unique_over_processed"]["fraction"], .5)
        self.assertEqual(auto["positive_no_weight_case_ids"], ["b"])
        self.assertIsNone(auto["negative_false_weight_over_processed"]["fraction"])
        self.assertEqual(result["by_weight_basis"]["default"]["positive_matched_errors"]["mae_g"], 10)
        self.assertEqual(result["by_weight_basis"]["manual"]["positive_matched_errors"]["mae_g"], 0)

    def test_paired_errors_use_intersection_and_zero_false_alarm_counts_ambiguity(self):
        left = {"a": processed(dish("米饭", single_rgb_auto=90)),
                "b": processed(dish("rice", single_rgb_auto=140)),
                "c": processed(dish("rice", single_rgb_auto=80), dish("plain rice", single_rgb_auto=60)),
                "zero": processed(dish("rice", single_rgb_auto=50), dish("white rice", single_rgb_auto=20))}
        right = {"a": processed(dish("rice", single_rgb_auto=120)),
                 "c": processed(dish("rice", single_rgb_auto=120)),
                 "d": processed(dish("rice", default=160)),
                 "zero": processed(dish("fried rice", single_rgb_auto=70))}
        report = score(self.cases, [product("left fixture", left), product("right fixture", right)])
        paired = report["paired_single_rgb_automatic"][0]
        self.assertEqual(paired["common_case_ids"], ["a"])
        self.assertEqual(paired["errors"]["left fixture"]["mae_g"], 10)
        self.assertEqual(paired["errors"]["right fixture"]["mae_g"], 20)
        results = report["products"]
        left_auto = results["left fixture"]["by_weight_basis"]["single_rgb_auto"]
        right_auto = results["right fixture"]["by_weight_basis"]["single_rgb_auto"]
        self.assertEqual(left_auto["positive_ambiguous_case_ids"], ["c"])
        self.assertEqual(left_auto["negative_false_weight_over_processed"]["fraction"], 1)
        self.assertEqual(right_auto["negative_false_weight_over_processed"]["fraction"], 0)
        empty_pair = score(self.cases, [product("left fixture", left), product("empty fixture", {})])
        self.assertIsNone(empty_pair["paired_single_rgb_automatic"][0]["errors"]["left fixture"]["mae_g"])

    def test_submission_rejects_synthetic_or_mismatched_records(self):
        record = {"schema_version": 1, "record_kind": "observed_product", "capture_route": ROUTE,
                  "worklist_sha256": "worklist fixture", "product": "test only", "version": "1", "platform": "test",
                  "cases": [{"case_id": "a", "image_sha256": "fixture-a", "evidence": "test only", "status": "processed",
                             "items": [dish("rice", unknown=100)]}]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test_only.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(load_submission(path, self.cases, "worklist fixture")["product"], "test only")
            for patch in ({"record_kind": "synthetic_fixture"}, {"capture_route": "multi_view"},
                          {"worklist_sha256": "changed"}, {"cases": [dict(record["cases"][0], image_sha256="other")]}):
                with self.subTest(patch=patch):
                    path.write_text(json.dumps({**record, **patch}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_submission(path, self.cases, "worklist fixture")
