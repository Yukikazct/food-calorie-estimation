"""Integration and ranking contracts for the calibrated single-dish router."""
import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

from foodcal.single_dish import combine, dish_key, load_gate
from foodcal.web import FoodApp


def choices(ids, names, scores):
    return [{"class_name": key, "name_zh": name, "probability": score}
            for key, name, score in zip(ids, names, scores, strict=True)]


class SingleDishTests(unittest.TestCase):
    def setUp(self):
        self.course = choices(["pizza", "spaghetti_bolognese", "fried_rice"],
                              ["披萨", "肉酱意大利面", "炒饭"], [.97, .02, .01])
        self.chinese = choices(["vireo_023", "vireo_169", "vireo_148"],
                               ["麻婆豆腐", "意式肉酱面", "扬州炒饭"], [.86, .06, .03])
        gate = load_gate()
        self.sha = gate["checkpoint_sha256"]
        self.cn_sha = gate["chinese_sha256"]
        self.branches = {"food101": self.course, "chinese": self.chinese}

    def test_frozen_gate_preserves_scores_and_deduplicates_exact_dishes_only(self):
        output = combine(self.branches, self.sha, self.cn_sha)
        self.assertEqual(output["routing"]["preferred_profile"], "food101")
        self.assertEqual(output["predictions"][0], {**self.course[0], "model_profile": "food101"})
        ids = [dish_key(row["class_name"]) for row in output["predictions"]]
        self.assertEqual(ids.count("spaghetti_bolognese"), 1)
        self.assertIn("fried_rice", ids)
        self.assertIn("vireo_148", ids)
        self.assertTrue(output["needs_review"])

    def test_unknown_checkpoint_and_missing_chinese_identity_stay_uncertain(self):
        for hashes in (("unknown", self.cn_sha), (self.sha, "legacy"), (self.sha, None)):
            with self.subTest(hashes=hashes):
                r = combine(self.branches, *hashes)
                self.assertIsNone(r["routing"]["preferred_profile"])
                self.assertEqual(r["routing"]["status"], "uncertain")
                self.assertEqual({v["model_profile"] for v in r["predictions"]}, {"food101", "chinese"})

    def test_uncertain_candidates_interleave_and_low_course_evidence_selects_chinese(self):
        self.course[0]["probability"] = .22
        self.course[1]["probability"] = .19
        self.chinese[0]["probability"] = .25
        self.chinese[1]["probability"] = .20
        r = combine(self.branches, self.sha, self.cn_sha)
        self.assertEqual(r["routing"]["status"], "uncertain")
        self.assertNotEqual(r["predictions"][0]["model_profile"], r["predictions"][1]["model_profile"])
        self.chinese[0]["probability"] = .94
        self.chinese[1]["probability"] = .03
        r = combine(self.branches, self.sha, self.cn_sha)
        self.assertEqual(r["routing"]["preferred_profile"], "chinese")
        self.assertEqual(r["predictions"][0]["class_name"], self.chinese[0]["class_name"])

    def test_agreement_on_gyoza_across_different_display_names(self):
        self.course[0].update(class_name="gyoza", name_zh="煎饺")
        self.chinese[0].update(class_name="vireo_128", name_zh="锅贴")
        r = combine(self.branches, self.sha, self.cn_sha)
        self.assertEqual(sum(dish_key(p["class_name"]) == "gyoza" for p in r["predictions"]), 1)
        self.assertEqual(dish_key(r["predictions"][0]["class_name"]), "gyoza")

    def test_one_available_branch_skips_gate(self):
        for name, entries in self.branches.items():
            with self.subTest(name=name):
                output = combine({name: entries}, None, None)
                self.assertEqual(output["routing"], {"status": "partial", "preferred_profile": name,
                                                     "available_profiles": [name]})
                self.assertEqual(output["predictions"][0], {**entries[0], "model_profile": name})

    def test_unavailable_or_failed_model_returns_explicit_partial_result(self):
        app = FoodApp(checkpoint="models/missing-test-fixture.pt", device="cpu")
        photo = io.BytesIO()
        Image.new("RGB", (150, 100)).save(photo, "PNG")
        payload = {"image": base64.b64encode(photo.getvalue()).decode(), "profile": "auto"}
        with patch.object(app, "model", object()), patch.object(app, "chinese_classifier") as cn, \
             patch.object(app, "_classify_images", side_effect=RuntimeError("unavailable")), \
             patch.object(app, "_classify_chinese_images", return_value=[self.chinese]):
            cn.available = True
            result = app.predict(payload)
            self.assertEqual(result["routing"], {"status": "partial", "preferred_profile": "chinese",
                                                 "available_profiles": ["chinese"]})
            self.assertEqual(result["profile"], "auto")
            self.assertEqual(result["predictions"][0]["model_profile"], "chinese")
            with self.assertRaises(ValueError):
                app.detect(payload)
