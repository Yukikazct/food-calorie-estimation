"""Schema, leakage and metric checks on artificial fixtures, never model scores."""
from copy import deepcopy
import io
import unittest

from PIL import Image

from foodcal.annotations import image_identity, validate_annotation, validate_dataset
from foodcal.detection_metrics import evaluate_detections

CLASSES = ["pizza", "waffles"]


def fixture(complete=True):
    buffer = io.BytesIO()
    Image.new("RGB", (100, 80), "red").save(buffer, "PNG")
    raw = buffer.getvalue()
    doc = {"schema_version": 1, "image": image_identity(raw, "fixture.png"),
           "source": {"dataset": "artificial-test-only", "reference": "unit-fixture", "group_id": "scene-1",
                      "split": "val", "permission": "synthetic test fixture", "domain": "other"},
           "review": {"complete": complete, "reviewer": "unit-test", "reviewed_at": "2026-11-10T00:00:00Z"},
           "regions": [{"id": "r1", "polygon": [[.1, .1], [.5, .1], [.5, .5], [.1, .5]],
                        "class_name": "pizza", "portion_id": "p1", "occlusion": "partial",
                        "reviewed": complete, "ignore": False, "ignore_reason": "", "original": {}}],
           "portions": [{"id": "p1", "region_ids": ["r1"], "class_name": "pizza", "grams": None,
                         "nutrition_confirmed": False, "status": "included", "reason": ""}],
           "model_metadata": {}, "notes": "Artificial fixture; not an annotation of food"}
    return raw, doc


class AnnotationTests(unittest.TestCase):
    def test_round_trip_binds_hash_and_exif_corrected_dimensions(self):
        raw, doc = fixture()
        result = validate_annotation(doc, CLASSES, raw, require_complete=True)
        self.assertEqual(result["label_status"], "reviewed")
        self.assertEqual(result["regions"][0]["bbox"], [.1, .1, .5, .5])
        self.assertNotIn("bbox", doc["regions"][0], "Validation must not mutate the client record")
        changed = deepcopy(doc); changed["image"]["width"] += 1
        with self.assertRaisesRegex(ValueError, "不一致"):
            validate_annotation(changed, CLASSES, raw)
        image = Image.new("RGB", (80, 40)); exif = Image.Exif(); exif[274] = 6
        buffer = io.BytesIO(); image.save(buffer, "JPEG", exif=exif)
        self.assertEqual((image_identity(buffer.getvalue())["width"], image_identity(buffer.getvalue())["height"]), (40, 80))

    def test_nutrition_confirmation_never_completes_annotation(self):
        raw, doc = fixture(False)
        doc["portions"][0].update(grams=100, nutrition_confirmed=True)
        self.assertEqual(validate_annotation(doc, CLASSES, raw)["label_status"], "draft")
        with self.assertRaisesRegex(ValueError, "草稿"):
            validate_annotation(doc, CLASSES, require_complete=True)
        doc["review"]["complete"] = True
        with self.assertRaisesRegex(ValueError, "未审核"):
            validate_annotation(doc, CLASSES)

    def test_instance_hint_tracks_its_original_region_and_dish(self):
        _, doc = fixture(False)
        region = doc["regions"][0]
        mass = {"grams_estimate": 146, "source_bbox": [.1, .1, .5, .5]}
        region.update(current_origin="automatic", mass_estimate=deepcopy(mass),
                      original={"polygon": deepcopy(region["polygon"]), "detected_class": "pizza",
                                "mass_estimate": deepcopy(mass)})
        doc["portions"][0]["grams"] = 95.3
        self.assertEqual(validate_annotation(doc, CLASSES)["regions"][0]["mass_estimate"], mass)
        for change in ("redrawn", "renamed", "manual", "different_mass_box"):
            with self.subTest(change=change):
                updated = deepcopy(doc)
                edited = updated["regions"][0]
                if change == "redrawn":
                    edited["polygon"][0] = [.15, .1]
                elif change == "renamed":
                    edited["class_name"] = updated["portions"][0]["class_name"] = "waffles"
                elif change == "manual":
                    edited["current_origin"] = "manual"
                else:
                    edited["mass_estimate"]["source_bbox"] = [.6, .6, .9, .9]
                result = validate_annotation(updated, CLASSES)
                self.assertIsNone(result["regions"][0]["mass_estimate"])
                self.assertEqual(result["regions"][0]["original"]["mass_estimate"], mass)
                self.assertEqual(result["portions"][0]["grams"], 95.3)

    def test_duplicate_membership_missing_review_and_invalid_geometry_rejected(self):
        _, doc = fixture()
        bad = deepcopy(doc); bad["portions"].append({**bad["portions"][0], "id": "p2"})
        with self.assertRaisesRegex(ValueError, "重复归属"):
            validate_annotation(bad, CLASSES)
        for mutate in (lambda d: d["source"].update(permission=""),
                       lambda d: d["review"].update(reviewer=""),
                       lambda d: d["regions"][0].update(occlusion="invisible"),
                       lambda d: d["regions"][0].update(polygon=[[0, 0], [1, 1]]),
                       lambda d: d["regions"][0].update(class_name=None),
                       lambda d: d["model_metadata"].update(score=float("nan"))):
            bad = deepcopy(doc); mutate(bad)
            with self.assertRaises(ValueError):
                validate_annotation(bad, CLASSES)

    def test_scene_and_image_groups_do_not_cross_splits(self):
        _, doc = fixture()
        second = deepcopy(doc); second["image"]["sha256"] = "a" * 64; second["source"]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "同一拍摄"):
            validate_dataset([doc, second], CLASSES)
        with self.assertRaisesRegex(ValueError, "重复记录"):
            validate_dataset([doc, doc], CLASSES)
        with self.assertRaisesRegex(ValueError, "原始派生划分"):
            validate_dataset([doc], CLASSES, food101_splits={doc["image"]["sha256"]: "train"})
        second["source"]["group_id"] = "different-scene"
        self.assertEqual(len(validate_dataset([doc, second], CLASSES)), 2)

    def test_true_negative_requires_complete_explicit_review(self):
        _, doc = fixture(); doc.update(regions=[], portions=[])
        self.assertEqual(validate_annotation(doc, CLASSES, require_complete=True)["regions"], [])
        doc["review"]["complete"] = False
        with self.assertRaises(ValueError):
            validate_annotation(doc, CLASSES, require_complete=True)

    def test_empty_portion_class_cannot_hide_mixed_region_labels(self):
        _, doc = fixture(False)
        doc["portions"][0]["class_name"] = None
        second = deepcopy(doc["regions"][0]); second.update(id="r2", class_name="waffles")
        doc["regions"].append(second); doc["portions"][0]["region_ids"].append("r2")
        with self.assertRaisesRegex(ValueError, "不同菜品"):
            validate_annotation(doc, CLASSES)
        doc["review"]["complete"] = True
        with self.assertRaisesRegex(ValueError, "明确实际类别"):
            validate_annotation(doc, CLASSES)

    def test_offline_ground_truth_can_exceed_detector_output_cap(self):
        _, doc = fixture()
        original = doc["regions"][0]
        doc["regions"] = [{**deepcopy(original), "id": f"r{i}"} for i in range(16)]
        doc["portions"][0]["region_ids"] = [region["id"] for region in doc["regions"]]
        self.assertEqual(len(validate_annotation(doc, CLASSES, require_complete=True)["regions"]), 16)


class DetectionMetricTests(unittest.TestCase):
    def score(self, rows, doc=None):
        if doc is None:
            _, doc = fixture()
        return evaluate_detections([doc], {doc["image"]["sha256"]: rows}, CLASSES)

    def pred(self, name="pizza", score=.9, box=None):
        return {"class_name": name, "score": score, "bbox": box or [.1, .1, .5, .5]}

    def test_exact_prediction_and_empty_detection(self):
        result = self.score([self.pred()])
        self.assertEqual(result["map50_95"], 1)
        self.assertEqual(result["occlusion_recall_at_iou_50"]["partial"]["recall"], 1)
        self.assertEqual(result["classes_without_ground_truth"], ["waffles"])
        self.assertEqual(self.score([])["map50"], 0)

    def test_duplicate_is_false_positive_and_matching_is_class_aware(self):
        result = self.score([self.pred(), self.pred(score=.8)])
        self.assertEqual(result["at_iou_50"]["tp"], 1)
        self.assertEqual(result["at_iou_50"]["fp"], 1)
        result = self.score([self.pred(name="waffles")])
        self.assertEqual((result["at_iou_50"]["tp"], result["at_iou_50"]["fp"], result["at_iou_50"]["fn"]), (0, 1, 1))

    def test_ranked_false_positive_reduces_interpolated_ap(self):
        result = self.score([self.pred(score=.95, box=[.6, .6, .9, .9]), self.pred()])
        self.assertEqual(result["map50"], .5)

    def test_ignore_regions_neutralize_unknown_food_not_background(self):
        _, doc = fixture()
        doc["regions"][0].update(class_name=None, ignore=True, ignore_reason="unsupported-food")
        doc["portions"][0].update(class_name=None, status="excluded", reason="unsupported-food")
        result = self.score([self.pred()], doc)
        self.assertIsNone(result["map50"])
        self.assertEqual(result["at_iou_50"]["ignored_predictions"], 1)
        self.assertEqual(result["at_iou_50"]["fp"], 0)

    def test_drafts_missing_images_and_invalid_predictions_rejected(self):
        _, doc = fixture(False)
        with self.assertRaises(ValueError):
            self.score([self.pred()], doc)
        _, doc = fixture()
        with self.assertRaises(ValueError):
            evaluate_detections([doc], {}, CLASSES)
        with self.assertRaises(ValueError):
            self.score([self.pred(score=float("nan"))])


if __name__ == "__main__":
    unittest.main()
