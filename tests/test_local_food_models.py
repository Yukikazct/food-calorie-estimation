"""Local refits must respect release checks and the mixed-plate confirmation contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from foodcal import mixed_plate, unified_classifier
from foodcal.data import load_config
from foodcal.runtime import file_sha256
from foodcal.vireo_classifier import ENCODER_SHA256


class LocalClassifierTests(unittest.TestCase):
    def test_release_unchanged_and_unknown_course_skipped(self):
        with TemporaryDirectory() as folder, patch.object(unified_classifier, "LOCAL_DIR", Path(folder)):
            config = load_config()
            model = unified_classifier.UnifiedDishClassifier.for_web(config)
            self.assertEqual(model.head_file.parent, unified_classifier.MODEL_DIR)
            self.assertFalse(model.mps_autocast)
            self.assertIsNone(unified_classifier.UnifiedDishClassifier.for_web({"classes": ["a", "b"]}))

    def test_local_install_checks_selection_and_precision(self):
        with TemporaryDirectory() as folder, patch.object(unified_classifier, "LOCAL_DIR", Path(folder)):
            directory = Path(folder)
            (directory / "class_ids.json").write_text(json.dumps(unified_classifier.CLASS_IDS))
            (directory / "protocol.json").write_text(json.dumps({"encoder_sha256": ENCODER_SHA256,
                                                                  "encoder_dtype": "torch.float32",
                                                                  "mps_autocast": True}))
            (directory / "validation.json").write_text("[]")
            (directory / "head.safetensors").write_bytes(b"fixture")
            selection = {key + "_sha256": file_sha256(directory / name)
                         for key, name in (("protocol", "protocol.json"), ("class_ids", "class_ids.json"),
                                           ("validation", "validation.json"), ("head", "head.safetensors"))}
            (directory / "selection.json").write_text(json.dumps(selection))
            model = unified_classifier.UnifiedDishClassifier.for_web(load_config())
            self.assertEqual(model.head_digest, selection["head_sha256"])
            self.assertTrue(model.mps_autocast)
            (directory / "head.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "head.safetensors"):
                unified_classifier.UnifiedDishClassifier.for_web(load_config())


class LocalPlateTests(unittest.TestCase):
    def test_failed_calibration_is_not_reported_as_ready(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with (patch.object(mixed_plate, "ROOT", root), patch.object(mixed_plate, "LOCAL_RUN", root),
                  patch.object(mixed_plate, "STUDY", root / "cuda"), patch.object(mixed_plate, "MENU", root / "menu.json"),
                  patch.object(mixed_plate, "GALLERY", root / "gallery.npz")):
                for name in ("menu.json", "gallery.npz", "model.json", "heads.safetensors", "protocol.json",
                             "metrics.json", "prediction_lock.json"):
                    (root / name).touch()
                for name in ("dinov2-base", "dinov2-small", "grounding-dino-tiny"):
                    path = root / "models" / name
                    path.mkdir(parents=True)
                    (path / "model.safetensors").touch()
                for choice in (None, "incumbent_small", "base_ensemble_recall"):
                    (root / "selection.json").write_text(json.dumps({"selected": choice}))
                    expected = "local_base" if choice == "base_ensemble_recall" else None
                    self.assertEqual(mixed_plate.mixed_backend(), expected)

    def test_cpu_path_not_using_cuda_and_preserving_scope_check(self):
        with (patch.object(mixed_plate, "mixed_backend", return_value="local_base"),
              patch("foodcal.public_dfood_preview.read_photo", return_value=(object(), "photo")),
              patch.object(mixed_plate, "_supported_references", return_value=None),
              patch.object(mixed_plate, "_local_prediction") as predict, patch("subprocess.run") as run):
            self.assertEqual(mixed_plate.predict_upload(b"photo", "cpu")["status"], "out_of_scope")
            predict.assert_not_called()
            run.assert_not_called()

    def test_local_estimates_require_plate_two_dishes_and_distinct_people(self):
        gallery = mixed_plate._ReferenceGallery(None, None, 0., np.array(["A", "A", "B"]),
                                               np.array([[120., 50.], [999., 999.], [140., 70.]]), {0: 0, 2: 1})
        image = Image.new("RGB", (90, 90), "white")
        references = gallery, np.arange(3)
        menu = {0: {"name": "米饭", "name_en": "Rice", "kcal_per_100g": 116},
                2: {"name": "青菜", "name_en": "Greens", "kcal_per_100g": 18}}
        with (patch.object(mixed_plate, "_local_assets", return_value=(None, None, None, [0, 2], menu)),
              patch("foodcal.chinese_portions.plate_box", return_value=None) as box,
              patch("foodcal.local_plate.encode_crops", return_value=torch.empty(0)),
              patch("foodcal.local_plate.scores", return_value=np.array([[.9, .4]])) as scores):
            predict = mixed_plate._local_prediction
            self.assertEqual(predict(image, "photo", references, "cpu")["status"], "needs_review")
            box.return_value = [0., 0., 1., 1.]
            self.assertEqual(predict(image, "photo", references, "cpu")["status"], "needs_review")
            scores.return_value = np.array([[.9, .45]])
            result = predict(image, "photo", references, "cpu")
            self.assertTrue(result["confirmation_required"])
            self.assertEqual(result["image_sha256"], "photo")
            self.assertEqual([item["estimated_g"] for item in result["candidates"]], [130., 60.])
            self.assertEqual(result["candidates"][0]["reference_range_g"], [120., 140.])
            self.assertAlmostEqual(result["candidate_sum_kcal"], 161.6)
