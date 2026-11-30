from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_dfood_plate_bundle import ASSET_NAMES, digest, export_bundle, read, sealed_holdout, validate_gallery, write_new


class DFoodPlateBundleExportTests(unittest.TestCase):
    def make_local_study(self, root, passing=True):
        truth = root / "heldout_truth.json"
        truth.write_text("[]", encoding="utf-8")
        protocol = {
            "weight_reference_sha256": digest(truth), "geometry": "ellipse",
            "screening": {"ellipse": {"eligible": True}},
            "holdout_counts": {"meals": 100, "participants": 12, "measured_portions": 378},
        }
        write_new(root / "protocol.json", protocol)
        write_new(root / "predictions.json", [])
        write_new(root / "prediction_lock.json", {"protocol_sha256": digest(root / "protocol.json"),
                                                 "predictions_sha256": digest(root / "predictions.json")})
        baseline = {"meals": 100, "portions": 378, "meal_mae_kcal": 125.5,
                    "inclusive_g": 60.5, "missed": 68, "extra": 14}
        crop = baseline | {"meal_mae_kcal": 122.0, "inclusive_g": 61.0 if not passing else 60.,
                           "missed": 60}
        write_new(root / "metrics.json", {
            "eligible": passing, "geometry": "ellipse", "plate_found": 100, "truth_sha256": digest(truth),
            "cohorts": {"heldout": {"eligible": passing, "people": 12,
                        "metrics": {"baseline": baseline, "plate_crop": crop},
                        "gate": {"lower_meal_mae_kcal": True, "no_increase_inclusive_g": passing,
                                 "no_extra_misses": True},
                        "paired_crop_minus_baseline_95": {"meal_mae_kcal": {}, "inclusive_g": {}}}},
        })
        (root / "per_meal.csv").write_text("photo,meal,person\n", encoding="utf-8")
        write_new(root / "score_lock.json", {
            "prediction_lock_sha256": digest(root / "prediction_lock.json"),
            "metrics_sha256": digest(root / "metrics.json"), "per_meal_sha256": digest(root / "per_meal.csv"),
        })
        return truth, protocol

    def test_requires_the_original_predictions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            truth, protocol = self.make_local_study(root)
            with patch("export_dfood_plate_bundle.protocol_for", return_value=protocol):
                self.assertTrue(sealed_holdout(root, truth)[1]["eligible"])
                (root / "predictions.json").write_text("[1]", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "checksum differs: predictions.json"):
                    sealed_holdout(root, truth)

    def test_rejects_a_sealed_but_unsuccessful_holdout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            truth, protocol = self.make_local_study(root, passing=False)
            with patch("export_dfood_plate_bundle.protocol_for", return_value=protocol):
                with self.assertRaisesRegex(ValueError, "did not authorize"):
                    sealed_holdout(root, truth)

    def test_gallery_requires_float32_vectors_and_positive_support_per_label(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gallery.npz"
            vectors = np.ones((2, 384), dtype=np.float32)
            people = np.array(["group1", "group2"])
            model = {"train_meals": 2, "train_people": 2}
            np.savez(path, vectors=vectors, people=people, grams=np.array([[80, 0], [0, 20]], dtype=np.float32))
            validate_gallery(path, [3, 4], model)
            np.savez(path, vectors=vectors, people=people, grams=np.array([[80, 0], [0, 0]], dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_gallery(path, [3, 4], model)

    def test_only_the_four_verified_assets_are_copied(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "study", root / "bundle"
            source.mkdir()
            files = {key: source / name for key, name in ASSET_NAMES.items()}
            for key, path in files.items():
                path.write_text(key, encoding="utf-8")
            assets = {key: {"path": path.name, "sha256": digest(path), "bytes": path.stat().st_size}
                      for key, path in files.items()}
            with (
                patch("export_dfood_plate_bundle.sealed_holdout", return_value=({}, {})),
                patch("export_dfood_plate_bundle.asset_sources",
                      return_value=({"codes": [3, 4], "threshold": .5}, assets, files, {})),
                patch("export_dfood_plate_bundle.upstream_pins", return_value={}),
            ):
                self.assertEqual(export_bundle(source, output), digest(output / "manifest.json"))
                self.assertEqual({path.name for path in output.iterdir()}, {"manifest.json", *ASSET_NAMES.values()})
                self.assertEqual(read(output / "manifest.json")["assets"], assets)
                with self.assertRaises(FileExistsError):
                    export_bundle(source, output)
                files["gallery"].write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "checksum differs: gallery.npz"):
                    export_bundle(source, root / "tampered_bundle")
                self.assertFalse((root / "tampered_bundle").exists())
