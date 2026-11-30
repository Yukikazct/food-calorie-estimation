from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from foodcal.public_dfood_preview import (
    ASSETS, KIND, PreviewBundle, PublicPlatePreview, ellipse_view, read_photo, reference_masses,
)


class PortableDFoodPreviewTests(unittest.TestCase):
    def write_bundle(self, folder):
        payloads = {
            "region_head": b"region",
            "set_head": b"set",
            "menu": json.dumps([{"id": 0, "name": "米饭", "kcal_per_100g": 116}]).encode(),
        }
        for key, payload in payloads.items():
            (folder / ASSETS[key]).write_bytes(payload)
        np.savez(folder / ASSETS["gallery"], vectors=np.ones((1, 384), np.float32),
                 grams=np.asarray([[125]], np.float32), people=np.asarray(["a"]))
        assets = {}
        for key, name in ASSETS.items():
            data = (folder / name).read_bytes()
            assets[key] = {"path": name, "sha256": sha256(data).hexdigest(), "bytes": len(data)}
        new = {"schema_version": 1, "kind": KIND, "geometry": "ellipse", "runtime": {"device": "cpu"},
               "model": {"codes": [0], "threshold": .5, "reference_people": 9, "token_width": 384,
                         "patch_count": 64, "region_weight": .5, "set_weight": .5}, "assets": assets}
        (folder / "manifest.json").write_text(json.dumps(new), encoding="utf-8")
        return new

    def test_bundle_detects_modified_head_before_loading_it(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            manifest = self.write_bundle(bundle)
            receipt = sha256((bundle / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(PreviewBundle.read(bundle, manifest_sha256=receipt).codes, [0])
            (bundle / ASSETS["region_head"]).write_bytes(b"bad!!!")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                PreviewBundle.read(bundle)
            manifest["assets"]["region_head"]["path"] = "../region.safetensors"
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Bundle path"):
                PreviewBundle.read(bundle)

    def test_photo_sha_applies_to_original_bytes_with_exif_orientation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "午餐.jpg"
            im = Image.new("RGB", (7, 13), "white")
            im.putpixel((3, 6), (0, 0, 0))
            exif = im.getexif()
            exif[274] = 6
            im.save(path, exif=exif)
            expected = sha256(path.read_bytes()).hexdigest()
            oriented, actual = read_photo(path, expected)
            self.assertEqual((oriented.size, actual), ((13, 7), expected))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_photo(path, "0" * 64)
            with patch("foodcal.public_dfood_preview.MAX_PHOTO_BYTES", 1):
                with self.assertRaisesRegex(ValueError, "8 MB"):
                    read_photo(path)
            with patch("foodcal.public_dfood_preview.MAX_PIXELS", 1):
                with self.assertRaisesRegex(ValueError, "20 million"):
                    read_photo(path)
            path.write_bytes(b"not a photo")
            with self.assertRaisesRegex(ValueError, "decode"):
                read_photo(path)
            Image.new("RGB", (12, 12), (124, 116, 104)).save(path, format="PNG")
            with self.assertRaisesRegex(ValueError, "solid color"):
                read_photo(path)

    def test_ellipse_preserves_extent_and_masks_only_outside(self):
        image = Image.new("RGB", (100, 50), (1, 2, 3))
        crop = ellipse_view(image, (.1, .2, .9, .8))
        self.assertEqual(crop.size, (80, 30))
        self.assertEqual(crop.getpixel((40, 15)), (1, 2, 3))
        self.assertEqual(crop.getpixel((0, 0)), (124, 116, 104))

    def test_reference_uses_first_row_per_person_and_caps_at_nine(self):
        people = np.array(["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"])
        vectors = np.ones((len(people), 2), np.float32)
        amounts = np.asarray([[1], [999], [2], [3], [4], [5], [6], [7], [8], [9], [999], [999]], np.float32)
        self.assertEqual(reference_masses(np.ones(2, np.float32), vectors, amounts, people).tolist(), [5.])

    def test_no_plate_shares_full_features_and_does_not_invent_subtotal(self):
        predictor = object.__new__(PublicPlatePreview)
        predictor.locator = object()
        predictor.bundle = SimpleNamespace(codes=[0], menu={0: ("米饭", 116)},
                                           vectors=np.ones((1, 384), np.float32),
                                           grams=np.asarray([[100]], np.float32), people=np.asarray(["a"]))
        predictor.region_head = lambda *_: torch.tensor([[-2.]])
        predictor.set_head = SimpleNamespace(probabilities=lambda *_: torch.tensor([[.1]]))
        photo = Image.new("RGB", (10, 10))
        with patch("foodcal.public_dfood_preview.plate_box", return_value=None):
            with patch.object(predictor, "_encode", return_value=torch.ones((1, 65, 384))) as encode:
                result = predictor.predict(photo, "input")
        encode.assert_called_once_with(photo)
        self.assertEqual((result["view"], result["plate_box"], result["candidates"]), ("full_rgb", None, []))
        self.assertIsNone(result["estimated_kcal_preview"])
        self.assertTrue(result["confirmation_required"])
