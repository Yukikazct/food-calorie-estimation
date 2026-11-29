from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_dfood_public_plate_features import digest, photo_view, possible_lcd, validate_chunk, write_new
from extract_dfood_public_plate_rect_features import rectangle_bounds, rectangle_view


class DFoodPublicPlateFeaturesTests(unittest.TestCase):
    def photo(self, directory):
        path = Path(directory) / "photo.jpg"
        image = Image.new("RGB", (50, 80), (210, 41, 66))
        exif = image.getexif()
        exif[274] = 6
        image.save(path, exif=exif)
        return path, {"path": str(path), "photo": "photo", "image_sha256": digest(path)}

    def test_no_plate_preserves_public_baseline_preprocessing(self):
        with TemporaryDirectory() as directory:
            path, row = self.photo(directory)
            with Image.open(path) as raw:
                reference = np.array(ImageOps.exif_transpose(raw).convert("RGB"))
            reference[possible_lcd(reference)] = (122, 117, 106)
            with patch("extract_dfood_public_plate_features.plate_box", return_value=None) as detect:
                view, metadata = photo_view(row, object())
            self.assertEqual(detect.call_args[0][0].size, (80, 50))
            self.assertIsNone(metadata["plate_box"])
            self.assertEqual(metadata["rgb_size"], metadata["view_size"])
            np.testing.assert_array_equal(view, reference)

    def test_plate_crop_preserves_native_aspect_and_masks_ellipse(self):
        with TemporaryDirectory() as directory:
            _, row = self.photo(directory)
            with patch("extract_dfood_public_plate_features.plate_box", return_value=[.2, .2, .8, .8]):
                view, metadata = photo_view(row, object())
            self.assertEqual(metadata["rgb_size"], [80, 50])
            self.assertEqual(view.size, (48, 30))
            self.assertEqual(view.getpixel((0, 0)), (124, 116, 104))
            self.assertGreater(view.getpixel((24, 15))[0], 190)

    def test_chunk_rejects_altered_tokens(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            rows = [{"photo": "test", "image_sha256": "source"}]
            np.save(path / "tokens.npy", np.zeros((1, 65, 384), np.float16), allow_pickle=False)
            write_new(path / "receipt.json", {"photos": rows, "tokens_sha256": digest(path / "tokens.npy")})
            validate_chunk(path, rows)
            np.save(path / "tokens.npy", np.ones((1, 65, 384), np.float16), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "frozen source"):
                validate_chunk(path, rows)

    def test_rectangle_padding_is_per_axis_and_clips_to_source(self):
        padded, extent = rectangle_bounds([.01, .2, .9, .99], (100, 200))
        np.testing.assert_allclose(padded, [0., .1684, .9356, 1.])
        self.assertEqual(extent, (0, 33, 94, 200))

    def test_rectangle_does_not_neutral_mask_corner_pixels(self):
        with TemporaryDirectory() as directory:
            _, row = self.photo(directory)
            observation = {"plate_box": [.2, .2, .8, .8], "rgb_size": [80, 50]}
            crop, metadata = rectangle_view(row, observation)
            self.assertEqual(metadata["view_size"], [52, 34])
            self.assertGreater(crop.getpixel((0, 0))[0], 190)
