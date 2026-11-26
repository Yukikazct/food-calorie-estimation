"""Test audit behavior on artificial, temporary photo records."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from foodcal.annotations import image_identity
from foodcal.data import file_hash
from scripts.prepare_weighed_photo_samples import audit, pixel_digest


class WeighedPhotoIntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / "images"
        self.records = self.root / "records"
        self.images.mkdir()
        self.records.mkdir()
        self.manifest = self.root / "food101.csv"
        self.manifest.write_text("sha256,split\n", encoding="utf-8")
        self.entries = {"dfood_000": {"name_zh": "米饭"}}

    def add_image(self, name, color):
        image = io.BytesIO()
        Image.new("RGB", (100, 80), color).save(image, "PNG")
        raw = image.getvalue()
        (self.images / name).write_bytes(raw)
        return raw

    def add_record(self, name, raw, filename, *, split, dataset="fixture", group="meal", participant=""):
        path = self.records / name
        path.write_text(json.dumps({
            "schema_version": 1, "kind": "foodcal_weighed_photo", "attested": True,
            "image": image_identity(raw, filename),
            "source": {"dataset": dataset, "reference": "artificial test fixture", "group_id": group,
                       "permission": "fixture", "domain": "other", "split": split, "participant_id": participant},
            "portions": [{"id": "p1", "class_name": "dfood_000", "grams": 25.01,
                          "regions": [{"id": "r1", "polygon": [[.1, .1], [.6, .1], [.6, .6]], "occlusion": "none"}],
                          "measurement": {"method": "scale_container",
                                          "readings": [{"before_grams": 100, "after_grams": 125.01}]}}],
        }), encoding="utf-8")
        return path

    def check(self):
        return audit(self.records, self.images, self.manifest, self.entries)

    def test_matches_actual_sha_despite_path_or_different_name(self):
        raw = self.add_image("renamed.png", "red")
        self.add_image("suggested.png", "blue")
        path = self.add_record("draft.json", raw, r"C:\fakepath\suggested.png", split="unassigned")
        record_hash = file_hash(path)
        report = self.check()
        row = report["records"][0]
        self.assertEqual(Path(row["image_path"]).name, "renamed.png")
        self.assertEqual(row["image_sha256"], file_hash(self.images / "renamed.png"))
        self.assertEqual(row["record_sha256"], record_hash)
        self.assertEqual(file_hash(path), record_hash)
        self.assertEqual((report["draft_records"], report["assigned_dataset_meals"]), (1, 0))
        (self.images / "renamed.png").rename(self.root / "outside.png")
        (self.images / "suggested-link.png").symlink_to(self.root / "outside.png")
        with self.assertRaisesRegex(ValueError, "没有与记录 SHA-256 一致"):
            self.check()

    def test_duplicate_photo_is_rejected_even_with_different_split_or_file_name(self):
        raw = self.add_image("first.png", "red")
        self.add_image("duplicate.png", "red")
        self.add_record("a.json", raw, "first.png", split="train")
        self.add_record("b.json", raw, "duplicate.png", split="unassigned")
        with self.assertRaisesRegex(ValueError, "SHA-256 出现在两条记录"):
            self.check()

    def test_equal_exif_corrected_pixels_in_jpeg_and_png_are_rejected(self):
        png = self.add_image("first.png", (128, 128, 128))
        jpeg = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 100), (128, 128, 128)).save(jpeg, "JPEG", exif=exif)
        raw_jpeg = jpeg.getvalue()
        (self.images / "rotated.jpg").write_bytes(raw_jpeg)
        self.assertNotEqual(file_hash(self.images / "first.png"), file_hash(self.images / "rotated.jpg"))
        self.assertEqual(pixel_digest(png), pixel_digest(raw_jpeg))
        self.add_record("a.json", png, "first.png", split="train", group="first-meal")
        self.add_record("b.json", raw_jpeg, "rotated.jpg", split="test", group="second-meal")
        with self.assertRaisesRegex(ValueError, "RGB 像素相同"):
            self.check()

    def test_data_groups_and_nonempty_participants_cannot_cross_assigned_splits(self):
        first = self.add_image("first.png", "red")
        second = self.add_image("second.png", "blue")
        self.add_record("a.json", first, "first.png", split="train", participant="person-1")
        self.add_record("b.json", second, "second.png", split="val")
        with self.assertRaisesRegex(ValueError, "同一餐次或场景跨"):
            self.check()
        self.add_record("b.json", second, "second.png", split="test", dataset="other", participant="person-1")
        with self.assertRaisesRegex(ValueError, "同一参与者跨"):
            self.check()
        self.add_record("b.json", second, "second.png", split="test", dataset="other")
        self.assertEqual(self.check()["split_counts"], {"unassigned": 0, "train": 1, "val": 0, "test": 1})

    def test_known_food101_split_is_reported_and_cannot_be_changed(self):
        raw = self.add_image("existing.png", "red")
        digest = file_hash(self.images / "existing.png")
        self.manifest.write_text(f"sha256,split\n{digest},test\n", encoding="utf-8")
        self.add_record("a.json", raw, "existing.png", split="train")
        with self.assertRaisesRegex(ValueError, "原分组 test"):
            self.check()
        self.add_record("a.json", raw, "existing.png", split="unassigned")
        report = self.check()
        self.assertEqual(report["records"][0]["food101_manifest_split"], "test")
        self.assertEqual((report["draft_records"], report["split_counts"]["test"]), (1, 0))
