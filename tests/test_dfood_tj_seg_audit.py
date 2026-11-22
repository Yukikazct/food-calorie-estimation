from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from audit_external_dfood_localization import instance_targets
    from audit_dfood_tj_seg import inspect_pairs, inventory
    from probe_dfood_tj_seg_ranges import ARCHIVE_BYTES, CachedRanges


class DFoodSegAuditTests(unittest.TestCase):
    def test_missing_and_different_size_masks_are_not_counted_as_aligned(self):
        memory, photo, mask = BytesIO(), BytesIO(), BytesIO()
        Image.new("RGB", (20, 24)).save(photo, format="JPEG")
        Image.new("L", (18, 24)).save(mask, format="PNG")
        with ZipFile(memory, "w") as archive:
            archive.writestr("DFoodTJ-Seg/img/000001.jpg", photo.getvalue())
            archive.writestr("DFoodTJ-Seg/img/000002.jpg", photo.getvalue())
            archive.writestr("DFoodTJ-Seg/maskrcnn_groundtruth/000001.png", mask.getvalue())
        with ZipFile(memory) as archive:
            result = inspect_pairs(archive, 2)
        self.assertEqual(result["same_stem_pairs"], 1)
        self.assertEqual(result["unpaired_images"], 1)
        self.assertEqual(result["same_size_sampled"], 0)

    def test_rejects_ambiguous_image_stem(self):
        memory = BytesIO()
        with ZipFile(memory, "w") as archive:
            archive.writestr("DFoodTJ-Seg/img/000001.jpg", b"sample")
            archive.writestr("DFoodTJ-Seg/img/000001.png", b"sample")
        with ZipFile(memory) as archive, self.assertRaises(ValueError):
            inventory(archive)

    def test_label_values_are_instances_not_color_components_or_classes(self):
        mask = Image.new("L", (8, 10))
        mask.putpixel((2, 4), 4)
        mask.putpixel((3, 5), 4)
        mask.putpixel((7, 9), 7)
        instances, masks = instance_targets(mask)
        self.assertEqual(instances, [{"source_label": "instance_4", "bbox": [.25, .4, .5, .6]},
                                     {"source_label": "instance_7", "bbox": [.875, .9, 1., 1.]}])
        self.assertEqual(masks.shape, (2, 256, 256))

    def test_zip_reader_refuses_to_read_unverified_gaps(self):
        reader = CachedRanges({ARCHIVE_BYTES - 6: b"abcdef"})
        reader.seek(-4, 2)
        self.assertEqual(reader.read(2), b"cd")
        reader.seek(-8, 2)
        with self.assertRaises(OSError):
            reader.read(4)


if __name__ == "__main__":
    unittest.main()
