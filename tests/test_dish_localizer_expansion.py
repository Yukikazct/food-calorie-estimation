from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_dish_localizer_expansion import BLIND_BYTES, BLIND_OFFSETS, RANGE_BYTES, TRAIN_OFFSETS, UniquePhotos, source_bucket


class DishLocalizerExpansionTests(unittest.TestCase):
    def test_training_and_audit_use_disjoint_archive_intervals(self):
        for blind in BLIND_OFFSETS:
            for train in TRAIN_OFFSETS:
                self.assertTrue(blind + BLIND_BYTES <= train or train + RANGE_BYTES <= blind)

    def test_numeric_photos_cannot_enter_expansion_training(self):
        pilot = {"train_groups": ["wcg"], "val_groups": ["yfd"]}
        self.assertEqual(source_bucket("0001111.jpg", pilot), ("numeric", "numeric_names"))
        self.assertEqual(source_bucket("yfd_plate.jpg", pilot), ("prefixed", "yfd"))
        self.assertEqual(source_bucket("wcg_plate.jpg", pilot), ("train", "wcg"))
        self.assertEqual(source_bucket("3_0_21__other.jpg", pilot), ("train", "3_0_21"))
        self.assertEqual(source_bucket("unknown.jpg", pilot), (None, None))

    def test_near_duplicate_screen_applies_to_all_later_buckets(self):
        unique = UniquePhotos([{"source_name": "previous.jpg", "source_sha256": "original", "dhash": "0000000000000000"}])
        self.assertFalse(unique.add("previous.jpg", "new", 63))
        self.assertFalse(unique.add("renamed.jpg", "original", 63))
        self.assertFalse(unique.add("slightly_changed.jpg", "different", 31))
        self.assertTrue(unique.add("fresh_blind.jpg", "fresh", 63))
        self.assertFalse(unique.add("candidate_train.jpg", "new", 127))


if __name__ == "__main__":
    unittest.main()
