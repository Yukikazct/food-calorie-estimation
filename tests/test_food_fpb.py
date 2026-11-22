import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from foodcal.fpb import load_reviewed_source_checkpoint, postprocess


class FPBPostprocessingTests(unittest.TestCase):
    def setUp(self):
        self.geometry = {"width": 200, "height": 100, "ratio": 3.2, "left": 0, "top": 160}

    def test_nms_keeps_mass_of_the_retained_anchor(self):
        # Equal boxes compete within one class; a different class remains.
        # Grams are intentionally larger than confidence and distinguish rows.
        rows = torch.tensor([[320, 320, 320, 160, 111., .6, .1],
                             [320, 320, 320, 160, 222., .9, .1],
                             [320, 320, 320, 160, 333., .1, .8]])
        result = postprocess(rows.T[None], {0: "rice", 1: "chicken"}, self.geometry)
        self.assertEqual([row["source_class"] for row in result], ["rice", "chicken"])
        self.assertEqual([row["grams_estimate"] for row in result], [222., 333.])
        self.assertEqual([row["anchor_index"] for row in result], [1, 2])
        self.assertEqual(result[0]["bbox_xyxy"], [50., 25., 150., 75.])
        self.assertEqual(result[0]["bbox"], [.25, .25, .75, .75])

    def test_mass_cannot_act_as_detection_confidence(self):
        rows = torch.tensor([[320, 320, 100, 100, 900., .1, .1]])
        self.assertEqual(postprocess(rows.T[None], {0: "rice", 1: "chicken"}, self.geometry), [])

    def test_invalid_mass_is_not_silently_clamped_or_given_a_default(self):
        rows = torch.tensor([[320, 320, 100, 100, -2., .8],
                             [100, 200, 100, 50, float("nan"), .9]])
        result = postprocess(rows.T[None], {0: "rice"}, self.geometry)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(row["grams_estimate"] is None and not row["mass_valid"] for row in result))

    def test_missing_mass_channel_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "质量通道"):
            postprocess(torch.zeros(1, 5, 10), {0: "rice"}, self.geometry)

    def test_hash_mismatch_is_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unknown.pt"
            path.write_bytes(b"unreviewed file")
            with patch("torch.load") as load:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_reviewed_source_checkpoint(path)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
