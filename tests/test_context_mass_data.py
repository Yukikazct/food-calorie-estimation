"""Contracts on artificial inputs; these are not food or weight accuracy tests."""
from copy import deepcopy
import unittest
from PIL import Image

from foodcal.context_mass import instance_inputs, valid_bbox
from scripts.prepare_fpb_instance_mass import parse_label, select_sources, grouped_splits


class ContextMassContracts(unittest.TestCase):
    def test_selection_uses_official_train_only_and_conservative_tiers(self):
        paths = ["FPB_Dataset/RGB/train/images/rice_average_RGB_1.jpg",
                 "FPB_Dataset/RGB/train/images/rice_medium_RGB_2.jpg",
                 "FPB_Dataset/RGB/train/images/unknown_camera.jpg",
                 "FPB_Dataset/RGB/test/images/rice_small_RGB_3.jpg"]
        selected, excluded = select_sources(paths, 1)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["coarse_group"], "rice::medium")
        self.assertEqual(len(excluded), 1)
        self.assertIn("/train/labels/", selected[0]["label_source"])

    def test_decimal_box_and_actual_mass_are_distinct_from_classes(self):
        parsed = parse_label(b"0 0.5 0.5 0.4 0.2 123.4\n1 0.2 0.2 0.1 0.1 56.7\n", {0: "rice", 1: "egg"})
        self.assertEqual(parsed[0]["bbox"], [.3, .4, .7, .6])
        self.assertEqual([row["measured_grams"] for row in parsed], [123.4, 56.7])
        for invalid in (b"0 0.5 0.5 0.2 0.2", b"0 0.5 0.5 0.2 0.2 nan", b"0 0.5 0.5 0.2 0.2 -3"):
            with self.subTest(raw=invalid), self.assertRaises(ValueError):
                parse_label(invalid, {0: "rice"})

    def test_same_pixels_or_weighed_scene_are_kept_in_one_split(self):
        samples = []
        for index in range(3):
            samples.append({"coarse_group": f"class{index}::small", "image_sha256": str(index),
                            "pixel_sha256": "same" if index < 2 else "other",
                            "instances": [{"source_class_id": index, "measured_grams_decimal": "123.4"}]})
        result = grouped_splits(deepcopy(samples))
        self.assertEqual(result[0]["split"], result[1]["split"])
        self.assertEqual(result[0]["physical_group_id"], result[1]["physical_group_id"])

    def test_inference_inputs_do_not_require_a_dish_name_or_total_weight(self):
        image = Image.new("RGB", (120, 80), "red")
        full, crop, geometry = instance_inputs(image, [.25, .25, .75, .75])
        self.assertEqual(tuple(full.shape), (3, 224, 224))
        self.assertEqual(tuple(crop.shape), (3, 224, 224))
        self.assertEqual(tuple(geometry.shape), (8,))
        self.assertAlmostEqual(float(geometry[4]), .25)
        self.assertFalse(valid_bbox([0., 0., float("nan"), 1.]))
        with self.assertRaises(ValueError):
            instance_inputs(image, [0., 0., .001, .001])

    def test_equivalent_mass_decimal_spellings_do_not_split_a_scene(self):
        samples = [{"coarse_group": str(i), "image_sha256": str(i), "pixel_sha256": str(i),
                    "instances": [{"source_class_id": 0, "measured_grams_decimal": value}]}
                   for i, value in enumerate(("100", "100.0", "1E+2"))]
        result = grouped_splits(samples)
        self.assertEqual(len({row['physical_group_id'] for row in result}), 1)


if __name__ == "__main__":
    unittest.main()
