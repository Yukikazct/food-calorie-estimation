"""Measured-instance joins and leakage guards on artificial ECUST-like records."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_ecustfd_portion_mass", ROOT / "scripts/prepare_ecustfd_portion_mass.py")
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)


def xml(objects):
    def obj(name, bbox):
        values = "".join(f"<{tag}>{value}</{tag}>" for tag, value in zip(("xmin", "ymin", "xmax", "ymax"), bbox))
        return f"<object><name>{name}</name><bndbox>{values}</bndbox></object>"
    return ("<annotation><size><width>100</width><height>100</height></size>"
            + "".join(obj(name, bbox) for name, bbox in objects) + "</annotation>").encode()


def weight(identifier, name, grams, volume=100):
    return {"portion_id": identifier, "class_name": name, "measured_grams": grams,
            "raw_source_volume": volume, "source_sheet": "test-only", "source_excel_row": 2}


class EcustPortionDataTests(unittest.TestCase):
    def test_mixed_scene_joins_each_object_to_its_own_measured_weight(self):
        weights = {("mix001", name): weight("mix001", name, grams) for name, grams in (("apple", 219), ("orange", 197.9))}
        source = xml([("apple", (10, 10, 30, 30)), ("orange", (40, 10, 60, 30)), ("coin", (80, 80, 90, 90))])
        rows, excluded = DATA.annotation_rows(source, "Annotations/mix001T(1).xml", weights, {"mix001": "physical-1"})
        self.assertEqual(excluded, [])
        self.assertEqual({row["class_name"]: row["measured_grams"] for row in rows}, {"apple": 219, "orange": 197.9})
        self.assertEqual(rows[0]["bbox_xmin"], 9)
        self.assertEqual(rows[0]["bbox_xmax"], 30)

    def test_anomalous_mixed_label_is_rejected_without_guessing_or_total_assignment(self):
        source = xml([("lemon", (10, 10, 30, 30)), ("mango", (40, 10, 60, 30)), ("coin", (80, 80, 90, 90))])
        rows, excluded = DATA.annotation_rows(source, "Annotations/mix012T(4).xml",
                                              {("mix012", "lemon"): weight("mix012", "lemon", 92.3)},
                                              {"mix012": "physical-12"})
        self.assertFalse(rows)
        self.assertEqual(excluded[0]["reason"], "image_contains_food_without_matching_measured_weight")

    def test_one_pixel_coin_intersection_is_excluded_after_voc_conversion(self):
        weights = {("apple001", "apple"): weight("apple001", "apple", 244.5)}
        rows, excluded = DATA.annotation_rows(xml([("apple", (10, 10, 30, 30)), ("coin", (30, 20, 40, 40))]),
                                              "Annotations/apple001T(1).xml", weights, {"apple001": "physical-1"})
        self.assertFalse(rows)
        self.assertEqual(excluded[0]["reason"], "food_roi_intersects_annotated_coin_pixels")
        rows, excluded = DATA.annotation_rows(xml([("apple", (10, 10, 30, 30)), ("coin", (31, 20, 40, 40))]),
                                              "Annotations/apple001T(1).xml", weights, {"apple001": "physical-1"})
        self.assertEqual(len(rows), 1)
        self.assertFalse(excluded)

    def test_matching_single_and_mixed_measurements_share_conservative_group(self):
        rows = [weight("apple001", "apple", 219), weight("mix001", "apple", 219),
                weight("mix001", "orange", 197.9), weight("orange002", "orange", 197.9)]
        groups = DATA.physical_groups(rows)
        self.assertEqual(len(set(groups.values())), 1)

    def test_group_split_is_fixed_and_rare_class_does_not_invent_validation_coverage(self):
        rows = [{"physical_group_id": f"apple_{group}", "class_name": "apple", "measured_grams": 100 + group}
                for group in range(6) for _ in range(2)]
        rows += [{"physical_group_id": f"grape_{group}", "class_name": "grape", "measured_grams": 100}
                 for group in range(2)]
        first, second = deepcopy(rows), deepcopy(rows)
        result = DATA.assign_splits(first, seed=42)
        for row in second:
            row["measured_grams"] = 4000
        DATA.assign_splits(second, seed=42)
        self.assertEqual([row["split"] for row in first], [row["split"] for row in second])
        self.assertEqual(result["missing_validation_classes"], ["grape"])
        for group in {row["physical_group_id"] for row in first}:
            self.assertEqual(len({row["split"] for row in first if row["physical_group_id"] == group}), 1)
        self.assertEqual({row["split"] for row in first if row["class_name"] == "grape"}, {"train", "test"})

    def test_duplicate_source_images_join_groups_and_conflicting_weight_is_rejected(self):
        row = {"image_file": "first.JPG", "physical_group_id": "group-a", "class_name": "apple",
               "measured_grams": 100, "bbox_xmin": 1, "bbox_ymin": 2, "bbox_xmax": 8, "bbox_ymax": 9}
        second = {**row, "image_file": "copy.JPG", "physical_group_id": "group-b"}
        objects = {"JPEGImages/first.JPG": "identical-blob", "JPEGImages/copy.JPG": "identical-blob"}
        rows = [deepcopy(row), deepcopy(second)]
        DATA.group_exact_source_copies(rows, objects)
        self.assertEqual(rows[0]["physical_group_id"], rows[1]["physical_group_id"])
        with self.assertRaisesRegex(ValueError, "conflicting measured mass"):
            DATA.group_exact_source_copies([row, {**second, "measured_grams": 101}], objects)


if __name__ == "__main__":
    unittest.main()
