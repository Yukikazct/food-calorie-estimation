from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.probe_dish_teacher import accepted, dish_crop, report, select_cases
from scripts.review_dish_candidates import make_shortlist, summarize


class DishTeacherTests(unittest.TestCase):
    def test_select_only_matched_regions_and_limit_two_boxes_in_each_photo(self):
        box_list = [[.1, .1, .3, .3], [.4, .1, .6, .3], [.7, .1, .9, .3]]
        targets = [{"bbox": box, "class_id": 0, "source_label": "rice"} for box in box_list]
        row = {"id": "photo", "group": "jsy", "path": "validation/real.jpg", "sha256": "test", "objects": targets,
               "predictions": [{**target, "score": .9} for target in targets] + [{"bbox": [.7, .7, .9, .9], "class_id": 1, "score": .99}]}
        selected = select_cases([row], ["rice", "other"])
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(case["box"] in box_list and case["detector_label"] == 0 for case in selected))

    def test_crop_padding_stays_within_original_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.png"
            Image.new("RGB", (100, 80), (10, 20, 30)).save(path)
            crop = dish_crop(path, [0, .5, .5, 1])
            self.assertEqual(crop.size, (52, 42))
            self.assertEqual(crop.getextrema(), ((10, 10), (20, 20), (30, 30)))

    def test_probability_mass_and_score_are_required_for_alternative(self):
        row = {"detector_label": 2, "teacher": {"label": 0, "scores": [.8, .1, .1], "option_mass": .49}}
        self.assertFalse(accepted(row["teacher"]))
        self.assertEqual(make_shortlist(row, 2), [2])
        row["teacher"]["option_mass"] = .51
        self.assertEqual(make_shortlist(row, 2), [2, 0])
        row["detector_label"] = 0
        self.assertEqual(make_shortlist(row, 2), [0])

    def test_named_scores_and_shortlist_measure_spurious_coverage_separately(self):
        advice = {"label": 0, "scores": [.9, .1], "option_mass": .9}
        rows = [{"target_label": target, "detector_label": 1, "teacher_label": 0, "teacher": advice} for target in (0, 1)]
        result = report(rows, "teacher_label", ["rice", "other"])
        self.assertEqual(result["named"]["precision"], .5)
        candidates = summarize(rows, 1)
        self.assertEqual(candidates["shortlist_named_hits"], 1)
        self.assertEqual(candidates["shortlist_spurious_name_on_other"], 1)
