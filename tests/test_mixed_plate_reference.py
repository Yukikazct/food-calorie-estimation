import unittest

import numpy as np

from foodcal.mixed_plate import _ReferenceGallery, _with_reference_ranges


class MixedPlateReferenceTests(unittest.TestCase):
    def setUp(self):
        self.people = np.array(["A", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
        self.grams = np.array([[80], [999], [90], [95], [100], [105], [110], [115], [120], [125], [750.]])
        self.order = np.arange(len(self.people))
        self.gallery = _ReferenceGallery(None, None, .5, self.people, self.grams, {41: 0})
        self.candidate = {"food_id": 41, "estimated_g": 105., "kcal_per_100g_reference": 65.2,
                          "estimated_kcal": 68.46}

    def test_one_weighed_portion_per_person_then_nine_nearest(self):
        r, = _with_reference_ranges([self.candidate], self.gallery, self.order)
        self.assertEqual(r["reference_people"], 9)
        self.assertEqual(r["reference_range_g"], [80., 125.])
        self.assertAlmostEqual(r["kcal_low"], 52.16)
        self.assertAlmostEqual(r["kcal_high"], 81.5)
        self.assertEqual(r["estimated_kcal"], self.candidate["estimated_kcal"])

    def test_two_to_eight_distinct_people_provide_observed_bounds(self):
        for count in range(2, 9):
            with self.subTest(count=count):
                order = self.order[:count + 1]  # The first two records are from the same person.
                unique_weights = [80., *self.grams[order[2:], 0]]
                point = float(np.median(unique_weights))
                item = {**self.candidate, "estimated_g": point, "estimated_kcal": point * 65.2 / 100}
                result, = _with_reference_ranges([item], self.gallery, order)
                high = self.grams[order[-1], 0]
                self.assertEqual(result["reference_people"], count)
                self.assertEqual(result["reference_range_g"], [80., high])
                self.assertAlmostEqual(result["kcal_low"], 52.16)
                self.assertAlmostEqual(result["kcal_high"], high * 65.2 / 100)
                self.assertEqual(result["estimated_kcal"], item["estimated_kcal"])

    def test_range_omitted_for_fewer_than_two_people_or_inconsistent_point(self):
        single = {**self.candidate, "estimated_g": 80., "estimated_kcal": 52.16}
        for item, order in ((self.candidate, self.order[:0]), (single, self.order[:2]),
                            ({**self.candidate, "estimated_g": 135}, self.order),
                            ({**self.candidate, "estimated_kcal": 100}, self.order)):
            result, = _with_reference_ranges([item], self.gallery, order)
            self.assertNotIn("kcal_low", result)
            self.assertNotIn("kcal_high", result)
            self.assertNotIn("reference_range_g", result)
            self.assertEqual(result["estimated_kcal"], item["estimated_kcal"])

    def test_only_finite_positive_weights_for_selected_dish_enter_the_range(self):
        for invalid in (0, -10, np.inf, np.nan):
            with self.subTest(invalid=invalid):
                self.grams[0] = invalid
                r, = _with_reference_ranges([self.candidate], self.gallery, self.order)
                self.assertEqual(r["reference_range_g"], [90., 999.])
        unknown = {**self.candidate, "food_id": 42}
        self.assertEqual(_with_reference_ranges([unknown], self.gallery, self.order), [unknown])
