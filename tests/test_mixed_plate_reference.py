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

    def test_range_omitted_for_eight_people_or_inconsistent_point(self):
        for item, order in ((self.candidate, self.order[:9]), ({**self.candidate, "estimated_g": 135}, self.order),
                            ({**self.candidate, "estimated_kcal": 100}, self.order)):
            result, = _with_reference_ranges([item], self.gallery, order)
            self.assertNotIn("kcal_low", result)
            self.assertNotIn("kcal_high", result)
            self.assertNotIn("reference_range_g", result)
            self.assertEqual(result["estimated_kcal"], item["estimated_kcal"])

    def test_only_positive_weights_for_selected_dish_enter_the_range(self):
        self.grams[0] = 0
        r, = _with_reference_ranges([self.candidate], self.gallery, self.order)
        self.assertEqual(r["reference_range_g"], [90., 999.])
        unknown = {**self.candidate, "food_id": 42}
        self.assertEqual(_with_reference_ranges([unknown], self.gallery, self.order), [unknown])
