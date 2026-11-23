import unittest

from foodcal.label_photo import _line_texts, preview_from_lines


class PackageLabelPhotoTests(unittest.TestCase):
    def test_can_join_a_printed_heading_and_value(self):
        observations = [
            {"text": "227 g", "confidence": .5, "box": [.66, .14, .80, .19]},
            {"text": "Calories", "confidence": .5, "box": [.15, .22, .4, .27]},
            {"text": "Serving size", "confidence": 1., "box": [.1, .14, .4, .19]},
            {"text": "280", "confidence": 1., "box": [.68, .22, .8, .27]},
        ]
        result = preview_from_lines(_line_texts(observations))
        self.assertEqual((result["basis_grams"], result["energy"], result["unit"]), (227, 280, "kcal"))

    def test_chinese_label_and_net_content(self):
        result = preview_from_lines(["营养成分 每１００克", "能量 418.4 千焦", "净含量 120 克"])
        self.assertEqual((result["basis_grams"], result["energy"], result["unit"]), (100, 418.4, "kJ"))
        self.assertEqual(result["package_grams"], 120)

    def test_multiple_columns_do_not_guess_energy_basis(self):
        examples = (
            ["Serving size (28g)", "Per serving Per container", "Calories 110 330"],
            ["Nutrition Per 100g Per serving", "Energy 418 kJ 230 kJ"],
            ["每 100 毫升", "能量 420 kJ"],
            ["每 100 g", "Calories 110 330"],
        )
        for lines in examples:
            with self.subTest(lines=lines):
                self.assertNotIn("energy", preview_from_lines(lines))

    def test_package_multiplier_is_not_the_net_weight(self):
        self.assertEqual(preview_from_lines(["净含量：50克 × 4"]), {})
