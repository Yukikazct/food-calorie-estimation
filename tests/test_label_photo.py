import unittest

from PIL import Image

from foodcal.label_photo import _line_texts, crop_label_photo, preview_from_lines, preview_from_observations


def observed(text, x1, y, x2, height=.025):
    return {"text": text, "confidence": .95, "box": [x1, y, x2, y + height]}


class PackageLabelPhotoTests(unittest.TestCase):
    def test_label_crop_uses_only_the_requested_pixel_region(self):
        image = Image.new("RGB", (200, 100), "black")
        image.paste("white", (40, 20, 100, 90))
        self.assertIs(crop_label_photo(image, None), image)
        cropped = crop_label_photo(image, [.2, .2, .5, .9])
        self.assertEqual(cropped.size, (60, 70))
        self.assertEqual(cropped.getextrema(), ((255, 255),) * 3)
        for bounds in ([False, 0, .5, 1], [.6, .2, .2, .9], [0, 0, .01, .01], [0, 0, 1.01, 1]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                crop_label_photo(image, bounds)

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

    def test_dual_columns_need_real_gram_basis_for_each_option(self):
        normal = [
            observed("3 servings per container", .02, .10, .45),
            observed("Serving size", .02, .15, .36),
            observed("3 pretzels (28g)", .57, .15, .95),
            observed("Per serving", .50, .21, .68),
            observed("Per container", .77, .21, .98),
            observed("Calories", .02, .25, .35),
            observed("110", .47, .25, .69),
            observed("330", .76, .25, .98),
        ]
        without_net = preview_from_observations(normal)
        self.assertNotIn("energy", without_net)
        self.assertEqual([(r["column"], r["basis_grams"], r["energy"], r["unit"])
                          for r in without_net["energy_options"]], [("serving", 28, 110, "kcal")])
        with_net = preview_from_observations([*normal, observed("Net weight 84 g", .02, .89, .50)])
        self.assertEqual(with_net["package_grams"], 84)
        self.assertEqual([(r["basis_grams"], r["energy"]) for r in with_net["energy_options"]],
                         [(28, 110), (84, 330)])

    def test_printed_mass_and_serving_columns_preserve_labels(self):
        observations = [
            observed("每份量 50 克", .02, .10, .53),
            observed("每100克", .45, .20, .64),
            observed("每份", .73, .20, .95),
            observed("能量 (千焦)", .02, .28, .24),
            observed("836.8", .45, .28, .64),
            observed("418.4", .73, .28, .95),
        ]
        result = preview_from_observations(observations)
        self.assertEqual([(r["column"], r["basis_grams"], r["energy"], r["unit"])
                          for r in result["energy_options"]],
                         [("grams", 100, 836.8, "kJ"), ("serving", 50, 418.4, "kJ")])

    def test_ambiguous_and_incomplete_column_matches_stay_manual(self):
        headers = [
            observed("Serving size 50 g", .02, .10, .42),
            observed("Per serving", .42, .20, .57),
            observed("Per package", .70, .20, .90),
            observed("Energy (kJ)", .02, .28, .22),
        ]
        scenarios = [
            [observed("500 kJ", .42, .28, .57)],
            [observed("500 kJ", .52, .28, .75), observed("1000 kJ", .80, .28, .92)],
            [observed("500 kJ", .42, .28, .57), observed("1000 kJ", .70, .41, .90)],
        ]
        for printed in scenarios:
            with self.subTest(printed=printed):
                self.assertEqual(preview_from_observations([*headers, *printed]), {})

    def test_only_use_serving_size_adjacent_to_the_energy_table(self):
        observations = [
            observed("Serving size 28 g", .02, .10, .37),
            observed("Per serving", .42, .55, .57),
            observed("Per package", .70, .55, .90),
            observed("Calories", .02, .63, .22),
            observed("110", .42, .63, .57),
            observed("330", .70, .63, .90),
        ]
        self.assertEqual(preview_from_observations(observations), {})
        repeated_headers = [
            observed("每100克", .42, .55, .57), observed("每100克", .70, .55, .90),
            observed("能量", .02, .63, .22),
            observed("110 kcal", .42, .63, .57), observed("110 kcal", .70, .63, .90),
        ]
        self.assertEqual(preview_from_observations(repeated_headers), {})
        repeated_headers[1] = observed("每50克", .70, .55, .90)
        repeated_headers[-1] = observed("55 kcal", .70, .63, .90)
        options = preview_from_observations(repeated_headers)["energy_options"]
        self.assertEqual([(option["basis_grams"], option["energy"]) for option in options], [(100, 110), (50, 55)])
