import unittest

from PIL import Image

from foodcal.regions import MAX_REGIONS, validate_regions
from scripts.detect_food_sliced import compare_views, image_tiles, merge_views, project_box


def candidate(box, *, score=.4, label="waffles", view="tile_1"):
    return {"bbox": box, "detection_score": score, "detected_class": label, "view": view}


class FoodSlicingTests(unittest.TestCase):
    def test_tiles_cover_all_four_corners_and_overlap(self):
        self.assertEqual(image_tiles((200, 160)), (
            (0, 0, 125, 100), (75, 0, 200, 100), (0, 60, 125, 160), (75, 60, 200, 160),
        ))
        self.assertEqual(image_tiles((63, 160)), ())

    def test_crop_coordinates_project_to_original_non_square_image(self):
        self.assertEqual(project_box([.2, .1, .8, .9], (75, 60, 200, 160), (200, 160)),
                         [.5, .4375, .875, .9375])

    def test_only_internal_cut_edges_reject_boxes(self):
        size = (200, 160)
        tile = (75, 60, 200, 160)
        self.assertIsNone(project_box([.02, .2, .5, .8], tile, size))
        self.assertIsNone(project_box([.2, .02, .5, .8], tile, size))
        self.assertIsNone(project_box([.2, .2, .98, .8], (0, 0, 125, 100), size))
        self.assertIsNone(project_box([.2, .2, .5, .98], (0, 0, 125, 100), size))
        self.assertEqual(project_box([.2, .2, 1., 1.], tile, size), [.5, .5, 1., 1.])
        self.assertEqual(project_box([0., 0., .8, .8], (0, 0, 125, 100), size), [0., 0., .5, .5])

    def test_consensus_requires_a_second_view_with_the_same_label(self):
        box = [.4, .4, .6, .6]
        weak = candidate(box)
        same_view = candidate(box, score=.39)
        other_label = candidate(box, label="ice_cream", view="tile_2")
        different_box = candidate([.7, .7, .9, .9], view="tile_2")
        self.assertEqual(merge_views([], [weak, same_view, other_label, different_box], consensus=True), [])
        support = candidate([.41, .41, .61, .61], score=.39, view="tile_2")
        result = merge_views([], [weak, support], consensus=True)
        self.assertEqual([(region["bbox"], region["view"]) for region in result], [(box, "tile_1")])
        self.assertEqual(len(merge_views([], [weak], consensus=False)), 1)
        self.assertEqual(len(merge_views([], [candidate(box, score=.46)], consensus=True)), 1)

    def test_merge_retains_whole_box_and_overlapping_distinct_food(self):
        whole = {**candidate([.1, .1, .9, .9], score=.52, view="whole"),
                 "polygon": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}
        duplicate = candidate([.11, .11, .89, .89], score=.99)
        competing_label = candidate(whole["bbox"], label="pizza", score=.95)
        distinct = candidate([.25, .25, .8, .8], label="ice_cream", score=.75)
        result = merge_views([whole], [duplicate, competing_label, distinct], consensus=True)
        self.assertEqual([region["detected_class"] for region in result], ["waffles", "ice_cream"])
        self.assertEqual([region["view"] for region in result], ["whole", "tile_1"])
        self.assertEqual([region["id"] for region in result], ["auto1", "auto2"])
        self.assertEqual(len(validate_regions(result, (200, 160))), 2)
        self.assertNotIn("id", whole)

    def test_merge_caps_returned_regions(self):
        local = [candidate([left / 5, top / 5, (left + .8) / 5, (top + .8) / 5], score=.8)
                 for top in range(4) for left in range(4)]
        self.assertEqual(len(merge_views([], local, consensus=True)), MAX_REGIONS)

    def test_compare_reuses_one_whole_image_and_four_crop_passes(self):
        prompts = {"food": "food"}
        calls = []

        def infer(image, *, prompts):
            calls.append((image.size, prompts))
            if len(calls) == 1:
                return [candidate([.65, .65, .95, .95], score=.8, label="food")]
            if len(calls) == 2:
                return [candidate([.1, .1, .4, .4], score=.42, label="food")]
            return []

        result = compare_views(infer, Image.new("RGB", (200, 160)), prompts)
        self.assertEqual(calls, [((200, 160), prompts)] + [((125, 100), prompts)] * 4)
        self.assertEqual(result["forward_passes_extended"], 5)
        self.assertEqual(result["eligible_projected_candidates"], 1)
        predictions = result["predictions"]
        self.assertEqual(predictions["whole_image"]["regions"], predictions["sliced_consensus"]["regions"])
        local, whole = predictions["sliced_union"]["regions"]
        self.assertEqual(local["bbox"], [.0625, .0625, .25, .25])
        self.assertEqual(whole["bbox"], [.65, .65, .95, .95])
