from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from audit_final_dish_localization import BLIND_BYTES, BLIND_OFFSETS, OFFSETS, RANGE_BYTES, TRAIN_OFFSETS
    from audit_open_dish_localization import name_bindings, reconcile
    from audit_tray_proposal_agreement import verify_boxes
    from run_dish_crop_transfer import change
    from run_dish_mask_localizer import draw_masks, match_masks, normalize_polygon


class DishLocalizerCandidateTests(unittest.TestCase):
    def test_nested_supplements_and_unconfirmed_names_do_not_enter_as_new_named_portions(self):
        def proposal(box, origin="detector", label=0):
            return {"bbox": box, "origin": origin, "label": label, "shortlist": [label]}
        original = proposal([0.,0.,.5,.5], "open")
        fragment = proposal([.1,.1,.2,.2])
        supported = proposal([.6,0.,1.,.4])
        conflict = proposal([.6,.6,1.,1.])
        unsupported = proposal([0.,.6,.4,1.])
        regions = [original, fragment, supported, conflict, unsupported]
        witnesses = [fragment, supported, conflict]
        scores = [[.99,.01], [.99,.01], [.02,.98], [.99,.01]]
        vetted, actions = verify_boxes(regions, witnesses, scores, other=1, min_score=.95)
        self.assertEqual([r["decision"] for r in actions],
                         ["contained_or_spanning", "named", "unnamed", "no_independent_box"])
        self.assertEqual([r["bbox"] for r in vetted], [original["bbox"], supported["bbox"], conflict["bbox"]])
        self.assertEqual([r["label"] for r in vetted], [0,0,1])
        self.assertEqual(vetted[-1]["shortlist"], [])
        self.assertEqual(conflict["label"], 0)

    def test_final_audit_bytes_are_new_relative_to_training_and_prior_audits(self):
        prior = [(start, RANGE_BYTES) for start in TRAIN_OFFSETS] + [(start, BLIND_BYTES) for start in BLIND_OFFSETS]
        for fresh in OFFSETS:
            self.assertTrue(all(fresh + BLIND_BYTES <= start or start + size <= fresh for start, size in prior))

    def test_fusion_keeps_existing_dish_name_and_deduplicates_unnamed_suggestions(self):
        named = [{"name": "豆腐", "bbox": [.01, .01, .4, .4], "score": 1.}]
        proposals = [{"bbox": [.02, .02, .38, .38], "score": .92}, {"bbox": [.65, .7, .9, 1.], "score": .8},
                     {"bbox": [.64, .72, .89, 1.], "score": .7}, {"bbox": [.45, .1, .6, .3], "score": .4}]
        patched = reconcile(named, proposals, True)
        self.assertEqual([item["name"] for item in patched], ["豆腐", None])
        self.assertEqual([item["bbox"] for item in patched], [proposal["bbox"] for proposal in proposals[:2]])
        self.assertEqual(named[0]["bbox"], [.01, .01, .4, .4])
        self.assertEqual(name_bindings([{"objects": proposals[:2]}], [named], [patched])["added_unnamed_boxes"], 1)
        self.assertEqual(len(reconcile(named, proposals, False)), 1)

    def test_classifier_gate_rejects_extra_false_names_on_unmatched_boxes(self):
        before = {"named_all_boxes": {"f1": .5, "precision": .6}, "other_errors": {"named": 5, "named_on_unmatched": 3}}
        after = {"named_all_boxes": {"f1": .6, "precision": .65}, "other_errors": {"named": 4, "named_on_unmatched": 6}}
        self.assertFalse(change(before, after)["passed"])

    def test_mask_matching_does_not_credit_a_rectangle_without_enough_foreground(self):
        tri = normalize_polygon([[0, 0, 100, 0, 100, 2]], 100, 20)
        contour = draw_masks([tri])
        rectangle = draw_masks([[(0., 0.), (1., 0.), (1., 1.), (0., 1.)]])
        self.assertEqual(match_masks([contour[0], contour[0]], contour), {0})
        self.assertEqual(match_masks(rectangle, contour), set())

    def test_polygon_parser_rejects_a_degenerate_source_entry(self):
        with self.assertRaises(ValueError):
            normalize_polygon([[0, 0, 0, 0, 0, 0]], 100, 20)


if __name__ == "__main__":
    unittest.main()
