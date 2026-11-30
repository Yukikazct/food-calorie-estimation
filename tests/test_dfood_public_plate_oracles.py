from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_dfood_public_plate_oracles import proposals_for


class DFoodPublicPlateOracleTests(unittest.TestCase):
    def test_exact_names_keep_frozen_grams_and_unsupported_names_are_still_missed(self):
        original = [{"food_id": 1, "estimated_g": 80.}, {"food_id": 3, "estimated_g": 100.}]
        truth = {1: 72., 2: 61., 4: 24., 5: 128.}
        frozen = {1: 80., 2: 0., 3: 100., 5: 120.}
        proposals, unsupported = proposals_for(original, truth, frozen)
        self.assertEqual(proposals["original"], original)
        self.assertEqual(proposals["fix_matched_grams"],
                         [{"food_id": 1, "estimated_g": 72.}, {"food_id": 3, "estimated_g": 100.}])
        self.assertEqual(proposals["known_names"],
                         [{"food_id": 1, "estimated_g": 80.}, {"food_id": 5, "estimated_g": 120.}])
        self.assertEqual(unsupported, {"outside_vocabulary": [4], "no_positive_gram_reference": [2]})
