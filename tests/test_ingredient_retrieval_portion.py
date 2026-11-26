"""Regression coverage for the optional session-retrieval endpoint's estimator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from foodcal.ingredient_photo_portion import TARGETS
from foodcal.ingredient_retrieval_portion import IngredientRetrievalPortion, predicted_grams


class IngredientRetrievalTests(TestCase):
    def test_missing_optional_model_leaves_manual_info(self):
        with TemporaryDirectory() as temp:
            model = IngredientRetrievalPortion(Path(temp)/"missing.npz",temp)
            self.assertEqual(model.info(),{"ready":False,"foods":[]})
            with self.assertRaisesRegex(RuntimeError,"手动"):
                model.predict(Image.new("RGB",(8,8)),next(iter(TARGETS)))

    def test_same_photo_reuses_features_and_failed_replacement_preserves_existing_cache(self):
        model = IngredientRetrievalPortion(model=Path("missing-test-only.npz"))
        model.ready = True
        model.session_rows = {i:[] for i in model.indices.values()}
        model.parameters = {"prior":np.arange(16,dtype=float)+1}
        food1, food2 = list(TARGETS)[:2]
        first = Image.new("RGB",(8,8),"blue")
        second = Image.new("RGB",(8,8),"red")
        descriptor = (None,None,None)
        with patch.object(model,"_describe_photo",side_effect=[descriptor, RuntimeError("busy"), descriptor]) as encode:
            a = model.predict(first,food1)
            b = model.predict(first.copy(),food2)
            self.assertTrue(a["confirmation_required"])
            self.assertEqual(b["target_name"],TARGETS[food2])
            self.assertEqual(encode.call_count,1)
            with self.assertRaises(RuntimeError):
                model.predict(second,food1)
            self.assertEqual(model.predict(first,food1),a)
            model.predict(second,food1)
            self.assertEqual(encode.call_count,3)
            with self.assertRaises(ValueError):
                model.predict(first,"invalid")
            self.assertEqual(encode.call_count,3)

    def test_reference_median_uses_one_closest_photo_per_distinct_capture_session(self):
        # The first group supplies five photos, but its closest photo gets one vote.
        session_rows=[np.array([0,1,2,3,4]),np.array([5]),np.array([6])]
        similarity=np.array([[.5,.99,.9,.65,.6,.8,.7]])
        params={"direction":np.array([[1.]]),"center":np.zeros((1,7)),"scale":np.ones((1,7)),
                "coef":np.zeros((1,7)),"prior":np.array([3]),"offset":np.log1p([10.]),
                "grams":np.array([[501],[100],[502],[503],[504],[20],[30]])}
        pred=predicted_grams(0,params,session_rows,(similarity,np.array([[0.]]),np.ones((64,1))))
        self.assertAlmostEqual(pred,20.)  # ridge 10, median of 100/20/30 is 30

    def test_stable_order_retains_the_first_nine_of_ten_tied_sessions(self):
        groups=[np.array([i]) for i in range(10)]
        params={"direction":np.array([[1.]]),"center":np.zeros((1,7)),"scale":np.ones((1,7)),
                "coef":np.zeros((1,7)),"prior":np.array([1]),"offset":np.log1p([10.]),
                "grams":np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[900]])}
        pred=predicted_grams(0,params,groups,(np.ones((1,10)),np.array([[0.]]),np.ones((64,1))))
        self.assertAlmostEqual(pred,7.5)
