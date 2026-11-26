from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from foodcal.ingredient_photo_portion import IngredientPhotoPortion


class IngredientPhotoTests(TestCase):
    def test_missing_weights_and_unsupported_cooking_form(self):
        with TemporaryDirectory() as temp:
            estimator = IngredientPhotoPortion(Path(temp))
            self.assertEqual(estimator.info(), {"ready":False, "foods":[]})
            photo = Image.new("RGB",(2,3))
            with self.assertRaises(RuntimeError):
                estimator.predict(photo, "ingredient_fdc_169757")
            estimator.indices = {"ingredient_fdc_169757":0}
            # The cooked-rice mass must not be offered for a raw-rice nutrition record.
            with self.assertRaises(ValueError):
                estimator.predict(photo, "ingredient_fdc_169756")

    def test_named_target_changes_without_reusing_a_different_photo(self):
        rice = "ingredient_fdc_169757"
        broccoli = "ingredient_fdc_170379"
        with TemporaryDirectory() as temp:
            estimator = IngredientPhotoPortion(Path(temp))
            estimator.indices = {rice:0, broccoli:1}
            old = Image.new("RGB",(3,4))
            new = Image.new("RGB",(4,3))  # identical byte string, different geometry
            with patch.object(estimator, "_predict_photo", side_effect=[[12.,34.],RuntimeError(),[56.,78.]]) as predict:
                self.assertEqual(estimator.predict(old, rice)["estimated_g"],12.)
                result = estimator.predict(old.copy(), broccoli)
                self.assertEqual(result, {"class_name":broccoli,"target_name":"broccoli","estimated_g":34.,
                                          "confirmation_required":True})
                with self.assertRaises(RuntimeError):
                    estimator.predict(new, rice)
                self.assertEqual(estimator.predict(old, rice)["estimated_g"],12.)
                self.assertEqual(estimator.predict(new, rice)["estimated_g"],56.)
                self.assertEqual(predict.call_count,3)
