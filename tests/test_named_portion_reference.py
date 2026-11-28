import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from foodcal.named_portion import NamedPortionReference, nearest_reference


class NamedPortionReferenceTests(unittest.TestCase):
    def test_nine_independent_people_and_same_dish(self):
        grams = np.asarray([0,910,300,10,20,30,40,50,60,70,80,1],dtype=float)
        people = np.asarray(['unrelated','A','A','B','C','D','E','F','G','H','I','J'])
        scores = np.asarray([1,.95,.94,.92,.91,.90,.88,.87,.85,.83,.80,.78])
        self.assertEqual(nearest_reference(scores,grams,people),{'grams':50.,'range':[10.,910.],'people':9})
        with self.assertRaises(ValueError):
            nearest_reference(scores[:-2],grams[:-2],people[:-2])

    def test_second_dish_reuses_visual_query_and_new_image_replaces_it(self):
        with TemporaryDirectory() as tmp:
            service = NamedPortionReference(gallery=Path(tmp)/"missing.npz")
            service.columns = {"dfood_000": 0, "dfood_015": 1}
            service.grams = np.column_stack((np.arange(1, 10), np.arange(11, 20)))
            service.people = np.arange(9)
            image = Image.new("RGB", (20, 20))
            with patch.object(service, "_photo_similarity", side_effect=[np.arange(9), None, None]) as encode:
                self.assertEqual(service.predict(image, "dfood_000")["reference"]["grams"], 5)
                self.assertEqual(service.predict(image.copy(), "dfood_015")["reference"]["grams"], 15)
                self.assertEqual(encode.call_count, 1)
                image.putpixel((0, 0), (255, 0, 0))
                self.assertFalse(service.predict(image, "dfood_000")["located"])
                self.assertFalse(service.predict(image, "dfood_015")["located"])
                self.assertFalse(service.predict(Image.new("RGB", (10, 40)), "dfood_000")["located"])
                self.assertEqual(encode.call_count, 3)

    def test_batch_shares_query_and_matches_ordered_single_results(self):
        with TemporaryDirectory() as tmp:
            service = NamedPortionReference(gallery=Path(tmp) / "missing.npz")
            names = [f"dfood_{i:03d}" for i in range(13)]
            service.columns = {name: index for index, name in enumerate(names)}
            service.grams = np.arange(1, 118).reshape(9, 13)
            service.people = np.arange(9)
            image = Image.new("RGB", (20, 20))
            requested = names[:12][::-1]
            with patch.object(service, "_photo_similarity", side_effect=[np.arange(9), None]) as encode:
                batch = service.predict_many(image, requested)["items"]
                self.assertEqual([item["class_name"] for item in batch], requested)
                self.assertEqual(batch, [service.predict(image.copy(), name) for name in requested])
                self.assertEqual(len({id(item["source"]) for item in batch}), 12)
                self.assertEqual(encode.call_count, 1)

                new_image = Image.new("RGB", (10, 40))
                unlocated = service.predict_many(new_image, requested)["items"]
                self.assertEqual([item["class_name"] for item in unlocated], requested)
                self.assertTrue(all(not item["located"] and item["reference"] is None for item in unlocated))
                self.assertEqual(encode.call_count, 2)

    def test_batch_validates_entire_request_before_visual_query(self):
        with TemporaryDirectory() as tmp:
            service = NamedPortionReference(gallery=Path(tmp) / "missing.npz")
            names = [f"dfood_{i:03d}" for i in range(13)]
            service.columns = {name: index for index, name in enumerate(names)}
            image = Image.new("RGB", (20, 20))
            invalid = ([], None, names[0], tuple(names[:2]), names, [names[0], names[0]],
                       [names[0], "dfood_999"], [names[0], [names[1]]])
            with patch.object(service, "_photo_similarity") as encode:
                for value in invalid:
                    with self.subTest(value=value), self.assertRaises(ValueError):
                        service.predict_many(image, value)
                encode.assert_not_called()

    def test_missing_archive(self):
        with TemporaryDirectory() as tmp:
            service=NamedPortionReference(gallery=Path(tmp)/'missing.npz')
            self.assertEqual(service.info(),{'ready':False,'foods':[]})
            with self.assertRaises(RuntimeError):
                service.predict(Image.new('RGB',(20,20)),'dfood_000')

    def test_missing_plate_and_invalid_dish(self):
        with TemporaryDirectory() as tmp:
            service=NamedPortionReference(gallery=Path(tmp)/'missing.npz')
            service.columns={'dfood_042':0}
            with patch('foodcal.named_portion.plate_box',return_value=None) as locator:
                for bad in (42,'dfood_42','米饭',None,'dfood_043'):
                    with self.assertRaises(ValueError):
                        service.predict(Image.new('RGB',(20,20)),bad)
                locator.assert_not_called()
                out=service.predict(Image.new('RGB',(20,20)),'dfood_042')
                self.assertFalse(out['located']); self.assertIsNone(out['reference'])
                self.assertEqual(out['class_name'],'dfood_042')


if __name__=='__main__':
    unittest.main()
