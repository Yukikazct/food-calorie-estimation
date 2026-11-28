import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from unittest.mock import Mock

from PIL import Image
from foodcal.region_bag_preview import RegionBagPreview
from foodcal.runtime import file_sha256


class RegionBagPreviewTests(unittest.TestCase):
    def setUp(self):
        self.service = RegionBagPreview()
        self.service.ready = True
        self.image = Image.new('RGB', (24, 24))

    def test_empty_preview_has_no_energy_or_confirmed_items(self):
        for located in (False, True):
            def write_empty(command, **_):
                Path(command[-1]).write_text(json.dumps({'located': located, 'candidates': [],
                    'candidate_kcal_sum_preview': None}))
            with self.subTest(located=located), patch('foodcal.region_bag_preview.subprocess.run', write_empty):
                result = self.service.predict(self.image)
                self.assertEqual(result, {'located': located, 'confirmation_required': True, 'candidates': []})

    def test_unavailable_and_timeout_allow_manual_flow(self):
        self.service.ready = False
        with self.assertRaisesRegex(RuntimeError, '缺少'):
            self.service.predict(self.image)
        self.service.ready = True
        with patch('foodcal.region_bag_preview.subprocess.run', side_effect=subprocess.TimeoutExpired('predict',85)):
            with self.assertRaisesRegex(RuntimeError, '超时'):
                self.service.predict(self.image)

    def test_frozen_set_and_legacy_fallback_report_their_own_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prior, current = root / 'baseline', root / 'set'
            prior.mkdir()
            current.mkdir()
            baseline_cli, set_cli = root / 'baseline.py', root / 'set.py'
            assets = [prior / 'head.safetensors', prior / 'references.npz']
            for path in [baseline_cli, set_cli, *assets, current / 'head.safetensors', current / 'selection.json']:
                path.write_text(path.name)
            (prior / 'model.json').write_text(json.dumps({'sha256': {
                str(p.relative_to(root)): file_sha256(p) for p in assets}}))
            (current / 'model.json').write_text(json.dumps({
                'head_sha256': file_sha256(current / 'head.safetensors'),
                'selection_sha256': file_sha256(current / 'selection.json'),
                'base_sha256': file_sha256(assets[0]), 'gallery_sha256': file_sha256(assets[1])}))
            with patch.multiple('foodcal.region_bag_preview', ROOT=root, CLI=baseline_cli,
                                SET_DIR=current, SET_CLI=set_cli, MANIFEST=prior / 'model.json'):
                selected = RegionBagPreview()
                self.assertEqual((selected.cli, selected.info()['calibration']['hits']), (set_cli, 192))
                (current / 'head.safetensors').unlink()
                baseline = RegionBagPreview()
                self.assertEqual((baseline.cli, baseline.info()['calibration']['hits']), (baseline_cli, 179))
                assets[1].unlink()
                self.assertEqual(RegionBagPreview().info(), {'ready': False})

    def test_preview_omits_automatic_energy_and_preserves_reference_count(self):
        suggestion = {'class_name':'dfood_015', 'name':'杂粮饭', 'estimated_g':191., 'reference_people':9}
        def write_result(command, **_):
            Path(command[-1]).write_text(json.dumps({'located':True, 'estimated_kcal_preview':224.4,
                'candidates':[dict(suggestion, estimated_kcal_preview=224.4)]}))
        with patch('foodcal.region_bag_preview.subprocess.run', write_result):
            result = self.service.predict(self.image)
        self.assertEqual(result, {'located':True, 'candidates':[suggestion], 'confirmation_required':True})

    def test_opt_in_question_is_separate_and_only_nine_people_provide_bounds(self):
        self.service.model = 'set_prediction'
        nine = {'class_name':'dfood_015','name':'杂粮饭','estimated_g':191.,'reference_people':9,'reference_range_g':[136.,237.]}
        few = {'class_name':'dfood_023','name':'例菜','estimated_g':30.,'reference_people':3}
        question = dict(nine,class_name='dfood_062',name='白菜肉丸',estimated_g=136.,reference_range_g=[125.,152.])
        def output(command, **kwargs):
            self.assertIn('--include-review',command)
            Path(command[-1]).write_text(json.dumps({'located':True,'candidates':[nine,dict(few,reference_range_g=[1.,100.])],
                'presence_question':dict(question,kcal=136.)}))
        with patch('foodcal.region_bag_preview.subprocess.run', output):
            rich = self.service.predict(self.image,include_review=True)
        self.assertEqual(rich,{'located':True,'candidates':[nine,few],'presence_question':question,'confirmation_required':True})

    def test_opt_in_rejects_inverted_ranges_and_duplicate_or_unsupported_question(self):
        self.service.model = 'set_prediction'
        base = {'class_name':'dfood_015','name':'杂粮饭','estimated_g':191.,'reference_people':9,'reference_range_g':[136.,237.]}
        for branch in (dict(base),dict(base,class_name='dfood_062',reference_people=8),
                       dict(base,class_name='dfood_062',reference_range_g=[200.,170.])):
            def output(command, **kwargs):
                Path(command[-1]).write_text(json.dumps({'located':True,'candidates':[base],'presence_question':branch}))
            with self.subTest(branch=branch), patch('foodcal.region_bag_preview.subprocess.run', output):
                with self.assertRaises(RuntimeError):
                    self.service.predict(self.image,include_review=True)

    def test_legacy_fallback_accepts_new_client_without_optional_fields(self):
        self.service.model = 'region_bags'
        row = {'class_name':'dfood_015','name':'杂粮饭','estimated_g':191.,'reference_people':9}
        def output(command, **kwargs):
            self.assertNotIn('--include-review',command)
            Path(command[-1]).write_text(json.dumps({'located':True,'candidates':[row]}))
        with patch('foodcal.region_bag_preview.subprocess.run', output):
            self.assertEqual(self.service.predict(self.image,include_review=True),{'located':True,'candidates':[row],'confirmation_required':True})
        self.assertNotIn('presence_review',self.service.info())

    def test_endpoint_only_enables_presence_review_with_explicit_boolean(self):
        from foodcal.web import FoodApp
        proxy = Mock()
        proxy._decode_image.return_value = self.image
        FoodApp.preview_plate_dishes(proxy,{'image':'placeholder'})
        proxy.region_bag_preview.predict.assert_called_once_with(self.image)
        proxy.region_bag_preview.predict.reset_mock()
        FoodApp.preview_plate_dishes(proxy,{'image':'placeholder','include_review':True})
        proxy.region_bag_preview.predict.assert_called_once_with(self.image,include_review=True)
        with self.assertRaises(ValueError):
            FoodApp.preview_plate_dishes(proxy,{'image':'placeholder','include_review':'true'})

    def test_optional_drink_advisory_preserves_candidates_and_fails_open(self):
        from foodcal.web import FoodApp

        proxy = Mock()
        proxy._decode_image.return_value = self.image
        registered = {"located": True, "confirmation_required": True, "candidates": [{"class_name": "dfood_000"}]}
        proxy.region_bag_preview.predict.return_value = registered
        recognizer = proxy._open_model.return_value
        recognizer.state = "ready"
        request = {"image": "placeholder", "include_scene": True}

        recognizer.meal_scene.return_value = "drink_only"
        result = FoodApp.preview_plate_dishes(proxy, request)
        self.assertEqual(result, {**registered, "possible_drink_only": True})
        self.assertNotIn("possible_drink_only", registered)

        for scene in ("solid_food", "mixed", "uncertain", None):
            with self.subTest(scene=scene):
                recognizer.meal_scene.return_value = scene
                self.assertEqual(FoodApp.preview_plate_dishes(proxy, request), registered)
        recognizer.meal_scene.side_effect = RuntimeError("local model unavailable")
        self.assertEqual(FoodApp.preview_plate_dishes(proxy, request), registered)
        with self.assertRaises(ValueError):
            FoodApp.preview_plate_dishes(proxy, {**request, "include_scene": "true"})

        recognizer.meal_scene.reset_mock()
        proxy.region_bag_preview.predict.return_value = {**registered, "candidates": []}
        FoodApp.preview_plate_dishes(proxy, request)
        recognizer.meal_scene.assert_not_called()
