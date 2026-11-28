"""Model-output contracts; artificial strings do not establish accuracy."""
import unittest
from unittest.mock import patch

from PIL import Image

from foodcal.open_food import MEAL_SCENE_PROMPT, OpenFoodRecognizer, food_id, parse_foods, parse_meal_scene, validate_catalog


class OpenFoodTests(unittest.TestCase):
    def test_normalized_xyxy_fence_and_two_visible_foods(self):
        result = parse_foods('```json\n[{"label":"宫保鸡丁","bbox_2d":[100,200,800,900]},{"label":"米饭","bbox_2d":[600,0,900,100]}]\n```', (1000, 800))
        self.assertEqual([row['name_zh'] for row in result['foods']], ['宫保鸡丁', '米饭'])
        self.assertEqual(result['foods'][0]['polygon'][0], [.1, .2])
        self.assertEqual(result['foods'][1]['bbox'], [.6, 0., .9, .1])
        self.assertTrue(all('probability' not in row and 'grams' not in row for row in result['foods']))
        self.assertTrue(all(not row['nutrition_ready'] for row in result['catalog']))

    def test_invalid_model_boxes_or_json_do_not_get_replacement_boxes(self):
        for text in ('[] trailing', '```json\n[]', '{}',
                     '[{"label":"饭","bbox_2d":[10,20,5,100]}]',
                     '[{"label":"饭","bbox_2d":[true,20,100,100]}]',
                     '[{"label":"饭","bbox_2d":[0,0,1001,100]}]',
                     '[{"label":"饭","bbox_2d":[0,0,1e200,100]}]',
                     '[{"label":"饭","bbox_2d":[0,0,1,1]}]',
                     '[{"label":"饭","bbox_2d":[0,0,20,1000]}]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_foods(text, (100, 100))
        self.assertEqual(parse_foods('[]', (100, 100))['foods'], [])

    def test_names_catalogs_and_repeated_portions(self):
        first, normalized = food_id('  米饭  ')
        self.assertEqual(normalized, '米饭')
        valid = [{'id': first, 'name': '米饭', 'nutrition_ready': False}]
        self.assertEqual(validate_catalog(valid), valid)
        with self.assertRaises(ValueError):
            validate_catalog([{**valid[0], 'nutrition_ready': True}])
        with self.assertRaises(ValueError):
            validate_catalog([{**valid[0], 'id': 'pizza'}])
        with self.assertRaises(ValueError):
            food_id('饭\x00')
        result = parse_foods('[{"label":"饭","bbox_2d":[0,0,500,500]},{"label":"饭","bbox_2d":[0,0,500,500]},{"label":"饭","bbox_2d":[500,500,1000,1000]}]', (100, 100))
        self.assertEqual(len(result['foods']), 2)
        self.assertEqual(len(result['catalog']), 1)

    def test_model_failure_is_retryable_without_default_predictions(self):
        recognizer = OpenFoodRecognizer('models/nonexistent-open-food-test')
        with self.assertRaises(RuntimeError):
            recognizer.predict(Image.new('RGB', (100, 100)))
        self.assertFalse(recognizer.available)
        self.assertIsNone(recognizer.model)
        recognizer.model = object()
        with patch.object(recognizer, '_generate', return_value='not json'):
            with self.assertRaises(RuntimeError):
                recognizer.predict(Image.new('RGB', (100, 100)))
        self.assertEqual(recognizer._state, 'failed')
        with patch.object(recognizer, '_generate', return_value='[]'):
            self.assertEqual(recognizer.predict(Image.new('RGB', (100, 100)))['foods'], [])
        self.assertEqual(recognizer._state, 'ready')

    def test_schema_failure_has_one_bounded_retry_without_invented_boxes(self):
        recognizer = OpenFoodRecognizer('models/nonexistent-open-food-test')
        recognizer.model = object()
        with patch.object(recognizer, '_generate', side_effect=['[{"label":"菜"}]', '[]']) as generate:
            result = recognizer.predict(Image.new('RGB', (100, 100)))
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result['metadata']['generation_attempts'], 2)
        self.assertEqual(result['foods'], [])

    def test_meal_scene_parser_uses_only_frozen_enum(self):
        self.assertEqual(parse_meal_scene(' {"scene":"drink_only"} '), 'drink_only')
        self.assertEqual(parse_meal_scene('```json\n{"scene":"mixed"}\n```'), 'mixed')
        self.assertEqual(parse_meal_scene('{"scene":"solid_food"}'), 'solid_food')
        self.assertEqual(parse_meal_scene('{"scene":"uncertain"}'), 'uncertain')
        for bad in (None, 'drink_only', '{"scene":"beverage"}', '{"scene":true}',
                    '{"scene":"drink_only","grams":150}', '{"scene":"drink_only"} text',
                    '```json\n{"scene":"drink_only"}', '[{"scene":"drink_only"}]'):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_meal_scene(bad))

    def test_meal_scene_reuses_lock_and_fails_open(self):
        recognizer = OpenFoodRecognizer('models/nonexistent-open-food-test')
        self.assertIsNone(recognizer.meal_scene(Image.new('RGB', (50, 60))))
        recognizer.model = object()
        recognizer._state = 'ready'
        image = Image.new('L', (50, 60))

        def mock_generate(rgb, prompt, *, max_tokens, seed):
            self.assertTrue(recognizer.lock.locked())
            self.assertEqual((rgb.mode, rgb.size), ('RGB', image.size))
            self.assertEqual((prompt, max_tokens, seed), (MEAL_SCENE_PROMPT, 40, 20261128))
            return '{"scene":"drink_only"}'

        with patch.object(recognizer, '_generate', side_effect=mock_generate) as generate:
            self.assertIsNone(recognizer.meal_scene(None))
            self.assertEqual(recognizer.meal_scene(image), 'drink_only')
            generate.assert_called_once()
        with patch.object(recognizer, '_generate', side_effect=RuntimeError('generation failed')):
            self.assertIsNone(recognizer.meal_scene(image))
        self.assertEqual(recognizer._state, 'ready')


if __name__ == '__main__':
    unittest.main()
