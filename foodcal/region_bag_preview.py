"""Run the frozen local research CLI on an already decoded meal photograph."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts/infer_dfood_region_bags.py'
MANIFEST = ROOT / 'runs/dfood_region_bag_cli_v1/model.json'
SET_DIR = ROOT / 'runs/dfood_set_prediction_v1'
SET_CLI = ROOT / 'scripts/predict_dfood_web_preview.py'
VALIDATION = {
    'set_prediction': dict(reported=217, hits=192, exact_meals=16, matched_g=16.71, inclusive_g=61.51),
    'region_bags': dict(reported=197, hits=179, exact_meals=11, matched_g=17.32, inclusive_g=63.55),
}


class RegionBagPreview:
    def __init__(self):
        self.cli = CLI
        self.model = 'region_bags'
        try:
            assets = json.loads(MANIFEST.read_text())['sha256']
            self.ready = bool(assets) and CLI.is_file() and all((ROOT / name).is_file() for name in assets)
        except (OSError, ValueError, KeyError):
            self.ready = False
        if self.ready and SET_CLI.is_file():
            try:
                spec = json.loads((SET_DIR / 'model.json').read_text())
                if (file_sha256(SET_DIR / 'head.safetensors') == spec['head_sha256']
                        and file_sha256(SET_DIR / 'selection.json') == spec['selection_sha256']
                        and spec['base_sha256'] == assets[str((MANIFEST.parent / 'head.safetensors').relative_to(ROOT))]
                        and spec['gallery_sha256'] == assets[str((MANIFEST.parent / 'references.npz').relative_to(ROOT))]):
                    self.cli = SET_CLI
                    self.model = 'set_prediction'
            except (OSError, ValueError, KeyError):
                pass

    def info(self):
        if not self.ready:
            return {'ready': False}
        result = {'ready': True, 'model': self.model,
                'calibration': {'meals': 69, 'portions': 271, **VALIDATION[self.model]}}
        if self.model == 'set_prediction':
            result['presence_review'] = {'questions': 69, 'present': 16, 'absent': 53}
        return result

    @staticmethod
    def _candidate(row, with_ranges):
        grams = row.get('estimated_g')
        people = row.get('reference_people')
        if (not isinstance(row.get('class_name'), str) or not re.fullmatch(r'dfood_\d{3}', row['class_name'])
                or not isinstance(row.get('name'), str) or not row['name']
                or type(grams) not in (int, float) or not math.isfinite(grams) or not 0 < grams <= 5000
                or type(people) is not int or not 1 <= people <= 9):
            raise RuntimeError('研究预览返回了无效份量，请重试。')
        clean = {k: row[k] for k in ('class_name', 'name', 'estimated_g', 'reference_people')}
        if with_ranges and people == 9:
            bounds = row.get('reference_range_g')
            if (not isinstance(bounds, list) or len(bounds) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                    or not 0 < bounds[0] <= grams <= bounds[1] <= 5000):
                raise RuntimeError('九人实称范围与参考克数不一致。')
            clean['reference_range_g'] = bounds
        return clean

    def predict(self, image, include_review=False):
        if not self.ready:
            raise RuntimeError('本机缺少餐盘逐菜研究模型或参考图库。')
        with TemporaryDirectory(prefix='foodcal-plate-') as directory:
            photo = Path(directory) / 'plate.png'
            output = Path(directory) / 'result.json'
            image.save(photo, format='PNG', compress_level=1)
            with_ranges = include_review and self.model == 'set_prediction'
            command = [sys.executable, str(self.cli), 'predict', str(photo)]
            if with_ranges:
                command.append('--include-review')
            try:
                subprocess.run([*command, '--output', str(output)],
                               cwd=ROOT, check=True, capture_output=True, timeout=85)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('餐盘逐菜分析超时，可以重试或手动添加菜品。') from exc
            except subprocess.CalledProcessError as exc:
                raise RuntimeError('本地研究模型运行失败，请检查研究模型、权重和参考图库。') from exc
            result = json.loads(output.read_text())
        candidates = []
        seen = set()
        for row in result['candidates']:
            item = self._candidate(row, with_ranges)
            code = item['class_name']
            if code in seen:
                raise RuntimeError('研究预览返回了重复菜品。')
            seen.add(code)
            candidates.append(item)
        response = {'located': result['located'], 'candidates': candidates, 'confirmation_required': True}
        if with_ranges and result.get('presence_question') is not None:
            question = self._candidate(result['presence_question'], True)
            if not result['located'] or question['class_name'] in seen or question['reference_people'] != 9:
                raise RuntimeError('待核查菜品与已列候选或实称图库不一致。')
            response['presence_question'] = question
        return response
