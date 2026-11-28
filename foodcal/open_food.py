"""Local open-vocabulary dish names and boxes; no invented scores or grams."""
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import unicodedata

from PIL import Image, ImageOps

from .regions import MAX_REGIONS, MIN_REGION_PIXELS
from .runtime import file_sha256

MODEL_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
REVISION = "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"
ASSETS = {
    "model.safetensors": "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb",
    "config.json": "6e992843f82cbaf02e8eae2f1c803f8a56f70951fa8a1f30fc1bf8d9ec2d7ec3",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5",
    "chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    "chat_template.jinja": "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    "preprocessor_config.json": "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",
    "added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "generation_config.json": "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
    "model.safetensors.index.json": "30ba24b1c93436450f2e202de402058ecea7417cf66785d4c73e52d1575e6d97",
    "video_preprocessor_config.json": "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1",
}
PROMPT = ('请识别图片中所有可见的食物，只输出JSON数组。每项代表一份菜品或主食，不要把同一道菜的肉、豆腐或蔬菜等原料拆成多个菜品，不要框出盘子、碗或餐具。'
          '每项格式为{"label":"食物中文名称","bbox_2d":[x1,y1,x2,y2]}。bbox_2d是食物可见部分的外接矩形，顺序为左上角x、左上角y、右下角x、右下角y，'
          '坐标使用相对于整张图片的0到1000整数。最多12项。不能确认具体菜名时使用可观察的概括名称，不要猜测完全被挡住的食物。不要输出重量、克数、热量、概率、解释或Markdown代码块。')
FORMAT_RETRY = ('上次回答未通过JSON或位置格式校验，请重新查看原图并定位完整菜品。'
                '每个数组元素必须同时具有label和bbox_2d两个字段。bbox_2d必须是四个0至1000的数字，'
                '依次为左、上、右、下，左小于右，上小于下。不要只列原料名称。\n')
MEAL_SCENES = frozenset({"drink_only", "solid_food", "mixed", "uncertain"})
MEAL_SCENE_SEED = 20261128
MEAL_SCENE_MAX_TOKENS = 40
MEAL_SCENE_PROMPT = (
    '根据整张图片的真实可见内容判断饮食场景。只输出一个JSON对象，例如{"scene":"uncertain"}，不要写解释。'
    'scene只能是下面四项之一：'
    'drink_only：能清楚看到单独的饮料（如咖啡、茶、奶茶、汽水或啤酒），或明确可辨认的饮料包装，且没有独立可食的菜、主食或点心。'
    'solid_food：能看到正餐、主食、零食或甜点，但没有明确饮料；米饭、泡面、汤、粥都按食物处理。'
    'mixed：同时有明确饮料和独立可食的食物。'
    'uncertain：视野不足、普通杯子或无明确标签的不透明容器，其内容看不清，或没有辨认到食物和饮料。'
    '不要把盛饭或汤的碗当成饮料。不要仅因为看到杯、瓶、碗或包装就猜测其内容。'
)


def parse_meal_scene(text):
    if not isinstance(text, str):
        return None
    content = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
    if fence:
        content = fence[1]
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if isinstance(parsed, dict) and set(parsed) == {"scene"} and isinstance(parsed["scene"], str) and parsed["scene"] in MEAL_SCENES:
        return parsed["scene"]
    return None


def _food_rgb(image):
    if not isinstance(image, Image.Image) or min(image.size) <= 0 or image.width * image.height > 20_000_000:
        raise ValueError("开放菜品识别需要不超过2000万像素的有效图片")
    return ImageOps.exif_transpose(image).convert("RGB")


def food_id(name):
    if not isinstance(name, str):
        raise ValueError("食物名称必须是文字")
    name = unicodedata.normalize("NFKC", name).strip()
    if not name or len(name) > 80 or any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("食物名称为空、过长或包含控制字符")
    return "open_food_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:20], name


def validate_catalog(value, maximum=256):
    """Keep portable user-reviewed names without granting nutrition readiness."""
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError("开放识别的菜品目录无效")
    result, identifiers = [], set()
    for row in value:
        if not isinstance(row, dict):
            raise ValueError("开放菜品条目无效")
        identifier, name = food_id(row.get("name"))
        if row.get("id") != identifier or identifier in identifiers:
            raise ValueError("开放菜品名称与编号不一致或重复")
        if row.get("nutrition_ready") is not None and row.get("nutrition_ready") is not False:
            raise ValueError("开放菜品不能自行声明营养来源已核验")
        identifiers.add(identifier)
        result.append({"id": identifier, "name": name, "nutrition_ready": False})
    return result


def parse_foods(text, size):
    if not isinstance(text, str) or len(text) > 100_000:
        raise ValueError("开放识别未返回有效文字")
    content = text.strip()
    if content.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if match is None:
            raise ValueError("开放识别JSON围栏不完整")
        content = match.group(1)
    rows = json.loads(content)
    if not isinstance(rows, list) or len(rows) > 64:
        raise ValueError("开放识别需要有界食物数组")
    width, height = size
    if min(width, height) <= 0:
        raise ValueError("图片尺寸无效")
    foods, catalog, names, seen = [], [], set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("开放识别食物条目无效")
        identifier, name = food_id(row.get("label"))
        box = row.get("bbox_2d")
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not 0 <= v <= 1000 or not math.isfinite(v) for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("开放识别需要0到1000范围的xyxy食物框")
        if ((box[2] - box[0]) * (box[3] - box[1]) * width * height / 1_000_000 < MIN_REGION_PIXELS
                or (box[2] - box[0]) * width / 1000 < 4
                or (box[3] - box[1]) * height / 1000 < 4):
            raise ValueError("开放识别返回的区域过小")
        key = (identifier, tuple(box))
        if key in seen:
            continue
        seen.add(key)
        left, top, right, bottom = [float(value) / 1000 for value in box]
        foods.append({"id": f"open{len(foods) + 1}", "class_name": identifier,
                      "name_zh": name, "bbox": [left, top, right, bottom],
                      "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]],
                      "bbox_2d": box})
        if identifier not in names:
            names.add(identifier)
            catalog.append({"id": identifier, "name": name, "nutrition_ready": False})
    count = len(foods)
    return {"foods": foods[:MAX_REGIONS], "catalog": catalog,
            "selection": {"candidate_count": count, "returned_count": min(count, MAX_REGIONS),
                          "truncated": count > MAX_REGIONS}}


class OpenFoodRecognizer:
    def __init__(self, model_dir="models/chinese-vlm-qwen3-2b"):
        self.model_dir = Path(model_dir)
        self.model = self.processor = None
        self.lock = threading.Lock()
        self._state, self.load_error = "unloaded", None

    @property
    def available(self):
        return all((self.model_dir / name).is_file() for name in (*ASSETS, "provenance.json"))

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
                "checkpoint_sha256": ASSETS["model.safetensors"], "device": "Apple MLX",
                "weights_source": "external_pretrained_multimodal_model", "project_training": False,
                "image_processing": "local_only", "vocabulary": "open_food_names",
                "geometry": "generated_bounding_boxes_not_segmentation",
                "score_meaning": "no_calibrated_probability_returned", "grams_prediction": False,
                "coordinate_protocol": "xyxy_relative_0_to_1000",
                "temperature": 0., "max_tokens": 768,
                "format_retry_limit": 1,
                "image_processor_size": {"shortest_edge": 65536, "longest_edge": 262144}}

    def _verify_assets(self):
        if not self.available:
            raise ValueError("开放菜品模型尚未安装完整")
        provenance = json.loads((self.model_dir / "provenance.json").read_text())
        if provenance.get("model_id") != MODEL_ID or provenance.get("revision") != REVISION:
            raise ValueError("开放菜品模型版本与固定来源不符")
        for name, expected in ASSETS.items():
            if file_sha256(self.model_dir / name) != expected:
                raise ValueError("开放菜品模型资产校验失败：" + name)

    def _load(self):
        if self.model is not None:
            return
        self._state, self.load_error = "loading", None
        try:
            self._verify_assets()
            from mlx_vlm import load
            model, processor = load(str(self.model_dir), local_files_only=True, trust_remote_code=False)
            processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 262144}
        except Exception as exc:
            self.model = self.processor = None
            self._state = "failed"
            self.load_error = "本机开放菜品模型未能加载；请核对固定模型文件与MLX环境后重试。"
            raise RuntimeError(self.load_error) from exc
        self.model, self.processor, self._state = model, processor, "ready"

    def _generate(self, image, prompt_text=PROMPT, *, max_tokens=768, seed=None):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        prompt = apply_chat_template(self.processor, self.model.config, prompt_text, num_images=1)
        if seed is not None:
            import mlx.core as mx
            mx.random.seed(seed)
        result = generate(self.model, self.processor, prompt, image=[image],
                          temperature=0., max_tokens=max_tokens, verbose=False)
        return result.text

    def meal_scene(self, image):
        """Return a local scene hint, or no hint when inference is unavailable."""
        try:
            rgb = _food_rgb(image)
            with self.lock:
                self._load()
                text = self._generate(rgb, MEAL_SCENE_PROMPT, max_tokens=MEAL_SCENE_MAX_TOKENS, seed=MEAL_SCENE_SEED)
            return parse_meal_scene(text)
        except Exception:
            return None

    def predict(self, image):
        rgb = _food_rgb(image)
        with self.lock:
            self._load()
            try:
                raw = self._generate(rgb)
                attempts = 1
                try:
                    parsed = parse_foods(raw, rgb.size)
                except ValueError:
                    # A bounded schema retry generates new boxes from the same
                    # image; no parser repair or fabricated full-image box.
                    attempts = 2
                    parsed = parse_foods(self._generate(rgb, FORMAT_RETRY + PROMPT), rgb.size)
            except Exception as exc:
                self.load_error = "本机开放识别未完成或返回区域无效；不会虚构菜品、框或克数，可以重试。"
                self._state = "failed"
                raise RuntimeError(self.load_error) from exc
            self._state, self.load_error = "ready", None
            return {**parsed, "metadata": {**self.metadata, "generation_attempts": attempts},
                    "note": "本机视觉模型给出可见菜品名称和位置，范围不限于原十类或114类；可能漏检或误认，请核对。没有生成正确概率或按名称套默认克数。"}
