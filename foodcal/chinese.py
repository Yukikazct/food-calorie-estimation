"""Pinned external ChineseFoodNet classifier, separate from project Food-101.

The 114 output indices are preserved verbatim, including duplicate English
names. Softmax scores rank the closed label set; they do not prove correctness
or food presence, and no image-derived mass is provided by this model.
"""
import hashlib
import json
from pathlib import Path
import threading

MODEL_ID = "Albertbeta123/resnet-50-chinese-food"
REVISION = "1ce5801e5905f15de1c4e55c89ef2a8cd6d6a97c"
WEIGHTS_SHA256 = "301c5262348a25beeb782d11cbd083dfad8d478f92672ef5a237b4f557d79849"
# Pinned upstream Git blob hashes for ordinary files, LFS SHA-256 for weights.
FILES = {
    "config.json": (8462, "34a01c98f3a989222835d5061d5c31ea1fbc9bdf"),
    "preprocessor_config.json": (352, "8228c2b6b7368920da26fa97ecf6b616791fd03d"),
    "metadata.json": (8586, "de8b7830ef551a3c3caf2abc56abf09e8407bf09"),
    "README.md": (1445, "6f2954d93f7ac1646dcf68d61398efeca358a57b"),
    "model.safetensors": (95221032, WEIGHTS_SHA256),
}

# Translations follow the upstream names rather than inventing a recipe.
# Ambiguous originals remain explicit; indices 006/007 are not collapsed.
LABELS = (
    ("Mapo Tofu", "麻婆豆腐"),
    ("Home style sauteed Tofu", "家常豆腐"),
    ("Fried Tofu", "炸豆腐"),
    ("Bean curd", "豆腐（做法待核对）"),
    ("Stinky tofu", "臭豆腐"),
    ("Potato silk", "土豆丝"),
    ("Pan fried potato", "煎土豆（原类别006）"),
    ("Pan fried potato", "煎土豆（原类别007）"),
    ("Braised beans with potato", "土豆炖豆角"),
    ("Fried Potato, Green Pepper & Eggplant", "地三鲜"),
    ("French fries", "薯条"),
    ("Yu-Shiang Eggplant", "鱼香茄子"),
    ("Mashed garlic eggplant", "蒜泥茄子"),
    ("Eggplant with mince pork", "肉末茄子"),
    ("Spicy cabbage", "辣白菜"),
    ("Sour cabbage", "酸白菜"),
    ("Steamed Baby Cabbage", "清蒸娃娃菜"),
    ("Shredded cabbage", "卷心菜丝"),
    ("Sauteed Lettuce in Oyster Sauce", "蚝油生菜"),
    ("Saute vegetable", "炒青菜"),
    ("tumis kangkung", "炒空心菜"),
    ("Lettuce with smashed garlic", "蒜蓉生菜"),
    ("Sauteed spainch", "炒菠菜"),
    ("Sauteed bean sprouts", "炒豆芽"),
    ("Sauteed broad beans", "炒蚕豆"),
    ("Soybean", "黄豆（做法待核对）"),
    ("Broccoli with Oyster Sauce", "蚝油西兰花"),
    ("Deep Fried lotus root", "炸藕片"),
    ("Lotus root", "莲藕（做法待核对）"),
    ("Tomato salad", "凉拌西红柿"),
    ("Gizzard", "禽胗（做法待核对）"),
    ("Black Fungus in Vinegar Sauce", "醋拌木耳"),
    ("Cucumber in Sauce", "凉拌黄瓜"),
    ("peanut", "花生（做法待核对）"),
    ("Seaweed salad", "凉拌海带"),
    ("Chinese Yam in Hot Toffee", "拔丝山药"),
    ("Fried Yam", "炒山药"),
    ("Fried beans", "炒豆角"),
    ("Oyster mushroom", "平菇（做法待核对）"),
    ("stuffed bitter melon", "酿苦瓜"),
    ("sauteed bitter melon", "炒苦瓜"),
    ("pepper with tiger skin", "虎皮青椒"),
    ("Yuba salad", "凉拌腐竹"),
    ("fried cauliflower", "炒菜花"),
    ("Sauteed Sweet Corn with Pine Nuts", "松仁玉米"),
    ("Sauted Chinese Greens with Mushrooms", "香菇青菜"),
    ("Spiced mushroom", "调味蘑菇（做法待核对）"),
    ("Celery and tofu", "芹菜豆腐"),
    ("Sauteed Lily Bulbs and Celery", "西芹百合"),
    ("Leak and tofu", "韭菜豆腐（原标签Leak and tofu）"),
    ("Scrambled egg with tomato", "西红柿炒鸡蛋"),
    ("Scrambled Egg with Leek", "韭菜炒鸡蛋"),
    ("Scrambled Egg with cucumber", "黄瓜炒鸡蛋"),
    ("Steamed egg custard", "蒸蛋羹"),
    ("Pork liver", "猪肝（做法待核对）"),
    ("Pig ears", "猪耳（做法待核对）"),
    ("roast pork", "烤猪肉"),
    ("Steamed pork with rice powder", "粉蒸肉"),
    ("Sweet and sour spareribs", "糖醋排骨"),
    ("Braised spareribs with kelp", "海带炖排骨"),
    ("Cola Chicken wings", "可乐鸡翅"),
    ("Chicken Feet with Pickled Peppers", "泡椒凤爪"),
    ("Chicken Feet with black bean sauce", "豉汁凤爪"),
    ("Steamed Chicken with Chili Sauce", "辣汁蒸鸡"),
    ("Roast goose", "烧鹅"),
    ("Boiled chicken", "白切鸡"),
    ("Saute Spicy Chicken", "辣炒鸡（原类别066）"),
    ("Steamed Chicken with Mushroom", "香菇蒸鸡"),
    ("chicken braised with brown sauce", "红烧鸡"),
    ("Soy sauce chicken", "酱油鸡"),
    ("Spicy Chicken", "辣子鸡（原类别070）"),
    ("Kung Pao Chicken", "宫保鸡丁"),
    ("Stewed Chicken with Three Cups Sauce", "三杯鸡"),
    ("Shredded chicken", "手撕鸡"),
    ("Fried chicken drumsticks", "炸鸡腿"),
    ("Beer duck", "啤酒鸭"),
    ("Scalloped pork or lamb kidneys", "腰花（具体做法待核对）"),
    ("Braised pork", "红烧肉"),
    ("Braised beef", "红烧牛肉"),
    ("Beef Seasoned with Soy Sauce", "酱牛肉"),
    ("Sirloin tomatoes", "番茄牛腩"),
    ("Stewed sirloin potatoes", "土豆炖牛腩"),
    ("Sauteed Beef Fillet with Hot Green Pepper", "青椒炒牛柳"),
    ("Pork with salted vegetable", "咸菜猪肉"),
    ("Double cooked pork slices", "回锅肉"),
    ("Braised Pork with Vermicelli", "猪肉炖粉条"),
    ("Boiled Shredded pork in chili oil", "水煮肉丝"),
    ("Fried Sweet and Sour Tenderloin", "糖醋里脊"),
    ("Cripsy sweet & sour pork slices", "酥脆糖醋肉片（原类别088）"),
    ("Pot bag meat", "锅包肉（原类别089）"),
    ("Shredded Pork with Vegetables", "蔬菜炒肉丝"),
    ("Tiger lily buds in Baconic", "Tiger lily buds in Baconic（原标签待核对）"),
    ("Sauteed Shredded Pork in Sweet Bean Sauce", "京酱肉丝"),
    ("Shredded pork with bean", "豆角炒肉丝"),
    ("Braised pig feet with soy sauce", "红烧猪蹄"),
    ("Tripe", "肚丝（食材和做法待核对）"),
    ("Shredded pork and green pepper", "青椒肉丝"),
    ("Yu-Shiang Shredded Pork", "鱼香肉丝"),
    ("Braised Fungus with pork slice", "木耳烧肉片"),
    ("Sauteed Sliced Pork,Eggs and Black Fungus", "木须肉"),
    ("Lettuce shredded meat", "莴笋肉丝"),
    ("Sauteed Vermicelli with Spicy Minced Pork", "蚂蚁上树"),
    ("Fried Lamb with Cumin", "孜然羊肉"),
    ("Lamb shashlik", "羊肉串"),
    ("Sauteed Sliced Lamb with Scallion", "葱爆羊肉"),
    ("Stewed Pork Ball in Brown Sauce", "红烧狮子头"),
    ("Boiled Fish with Picked Cabbage and Chili", "酸菜鱼"),
    ("grilled fish", "烤鱼"),
    ("Sweet and sour fish", "糖醋鱼"),
    ("Sweet and Sour Mandarin Fish", "糖醋鳜鱼"),
    ("Braised Hairtail in Brown Sauce", "红烧带鱼"),
    ("Steamed Fish Head with Diced Hot Red Peppers", "剁椒鱼头"),
    ("Fish Filets in Hot Chili Oil", "水煮鱼片"),
    ("Steamed Perch", "清蒸鲈鱼"),
)


def asset_digest(path, size, expected):
    """Verify pinned Git/LFS content without executing serialized Python."""
    hasher = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:
        hasher.update(f"blob {size}\0".encode())
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_config(config):
    labels = {str(index): name for index, (name, _) in enumerate(LABELS)}
    actual = config.get("id2label") if isinstance(config, dict) else None
    if isinstance(actual, dict):
        actual = {str(key): value for key, value in actual.items()}
    if (not isinstance(config, dict) or config.get("model_type") != "resnet"
            or actual != labels
            or config.get("architectures") != ["ResNetForImageClassification"]):
        raise ValueError("中餐模型配置与固定114类输出索引不一致")


class ChineseFoodClassifier:
    def __init__(self, model_dir="models/chinese-food-resnet50", device="cpu"):
        self.model_dir, self.device = Path(model_dir), device
        self.model = self.processor = None
        self.lock = threading.Lock()
        self._state = "unloaded"
        self.load_error = None

    @property
    def available(self):
        return all((self.model_dir / name).is_file() for name in (*FILES, "provenance.json"))

    @property
    def state(self):
        return self._state if self.available else "not_installed"

    @property
    def classes(self):
        return [{"id": f"chinese_{index:03d}", "name": translated, "name_en": name,
                 "nutrition_ready": False} for index, (name, translated) in enumerate(LABELS)]

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "revision": REVISION,
                "weights_sha256": WEIGHTS_SHA256, "license": "Apache-2.0",
                "device": str(self.device), "class_count": len(LABELS),
                "weights_source": "external_supervised_classifier",
                "upstream_training_dataset": "ChineseFoodNet",
                "project_training": False, "image_processing": "local_only",
                "score_meaning": "closed-set softmax score, not probability of correctness",
                "scope": "Chinese dish candidates; does not infer grams; no project accuracy claim",
                "unsupported_examples": ["米饭", "面条", "包子", "饺子"],
                "upstream_reported_metrics": {"accuracy": 0.7536326744338264,
                                              "macro_f1": 0.7409474216192992,
                                              "independently_verified": False}}

    def _verify_assets(self):
        if not self.available:
            raise RuntimeError("中餐模型尚未安装；请运行 scripts/download_chinese_food_model.py。")
        for name, (size, expected) in FILES.items():
            path = self.model_dir / name
            if path.stat().st_size != size or asset_digest(path, size, expected) != expected:
                raise ValueError(f"中餐模型资产校验失败：{name}；原文件已保留，请重新核对模型来源。")
        provenance = json.loads((self.model_dir / "provenance.json").read_text(encoding="utf-8"))
        if provenance.get("model_id") != MODEL_ID or provenance.get("revision") != REVISION:
            raise ValueError("中餐模型来源或版本不符合固定协议")
        validate_config(json.loads((self.model_dir / "config.json").read_text(encoding="utf-8")))

    def _load(self):
        if self.model is not None:
            return
        self._state, self.load_error = "loading", None
        try:
            self._verify_assets()
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            from .model import resolve_device
            processor = AutoImageProcessor.from_pretrained(self.model_dir, local_files_only=True, use_fast=False)
            model = AutoModelForImageClassification.from_pretrained(
                self.model_dir, local_files_only=True, use_safetensors=True)
            validate_config(model.config.to_dict())
            effective_device = resolve_device(self.device)
            model = model.to(effective_device).eval()
        except Exception as exc:
            self.model = self.processor = None
            self._state = "failed"
            self.load_error = "中餐模型加载失败；请核对模型文件和运行设备，可重试。"
            raise RuntimeError(self.load_error) from exc
        self.processor, self.model, self.device = processor, model, effective_device
        self._state = "ready"

    def predict(self, images):
        from PIL import Image, ImageOps
        if not isinstance(images, list) or len(images) > 12 or any(not isinstance(image, Image.Image) for image in images):
            raise ValueError("中餐识别需要不超过12张PIL图片")
        if not images:
            return []
        prepared = [ImageOps.exif_transpose(image).convert("RGB") for image in images]
        import torch
        with self.lock, torch.inference_mode():
            try:
                self._load()
                inputs = self.processor(images=prepared, return_tensors="pt").to(self.device)
                logits = self.model(**inputs).logits
                if tuple(logits.shape) != (len(images), len(LABELS)) or not torch.isfinite(logits).all():
                    raise ValueError("中餐模型输出形状或数值无效")
                scores, indices = logits.float().softmax(dim=-1).topk(3, dim=-1)
                return [[{"class_name": f"chinese_{index:03d}", "name_zh": LABELS[index][1],
                          "probability": score} for score, index in zip(row_scores, row_indices)]
                        for row_scores, row_indices in zip(scores.cpu().tolist(), indices.cpu().tolist())]
            except Exception as exc:
                self.model = self.processor = None
                self._state = "failed"
                if self.load_error is None:
                    self.load_error = "中餐识别未完成，可重试；不会自动替换为西餐类别。"
                raise RuntimeError(self.load_error) from exc
