"""One shared visual model for the 172 VIREO and ten course dish labels."""
import json
from pathlib import Path

from .runtime import file_sha256
from .vireo_classifier import ENCODER_SHA256, ROOT, VireoFoodClassifier


MODEL_DIR = ROOT / "models/unified-dishes"
LOCAL_DIR = ROOT / "models/unified-dishes-local"
COURSE_SHARED = {"vireo_128": "gyoza", "vireo_169": "spaghetti_bolognese"}
COURSE_EXTRAS = ("pizza", "hamburger", "french_fries", "hot_dog", "fried_rice", "sushi", "ice_cream", "waffles")
CLASS_IDS = [f"vireo_{i:03d}" for i in range(1, 173)] + list(COURSE_EXTRAS)


class UnifiedDishClassifier(VireoFoodClassifier):
    output_count = len(CLASS_IDS)
    model_id = "unified-dishes180-dinov2-base"
    head_digest = "3ddfd6346f88f220e24a7a6d94df123c268743243c80d601f6fcab9b19d8289b"

    @classmethod
    def for_web(cls, course_config, device="cpu"):
        """An explicitly installed local refit leaves the published model and benchmarks intact."""
        if set(course_config["classes"]) != set(COURSE_EXTRAS) | set(COURSE_SHARED.values()):
            return None
        if not (LOCAL_DIR / "selection.json").is_file():
            return cls(course_config, device)
        selected = json.loads((LOCAL_DIR / "selection.json").read_text(encoding="utf-8"))
        for name, key in (("protocol.json", "protocol_sha256"), ("class_ids.json", "class_ids_sha256"),
                          ("head.safetensors", "head_sha256"), ("validation.json", "validation_sha256")):
            if not (LOCAL_DIR / name).is_file() or file_sha256(LOCAL_DIR / name) != selected.get(key):
                raise ValueError(f"本机单菜模型文件与选模记录不一致：{name}")
        protocol = json.loads((LOCAL_DIR / "protocol.json").read_text(encoding="utf-8"))
        if (protocol.get("encoder_sha256") != ENCODER_SHA256 or protocol.get("encoder_dtype") != "torch.float32"
                or json.loads((LOCAL_DIR / "class_ids.json").read_text(encoding="utf-8")) != CLASS_IDS):
            raise ValueError("本机单菜模型与 180 类菜名或骨干不匹配。")
        model = cls(course_config, device, model_dir=LOCAL_DIR)
        model.head_digest = selected["head_sha256"]
        model.model_id = "unified-dishes180-dinov2-base-local"
        model.mps_autocast = protocol.get("mps_autocast") is True
        return model

    def __init__(self, course_config, device="cpu", *, model_dir=MODEL_DIR):
        super().__init__(device, head_file=Path(model_dir) / "head.safetensors")
        self.ids_file = Path(model_dir) / "class_ids.json"
        course_names = dict(zip(course_config["classes"], course_config["class_names_zh"], strict=True))
        self.course_rows = [{"class_name": key, "name_zh": course_names[key]} for key in course_names]
        shared_ids = {alias: vireo_id for vireo_id, alias in COURSE_SHARED.items()}
        self.food_indices = [CLASS_IDS.index(shared_ids.get(key, key)) for key in course_names]
        self.all_rows = []
        for key, label in zip(CLASS_IDS[:172], self.labels, strict=True):
            public_id = COURSE_SHARED.get(key, key)
            self.all_rows.append({"class_name": public_id, "name_zh": course_names.get(public_id, label["name_zh"]),
                                  "vireo_id": key, "legacy_class": label["legacy_class"]})
        self.all_rows.extend({"class_name": key, "name_zh": course_names[key]} for key in COURSE_EXTRAS)

    @property
    def available(self):
        return super().available and self.ids_file.is_file()

    @property
    def metadata(self):
        # This view also serves explicitly Chinese-only predictions over its first 172 rows.
        return {**super().metadata, "training_dataset": "VIREO Food-172 + Food-101 (10 classes)",
                "output_class_count": self.output_count}

    def _load(self):
        if self.encoder is None and json.loads(self.ids_file.read_text(encoding="utf-8")) != CLASS_IDS:
            raise ValueError("统一分类头的菜品顺序与训练记录不符。")
        super()._load()

    def predict_scoped(self, images, profile):
        logits = self._logits(images)
        if profile == "auto":
            rows = self.all_rows
        elif profile == "food101":
            logits = logits[:, self.food_indices]
            rows = self.course_rows
        else:
            raise ValueError("无效的单菜识别范围。")
        scores, indices = logits.softmax(dim=-1).topk(3)
        return [[{**rows[idx], "probability": score, "model_profile": "unified"}
                 for idx, score in zip(ids, values, strict=True)]
                for ids, values in zip(indices.tolist(), scores.tolist(), strict=True)]
