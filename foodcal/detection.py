"""Local open-vocabulary boxes for the ten supported foods.

This is an external pretrained detector, not a newly trained Food-101 model.
Boxes locate visible evidence; they neither segment occlusion nor infer mass.
"""
import math
from pathlib import Path
import threading

from .regions import MAX_REGIONS, MIN_REGION_PIXELS

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
PROMPTS = {
    "pizza": "pizza", "hamburger": "hamburger", "french_fries": "french fries",
    "hot_dog": "hot dog", "fried_rice": "fried rice", "gyoza": "dumplings",
    "sushi": "sushi", "ice_cream": "ice cream", "waffles": "waffles",
    "spaghetti_bolognese": "spaghetti bolognese",
}
# Broad localization is separate from the 114-way Chinese dish classifier.
CHINESE_STAPLES = {
    "chinese_staple_rice": "米饭", "chinese_staple_noodles": "面条",
    "chinese_staple_baozi": "包子", "chinese_staple_dumplings": "饺子",
    "chinese_staple_congee": "粥", "chinese_staple_mantou": "馒头",
}
CHINESE_PROMPTS = {
    "chinese_staple_rice": "cooked white rice", "chinese_staple_noodles": "noodles",
    "chinese_staple_baozi": "steamed stuffed buns", "chinese_staple_dumplings": "dumplings",
    "chinese_staple_congee": "rice porridge", "chinese_staple_mantou": "steamed buns",
    "chinese_dish_vegetables": "stir fried vegetables", "chinese_dish_meat": "cooked meat",
    "chinese_dish_fish": "cooked fish", "chinese_dish_tofu": "tofu dish",
    "chinese_dish_egg": "cooked eggs", "chinese_dish_soup": "soup",
}
CHINESE_DETECTION_NAMES = {**CHINESE_STAPLES,
    "chinese_dish_vegetables": "蔬菜菜肴", "chinese_dish_meat": "肉类菜肴",
    "chinese_dish_fish": "鱼类菜肴", "chinese_dish_tofu": "豆腐菜肴",
    "chinese_dish_egg": "蛋类菜肴", "chinese_dish_soup": "汤"}
SCORE_THRESHOLD = .30
NMS_IOU = .5
MAX_CANDIDATES = 900


def intersection_over_union(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in (first, second)]
    return intersection / max(areas[0] + areas[1] - intersection, 1e-12)


def select_regions(candidates, size, *, return_summary=False, prompts=None):
    """Clip invalid boxes, suppress duplicates, retain genuinely overlapping foods.

    NMS is per category: an ice-cream box must not erase a waffle beneath it.
    Only nearly identical cross-category boxes are treated as competing labels.
    """
    supported = PROMPTS if prompts is None else prompts
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError("自动定位候选数量超出模型上限")
    width, height = size
    clean = []
    for item in candidates:
        box, score, name = item["bbox"], item["detection_score"], item["detected_class"]
        if name not in supported or not math.isfinite(score) or not SCORE_THRESHOLD <= score <= 1:
            continue
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            continue
        box = [min(1., max(0., float(v))) for v in box]
        w, h = (box[2] - box[0]) * width, (box[3] - box[1]) * height
        if w < 4 or h < 4 or w * h < MIN_REGION_PIXELS:
            continue
        clean.append({**item, "bbox": box})
    selected = []
    for item in sorted(clean, key=lambda item: -item["detection_score"]):
        if any(intersection_over_union(item["bbox"], other["bbox"]) >
               (NMS_IOU if item["detected_class"] == other["detected_class"] else .9)
               for other in selected):
            continue
        selected.append(item)
    candidate_count = len(selected)
    selected = selected[:MAX_REGIONS]
    # Stable reading order for the page, not confidence-ranked calorie items.
    selected.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    for index, item in enumerate(selected, 1):
        left, top, right, bottom = item["bbox"]
        item.update(id=f"auto{index}", polygon=[[left, top], [right, top], [right, bottom], [left, bottom]])
    if return_summary:
        return {"regions": selected,
                "selection": {"candidate_count": candidate_count, "returned_count": len(selected),
                              "truncated": candidate_count > len(selected)}}
    return selected


class FoodDetector:
    def __init__(self, model_dir="models/grounding-dino-tiny", device="cpu"):
        self.model_dir = Path(model_dir)
        self.device = device
        self.model = self.processor = None
        self.lock = threading.Lock()
        self._state = "unloaded"
        self.load_error = None

    @property
    def available(self):
        return all((self.model_dir / name).is_file() for name in
                   ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json", "provenance.json"))

    @property
    def state(self):
        if not self.available:
            return "not_installed"
        return self._state

    @property
    def metadata(self):
        return {"model_id": MODEL_ID, "revision": REVISION, "device": str(self.device),
                "prompts": PROMPTS, "score_threshold": SCORE_THRESHOLD, "same_class_nms_iou": NMS_IOU,
                "cross_class_duplicate_iou": .9, "max_regions": MAX_REGIONS,
                "weights_source": "external_pretrained", "project_box_training": False,
                "geometry": "bounding_boxes_not_segmentation", "image_processing": "local_only",
                "phrase_scoring": "mean sigmoid score across all phrase tokens",
                "score_meaning": "text grounding score, not calibrated probability of correctness"}

    def _load(self):
        if self.model is not None:
            return
        if not self.available:
            raise RuntimeError("自动定位模型尚未安装；请运行 scripts/download_food_detector.py，或先手动圈选。")
        self._state = "loading"
        self.load_error = None
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_dir, local_files_only=True, use_safetensors=True,
                disable_custom_kernels=True).to(self.device).eval()
        except Exception as exc:
            self.model = self.processor = None
            self._state = "failed"
            self.load_error = "自动定位模型加载失败；请检查模型文件和 transformers 依赖，可重试或先手动圈选。"
            raise RuntimeError(self.load_error) from exc
        # Publish both assets only after all loading/device operations succeed.
        self.processor, self.model = processor, model
        self._state = "ready"

    def detect(self, image):
        """Backward-compatible list interface for existing callers."""
        return self.detect_with_summary(image)["regions"]

    def detect_with_summary(self, image, *, prompts=None):
        import torch
        with self.lock, torch.inference_mode():
            try:
                self._load()
                candidates = (self._infer_candidates(image) if prompts is None
                              else self._infer_candidates(image, prompts=prompts))
                return select_regions(candidates, image.size, return_summary=True, prompts=prompts)
            except Exception as exc:
                self.model = self.processor = None
                self._state = "failed"
                if self.load_error is None:
                    self.load_error = "自动定位未完成，可重试或先手动圈选；已有菜品和份量不会因此被删除。"
                raise RuntimeError(self.load_error) from exc

    def _infer_candidates(self, image, *, prompts=None):
        import torch
        # Phrase spans prevent ambiguous decoded labels (e.g. multiple
        # categories above a text threshold) from silently changing class.
        prompts = PROMPTS if prompts is None else prompts
        if not isinstance(prompts, dict) or not prompts or len(prompts) > 32:
            raise ValueError("自动定位提示词配置无效")
        caption, spans = "", []
        for phrase in prompts.values():
            start = len(caption)
            caption += phrase + " . "
            spans.append((start, start + len(phrase)))
        tokens = self.processor.tokenizer(caption, return_offsets_mapping=True)
        indices = [[i for i, (left, right) in enumerate(tokens["offset_mapping"])
                    if right > left and left >= start and right <= end] for start, end in spans]
        if any(not group for group in indices):
            raise RuntimeError("自动定位类别词元配置无效")
        inputs = self.processor(images=image, text=caption, return_tensors="pt").to(self.device)
        output = self.model(**inputs)
        token_scores = output.logits[0].sigmoid()
        # Average all tokens in a category, as in a normalized positive token map.
        phrase_scores = torch.stack([token_scores[:, group].mean(dim=1) for group in indices], dim=1)
        scores, labels = phrase_scores.max(dim=1)
        boxes = output.pred_boxes[0]
        keep = scores >= SCORE_THRESHOLD
        boxes, scores, labels = boxes[keep].cpu(), scores[keep].cpu(), labels[keep].cpu()
        names, candidates = list(prompts), []
        for (cx, cy, w, h), score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            candidates.append({"bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                               "detection_score": score, "detected_class": names[label]})
        return candidates
