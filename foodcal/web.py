"""Local food-classification and portion-calorie demo, with honest readiness."""
import base64
import io
import json
import math
import re
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit

from .data import file_hash, load_config
from .fused_portion import FusedPortionEstimator, upload_key
from .ingredient_photo_portion import IngredientPhotoPortion
from .ingredient_retrieval_portion import IngredientRetrievalPortion
from .label_photo import available as label_photo_available
from .packaged import is_packaged_food, package_energy
from .recipe import is_recipe_food, recipe_energy
from .region_bag_preview import RegionBagPreview
from .regions import MAX_REGIONS, MAX_VERTICES, isolate_region, region_name_candidates, overlap_warnings, validate_id, validate_regions
from .runtime import file_sha256, implementation_hash, instance_identity

IMPLEMENTATION_SHA256 = implementation_hash()


def portion_photo_routes():
    directory = Path(__file__).parent / "static/portion-photos"
    catalog_path = directory / "catalog.json"
    references = (json.loads(catalog_path.read_text(encoding="utf-8"))["references"] if catalog_path.is_file()
                  else [{"class_name": "dfood_000", "url": "/portion-photos/rice.json"}])
    routes, guides = {}, {}
    if catalog_path.is_file():
        routes["/portion-photos/catalog.json"] = ("portion-photos/catalog.json", "application/json; charset=utf-8")
    for ref in references:
        food, url = ref["class_name"], ref["url"]
        if not re.fullmatch(r"dfood_[0-9]{3}", food) or food in guides:
            raise ValueError("实称照片目录中含有重复或无效菜品")
        stem = "rice" if food == "dfood_000" else food.replace("_", "-")
        if url != f"/portion-photos/{stem}.json":
            raise ValueError("实称照片的菜品与来源文件不符")
        guide_path = directory / (stem + ".json")
        if not guide_path.is_file():
            continue
        guide = json.loads(guide_path.read_text(encoding="utf-8"))
        if guide["class_name"] != food or not guide["photos"]:
            raise ValueError("实称照片指南缺少对应菜品")
        guides[food] = url
        routes[url] = (url[1:], "application/json; charset=utf-8")
        for photo in guide["photos"]:
            image_url = photo["url"]
            if not re.fullmatch(rf"/portion-photos/{stem}-[0-9]+(?:\.[0-9]+)?\.jpg", image_url):
                raise ValueError("实称照片文件名不符合菜品目录")
            if (directory / image_url.rsplit("/", 1)[1]).is_file():
                routes[image_url] = (image_url[1:], "image/jpeg")
    return guides, routes


class FoodApp:
    def __init__(self, config="configs/default.json", checkpoint="models/food10/best.pt", device="auto", *,
                 detector=None, detector_device="cpu", chinese_classifier=None, mass_estimator=None, dpf_estimator=None,
                 component_estimator=None, open_recognizer=None, instance_mass_estimator=None, chinese_plate_estimator=None,
                 named_portion_reference=None, fused_portion_estimator=None):
        self.config = load_config(config)
        from .nutrition import RECIPE_INGREDIENTS_PATH, chinese_menu_entries, load_nutrition
        self.menu_entries = chinese_menu_entries()
        self.region_bag_preview = RegionBagPreview()
        self.ingredient_entries = load_nutrition(RECIPE_INGREDIENTS_PATH)["entries"]
        self.ingredient_photo_portion = IngredientPhotoPortion()
        self.ingredient_retrieval_portion = IngredientRetrievalPortion()
        self.portion_photo_guides, self.portion_photo_assets = portion_photo_routes()
        if chinese_plate_estimator is None:
            from .chinese_plate import ChinesePlateEstimator
            chinese_plate_estimator = ChinesePlateEstimator(device=device)
        self.chinese_plate_estimator = chinese_plate_estimator
        if named_portion_reference is None:
            from .named_portion import NamedPortionReference
            named_portion_reference = NamedPortionReference()
        self.named_portion_reference = named_portion_reference
        from .regional_lookup import RegionalLookup
        self.regional_lookup = RegionalLookup(device=device)
        self.checkpoint = Path(checkpoint)
        self.model = None
        self.metadata = None
        self.device = device
        self.instance = instance_identity(self.config, self.checkpoint, str(device),
                                          implementation_sha256=IMPLEMENTATION_SHA256,
                                          requested_detector_device=detector_device)
        self.lock = threading.Lock()
        self.load_error = None
        if detector is None:
            from .detection import FoodDetector
            from .model import resolve_device
            detector = FoodDetector(device=resolve_device(detector_device))
        self.detector = detector
        self.unified_classifier = None
        if chinese_classifier is None:
            from .vireo_classifier import VireoFoodClassifier
            from .unified_classifier import COURSE_EXTRAS, COURSE_SHARED, ROOT, UnifiedDishClassifier
            # Explicit alternative checkpoints keep their own class and inference contracts.
            if (self.checkpoint.resolve() == (ROOT / "models/food10/best.pt").resolve()
                    and set(self.config["classes"]) == set(COURSE_EXTRAS) | set(COURSE_SHARED.values())):
                unified = UnifiedDishClassifier(self.config, device)
                if unified.available:
                    self.unified_classifier = unified
            chinese_classifier = self.unified_classifier or VireoFoodClassifier(device=device)
        self.chinese_classifier = chinese_classifier
        from .chinese import ChineseFoodClassifier
        self.legacy_chinese_classes = ChineseFoodClassifier().classes
        self.mass_estimator = mass_estimator
        from .dpf_mass import DpfMealEstimator
        self.dpf_estimator = dpf_estimator if dpf_estimator is not None else DpfMealEstimator(device=device)
        self.component_estimator = component_estimator
        self.open_recognizer = open_recognizer
        self.instance_mass_estimator = instance_mass_estimator
        self.fused_portion_estimator = fused_portion_estimator if fused_portion_estimator is not None else FusedPortionEstimator()
        effective_detector_device = getattr(detector, "device", None)
        self.instance["effective_detector_device"] = (str(effective_detector_device)
                                                      if effective_detector_device is not None else None)
        if self.unified_classifier:
            from .model import resolve_device
            self.metadata = {"input_size": 224}
            self.device = resolve_device(device)
            self.instance.update(checkpoint_sha256=file_sha256(self.checkpoint), effective_device=str(self.device))
        elif self.checkpoint.is_file():
            self._load_checkpoint()

    @property
    def course_available(self):
        return self.unified_classifier is not None or self.model is not None

    def _mass_model(self):
        if self.mass_estimator is None and Path("models/food_mass/best.pt").is_file():
            from .mass import MassEstimator
            self.mass_estimator = MassEstimator(device="cpu")
        return self.mass_estimator

    def _component_model(self):
        if self.component_estimator is None and Path("models/food_components/best.pt").is_file():
            from .components import ComponentMassEstimator
            self.component_estimator = ComponentMassEstimator(device="cpu")
        return self.component_estimator

    def _open_model(self):
        if self.open_recognizer is None:
            from .open_food import OpenFoodRecognizer
            self.open_recognizer = OpenFoodRecognizer()
        return self.open_recognizer

    def _instance_mass_model(self):
        if self.instance_mass_estimator is None:
            from .fpb import FPBFoodWeightEstimator
            self.instance_mass_estimator = FPBFoodWeightEstimator()
        return self.instance_mass_estimator

    def _chinese_catalog(self):
        from .detection import CHINESE_STAPLES
        return list(self.chinese_classifier.classes) + [
            {"id": key, "name": name, "nutrition_ready": False, "recognizer": "grounding_dino"}
            for key, name in CHINESE_STAPLES.items()]

    def _profile(self, payload):
        profile = payload.get("profile", "food101")
        if profile not in ("auto", "food101", "chinese", "open_food"):
            raise ValueError("识别范围无效")
        if profile == "chinese" and not self.chinese_classifier.available:
            raise RuntimeError("中餐模型尚未安装；不会回退到十类模型猜测中餐。")
        if profile == "open_food" and not self._open_model().available:
            raise RuntimeError("本机开放菜品模型尚未安装；请切换识别范围或准备模型文件。")
        return profile

    def _load_checkpoint(self):
        with self.lock:
            if self.model is not None:
                return
            from .model import load_classifier, resolve_device, image_transform
            device = resolve_device(self.device)
            checkpoint_sha256 = file_hash(self.checkpoint)
            model, metadata = load_classifier(self.checkpoint, device)
            if file_hash(self.checkpoint) != checkpoint_sha256:
                raise ValueError("Food checkpoint changed during loading; restart with a stable model file")
            if metadata["class_names"] != self.config["classes"]:
                raise ValueError("Food checkpoint classes do not match the configured task")
            self.transform = image_transform(metadata["input_size"], augment=False)
            self.device, self.metadata, self.model = device, metadata, model
            self.instance.update(checkpoint_sha256=checkpoint_sha256, effective_device=str(device))
            self.load_error = None

    def info(self):
        if not self.course_available and self.checkpoint.is_file():
            try:
                self._load_checkpoint()
            except (ValueError, OSError, RuntimeError, KeyError):
                self.load_error = "菜品模型文件未能加载，请检查训练结果；手动热量估算仍可使用。"
        nutrition_path = Path(self.config["nutrition"]["path"])
        entries = {}
        usda_entries = {}
        if nutrition_path.exists():
            from .nutrition import load_nutrition, usda_reference_entries
            entries = load_nutrition(nutrition_path).get("entries", {})
            usda_entries = usda_reference_entries(entries)
        download = None
        status_path = Path("runs/setup/food101_download.json")
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text())
                download = {k: status[k] for k in ("state", "bytes", "total_bytes", "percent", "selected_images") if k in status}
            except (ValueError, OSError):
                pass
        detector_state = getattr(self.detector, "state", "ready" if self.detector.available else "not_installed")
        detector_error = getattr(self.detector, "load_error", None)
        detector_ready = (self.course_available and self.detector.available
                          and detector_state in ("unloaded", "ready"))
        detector_retryable = self.course_available and self.detector.available and detector_state == "failed"
        detector_message = {
            "not_installed": "自动定位模型文件尚未准备好；可以手动圈选或添加菜品。",
            "unloaded": "自动定位文件已准备好；首次识别会在本机加载模型。",
            "loading": "正在本机加载自动定位模型，请稍候；仍可取消等待。",
            "ready": "自动定位模型已就绪。",
            "failed": detector_error or "自动定位模型出错，可以重试或手动圈选。",
        }.get(detector_state, "自动定位状态未知，可以手动圈选。")
        if not self.course_available:
            detector_message = "菜品分类模型尚未就绪，暂不能自动识别多种食物。"
        chinese_state = self.chinese_classifier.state
        chinese_ready = self.chinese_classifier.available and chinese_state in ("unloaded", "ready")
        chinese_retryable = self.chinese_classifier.available and chinese_state == "failed"
        mass = self._mass_model()
        mass_state = getattr(mass, "state", "not_installed")
        mass_available = mass is not None and mass.available
        mass_error = getattr(mass, "load_error", None)
        mass_ready = mass_available and mass_state in ("unloaded", "ready")
        mass_retryable = mass_available and mass_state == "failed"
        mass_message = {
            "unloaded": "整餐总重模型已准备，首次估计会在本机加载；总重不能分配给每道菜。",
            "ready": "整餐总重模型已就绪；估计值不能分配给每道菜。",
            "loading": "正在本机加载整餐重量模型，请稍候。",
            "failed": (mass_error or "整餐重量模型未能完成估计。") + " 可点击重量按钮重试。",
        }.get(mass_state, "重量模型尚未训练完成；当前不生成估计克数。")
        mass_info = {"ready": bool(mass_ready), "retryable": bool(mass_retryable),
                     "state": mass_state, "error": mass_error,
                     "target_scope": "meal_total",
                     "metadata": mass.metadata if mass is not None else {},
                     "message": mass_message}
        components = self._component_model()
        component_state = getattr(components, "state", "not_installed")
        component_available = components is not None and components.available
        component_error = getattr(components, "load_error", None)
        component_info = {
            "ready": bool(component_available and component_state in ("unloaded", "ready")),
            "retryable": bool(component_available and component_state == "failed"),
            "state": component_state, "error": component_error,
            "target_scope": "ingredient_group_totals",
            "usage_status": "research_preview", "automatic_chinese_mass_available": False,
            "metadata": components.metadata if components is not None else {},
            "message": {
                "unloaded": "食物组重量研究模型已准备；尚未适配中餐，首次研究预估会在本机加载。",
                "ready": "食物组重量研究模型可用；中餐样例已出现食材误判，不能对应每道菜或每个框。",
                "loading": "正在本机加载食物组重量模型，请稍候。",
                "failed": (component_error or "食物组重量模型未能完成分析。") + " 可点击分析按钮重试。",
            }.get(component_state, "食物组重量模型尚未准备好；当前不生成食物组估计。")}
        open_model = self._open_model()
        open_state = open_model.state
        open_info = {"ready": bool(open_model.available and open_state in ("unloaded", "ready")),
                     "retryable": bool(open_model.available and open_state == "failed"),
                     "state": open_state, "error": open_model.load_error, "metadata": open_model.metadata,
                     "message": {
                         "unloaded": "本机开放菜品模型已准备，上传后自动识别多道菜；首次加载请稍候。",
                         "ready": "本机开放菜品识别可用，请核对菜名与边框。",
                         "loading": "正在本机加载开放菜品模型，请稍候。",
                         "failed": (open_model.load_error or "开放菜品识别未完成。") + " 可以重试。",
                     }.get(open_state, "本机开放菜品模型尚未安装。")}
        instance_model = self._instance_mass_model()
        instance_state = instance_model.state
        instance_info = {"ready": bool(instance_model.available and instance_state in ("unloaded", "ready")),
                         "retryable": bool(instance_model.available and instance_state == "failed"),
                         "state": instance_state, "error": instance_model.load_error,
                         "metadata": instance_model.metadata, "target_scope": "food_instance",
                         "fused_portion_available": self.fused_portion_estimator.available,
                         "fpb_menu_available": bool(instance_model.available and self.fused_portion_estimator.available),
                         "message": "开放识别按菜名和位置匹配逐菜重量。FPB 菜单可直接对检测框估重，以中亚菜品为主。"}
        unified_info = {"ready": False, "retryable": False, "state": "not_installed", "metadata": {}}
        if self.unified_classifier:
            unified_info = {"ready": bool(chinese_ready), "retryable": bool(chinese_retryable), "state": chinese_state,
                            "metadata": {**self.unified_classifier.metadata,
                                         "class_count": self.unified_classifier.output_count}}
        return {"app": "food-calorie", "model_ready": self.course_available, "unified_recognizer": unified_info,
                "instance": dict(self.instance),
                "detector_ready": bool(detector_ready), "detector_message": detector_message,
                "detector_state": detector_state, "detector_error": detector_error,
                "detector_retryable": bool(detector_retryable),
                "chinese_classes": self._chinese_catalog(),
                "legacy_chinese_classes": self.legacy_chinese_classes,
                "chinese_recognizer": {"ready": bool(chinese_ready), "state": chinese_state,
                    "retryable": bool(chinese_retryable),
                    "error": self.chinese_classifier.load_error,
                    "metadata": self.chinese_classifier.metadata,
                    "detector_ready": bool(chinese_ready and self.detector.available
                                           and detector_state in ("unloaded", "ready")),
                    "detector_retryable": bool(self.chinese_classifier.available and self.detector.available
                        and chinese_state in ("unloaded", "ready", "failed")
                        and detector_state in ("unloaded", "ready", "failed")
                        and (chinese_state == "failed" or detector_state == "failed")),
                    "message": ((self.chinese_classifier.load_error or "中餐模型加载失败。") + " 可重试中餐识别。"
                                if chinese_state == "failed" else
                                "正在本机加载中餐模型，请稍候。" if chinese_state == "loading" else
                                f"中餐模型已准备，支持{len(self.chinese_classifier.classes)}类菜肴。定位候选仍需核对。" if chinese_ready
                                else "中餐模型尚未安装；不能用十类模型代替中餐识别。")},
                "mass_model": mass_info,
                "dpf_mass_model": {"available": self.dpf_estimator.available, "state": self.dpf_estimator.state,
                                   "metadata": self.dpf_estimator.metadata},
                "chinese_plate_model": self.chinese_plate_estimator.info(),
                "region_bag_preview": self.region_bag_preview.info(),
                "named_portion_reference": self.named_portion_reference.info(),
                "ingredient_photo_portion": self.ingredient_photo_portion.info(),
                "ingredient_retrieval_portion": self.ingredient_retrieval_portion.info(),
                "open_food_recognizer": open_info,
                "instance_mass_model": instance_info,
                "component_mass_model": component_info,
                "capabilities": {"manual_regions": True, "meal_estimation": True,
                                 "portion_groups": True, "partial_meal_estimation": True,
                                 "annotation_validation": True,
                                 "max_regions": MAX_REGIONS, "max_vertices": MAX_VERTICES,
                                 "automatic_food_detection": True},
                "classes": [{"id": c, "name": n, "nutrition_ready": entries.get(c, {}).get("status") == "verified_reference"}
                            for c, n in zip(self.config["classes"], self.config["class_names_zh"])],
                "usda_reference_foods": [{"id": key, "name": entry["name_zh"], "nutrition_ready": True,
                                          "base_class_name": entry["base_class_name"], "fdc_id": entry["fdc_id"],
                                          "kcal_per_100g_low": entry["kcal_per_100g_low"],
                                          "kcal_per_100g_high": entry["kcal_per_100g_high"],
                                          "servings": entry["servings"]} for key, entry in usda_entries.items()],
                "portion_photo_guides": self.portion_photo_guides,
                "package_label_photo_ready": label_photo_available(),
                "chinese_reference_foods": [{"id": key, "name": entry["name_zh"], "nutrition_ready": True,
                                             "category": entry.get("category", ""),
                                             "source_label": entry.get("source_label", ""),
                                             "search_names": entry.get("search_names", []),
                                             "kcal_per_100g_low": entry["kcal_per_100g_low"],
                                             "kcal_per_100g_high": entry["kcal_per_100g_high"],
                                             **({"serving": entry["serving"]} if "serving" in entry else {})}
                                           for key, entry in self.menu_entries.items()],
                "recipe_ingredient_foods": [{"id": key, "name": entry["name_zh"], "nutrition_ready": True,
                                            "category": "饮品" if entry.get("category") == "饮品" else "常用食材",
                                            "source_label": entry["source_label"],
                                            "search_names": entry.get("search_names", []),
                                            "kcal_per_100g_low": entry["kcal_per_100g_low"],
                                            "kcal_per_100g_high": entry["kcal_per_100g_high"]}
                                           for key, entry in self.ingredient_entries.items()],
                "regional_dish_lookup": self.regional_lookup.info(),
                "data_preparation": download,
                "model_message": "菜品模型已就绪" if self.course_available else (self.load_error or "菜品模型尚未训练；可以先手选菜品，按输入份量估算热量。")}

    def _estimate_data(self):
        from .nutrition import load_nutrition, usda_reference_entries
        data = load_nutrition(self.config["nutrition"]["path"])
        variants = usda_reference_entries(data["entries"])
        data["entries"].update(self.menu_entries)
        data["entries"].update(variants)
        data["entries"].update(self.ingredient_entries)
        return data

    def preview_package_label(self, payload):
        from .label_photo import crop_label_photo, read_package_photo
        return read_package_photo(crop_label_photo(self._decode_image(payload), payload.get("crop")))

    def estimate(self, payload):
        from .nutrition import MAX_GRAMS, estimate_calories, single_dish_summary
        name = payload.get("class_name")
        if is_packaged_food(name):
            result, _ = package_energy(name, payload.get("package_label"), payload.get("grams"))
            return single_dish_summary(result)
        if is_recipe_food(name):
            result, _ = recipe_energy(self._estimate_data(), name, payload.get("recipe"), payload.get("grams"))
            return single_dish_summary(result)
        if name not in self.config["classes"] and (
            not isinstance(name, str) or (
                name not in self.menu_entries and name not in self.ingredient_entries and not name.startswith("fdc_")
            )
        ):
            if isinstance(payload.get("class_name"), str) and payload["class_name"].startswith("open_food_"):
                raise ValueError("该开放菜品营养来源尚待核验，保留菜名与重量估计，暂不计算热量。")
            if payload.get("class_name") in {food["id"] for food in self._chinese_catalog() + self.legacy_chinese_classes}:
                raise ValueError("该中餐可保留识别结果，但营养来源尚待核验，暂不计算热量。")
            raise ValueError("请选择支持的菜品")
        grams = payload.get("grams")
        # Compare before converting to float: arbitrarily large JSON integers
        # otherwise raise OverflowError inside the nutrition validation.
        if type(grams) not in (int, float) or not 0 < grams <= MAX_GRAMS:
            raise ValueError("请输入大于0且不超过5000克的可食部分重量")
        data = self._estimate_data()
        return single_dish_summary(estimate_calories(data, name, grams), data["entries"])

    def estimate_meal(self, payload):
        """Sum only explicitly confirmed, user-weighed food items and sources."""
        from .nutrition import MAX_GRAMS, OBSERVED_SAMPLE_RANGE, estimate_calories
        items = payload.get("items")
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_REGIONS:
            raise ValueError(f"请提供1至{MAX_REGIONS}项菜品")
        data = self._estimate_data()
        results, excluded, not_eaten, ids, assigned_regions = [], [], [], set(), set()
        total_grams = low = high = Decimal(0)
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("菜品条目格式无效")
            identifier = validate_id(item.get("id"))
            if identifier in ids:
                raise ValueError("菜品编号不能重复；同一份食物只计一次")
            ids.add(identifier)
            region_ids = item.get("region_ids", [])
            if not isinstance(region_ids, list) or len(region_ids) > MAX_REGIONS:
                raise ValueError(f"每份最多关联{MAX_REGIONS}个食物区域")
            region_ids = [validate_id(region_id) for region_id in region_ids]
            if len(set(region_ids)) != len(region_ids) or assigned_regions.intersection(region_ids):
                raise ValueError("同一食物区域只能归属一份菜品，不能重复计重")
            assigned_regions.update(region_ids)
            if len(assigned_regions) > MAX_REGIONS:
                raise ValueError(f"同一张图片最多关联{MAX_REGIONS}个食物区域")
            status = item.get("status", "included")
            if status not in ("included", "excluded"):
                raise ValueError("菜品估算状态无效")
            if status == "excluded":
                reason = item.get("reason")
                if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 200:
                    raise ValueError("请说明暂不估算的原因（1至200字符）")
                row = {"id": identifier, "region_ids": region_ids, "status": "excluded", "reason": reason.strip()}
                if row["reason"] == "not_eaten":
                    grams = item.get("grams")
                    if grams is not None and (type(grams) not in (int, float) or grams != 0):
                        raise ValueError("未食用项的实际食用克数应为零")
                    not_eaten.append({**row, "grams": 0})
                else:
                    excluded.append(row)
                continue
            if item.get("confirmed") is not True:
                raise ValueError("请逐项确认菜品与克数后再合计热量")
            class_name = item.get("class_name")
            packaged = is_packaged_food(class_name)
            homemade = is_recipe_food(class_name)
            if not (packaged or homemade) and class_name not in self.config["classes"] and (
                not isinstance(class_name, str) or (
                    class_name not in self.menu_entries and class_name not in self.ingredient_entries
                    and not class_name.startswith("fdc_")
                )
            ):
                raise ValueError("请选择支持的菜品；无法辨认的食物不能自动计入")
            grams_value = item.get("grams")
            if type(grams_value) not in (int, float) or not 0 < grams_value <= MAX_GRAMS:
                raise ValueError("请输入大于0且不超过5000克的可食部分重量")
            grams = Decimal(str(grams_value))
            if packaged:
                result, density = package_energy(class_name, item.get("package_label"), grams_value)
                portion_low = portion_high = density * grams / 100
            elif homemade:
                result, (portion_low, portion_high) = recipe_energy(data, class_name, item.get("recipe"), grams_value)
            else:
                result = estimate_calories(data, class_name, grams_value)
                entry = data["entries"][class_name]
                portion_low = Decimal(str(entry["kcal_per_100g_low"])) * grams / 100
                portion_high = Decimal(str(entry["kcal_per_100g_high"])) * grams / 100
            results.append({"id": identifier, "region_ids": region_ids, **result})
            total_grams += grams
            low += portion_low
            high += portion_high
        note = "仅合计已确认的条目。克数由你输入，同一份食物只计一次。未添加或完全遮挡的食物不会自动计入。各项热量上下界按参考能量密度换算后相加，合计在最后统一舍入。"
        if excluded:
            note = f"这是部分合计：已估算{len(results)}项，另{len(excluded)}项暂不估算，不能把未估算项当作零热量。" + note
        if not results and excluded:
            note = "尚无已估算条目，无法提供热量合计；未估算的食物不是零热量。"
        elif not results:
            note = "所列菜品均已标记为未食用，本餐没有食用记录。"
        if any("recipe" in item for item in results):
            range_kind = "sum_of_recipes" if all("recipe" in item for item in results) else "sum_with_recipes"
        elif any("package_label" in item for item in results):
            range_kind = "sum_of_package_labels" if all("package_label" in item for item in results) else "sum_of_package_labels_and_references"
        else:
            range_kind = ("sum_of_reference_ranges" if any(item["range_kind"] == OBSERVED_SAMPLE_RANGE for item in results)
                          else "sum_of_listed_reference_foods")
        return {"items": results, "excluded": excluded, "not_eaten": not_eaten, "not_eaten_count": len(not_eaten),
                "is_partial": bool(excluded),
                "estimated_count": len(results), "excluded_count": len(excluded),
                "grams": float(total_grams) if results else None,
                "kcal_low": float(low.quantize(Decimal("0.01"))) if results else None,
                "kcal_high": float(high.quantize(Decimal("0.01"))) if results else None,
                "mass_source": "user_input", "range_kind": range_kind,
                "note": note}

    @staticmethod
    def _decode_image(payload):
        """Decode once, with identical limits and orientation for every route."""
        from PIL import Image, ImageOps
        image_bytes = base64.b64decode(payload["image"], validate=True)
        if len(image_bytes) > 8_000_000:
            raise ValueError("请选择小于8MB的图片")
        try:
            with Image.open(io.BytesIO(image_bytes)) as original:
                if original.width * original.height > 20_000_000 or min(original.size) <= 0:
                    raise ValueError("图片尺寸过大，请选择不超过2000万像素的图片")
                return ImageOps.exif_transpose(original).convert("RGB")
        except Image.DecompressionBombError as exc:
            # Pillow rejects some oversized headers during open(), before the
            # dimensions above can be checked. Keep this a normal API error.
            raise ValueError("图片尺寸过大，请选择不超过2000万像素的图片") from exc

    def estimate_mixed_plate(self, payload):
        from .mixed_plate import predict_upload
        return predict_upload(base64.b64decode(payload["image"], validate=True))

    def _classify_images(self, images):
        if self.unified_classifier:
            return self.unified_classifier.predict_scoped(images, "food101")
        import torch
        tensor = torch.stack([self.transform(image) for image in images]).to(self.device)
        with self.lock, torch.inference_mode():
            values, indices = self.model(tensor).softmax(1).topk(3, dim=1)
        return [[{"class_name": self.config["classes"][int(index)],
                  "name_zh": self.config["class_names_zh"][int(index)],
                  "probability": float(value)} for value, index in zip(row_values, row_indices)]
                for row_values, row_indices in zip(values.cpu(), indices.cpu())]

    def _classify_chinese_images(self, images):
        output = self.chinese_classifier.predict(images)
        supported = {food["id"] for food in self.chinese_classifier.classes}
        if not isinstance(output, list) or len(output) != len(images):
            raise RuntimeError("中餐模型返回了无效的候选数量。")
        for candidates in output:
            if not isinstance(candidates, list) or not candidates:
                raise RuntimeError("中餐模型未返回有效候选。")
            for candidate in candidates:
                if (not isinstance(candidate, dict) or candidate.get("class_name") not in supported
                        or not isinstance(candidate.get("name_zh"), str)
                        or type(candidate.get("probability")) not in (int, float)
                        or not 0 <= candidate["probability"] <= 1):
                    raise RuntimeError("中餐模型返回了无效候选，请重试。")
        return output

    def validate_annotations(self, payload):
        """Validate a local review against the supplied image, without saving it."""
        from .annotations import validate_annotation
        image_bytes = base64.b64decode(payload["image"], validate=True)
        if len(image_bytes) > 8_000_000:
            raise ValueError("请选择小于8MB的图片")
        document = payload["annotation"]
        version = document.get("catalog_version") if isinstance(document, dict) else None
        if version not in (None, "food101_10_v1", "chinese_food_v1", "open_food_v1"):
            raise ValueError("标注类别目录版本无效")
        classes = self.config["classes"]
        if version in ("chinese_food_v1", "open_food_v1"):
            classes = classes + list(self.menu_entries)
        if version == "chinese_food_v1":
            classes = classes + [food["id"] for food in self._chinese_catalog() + self.legacy_chinese_classes]
        if version == "open_food_v1":
            from .open_food import validate_catalog
            document = dict(document)
            document["open_food_catalog"] = validate_catalog(document.get("open_food_catalog"))
            classes = classes + [food["id"] for food in document["open_food_catalog"]]
        return {"annotation": validate_annotation(document, classes,
                                                   image_bytes=image_bytes)}

    def validate_weighed_photo(self, payload):
        """Validate scale readings tied to the submitted photo without storing either."""
        from .weighed_photo import validate_weighed_photo
        image = base64.b64decode(payload["image"], validate=True)
        return {"record": validate_weighed_photo(payload["record"], self._estimate_data()["entries"], image)}

    def reconcile_plate_weight(self, payload):
        from .meal_allocation import allocate_meal, read_model
        try:
            model = read_model() or {}
        except (ValueError, OSError):
            model = {}
        validation = model.get("validation")
        audit = validation.get("source_overlap_audit") if isinstance(validation, dict) else None
        approved = (isinstance(audit, dict) and audit.get("method") == "dfood_plate_fragment_components_v1"
                    and audit.get("component_disjoint") is True
                    and re.fullmatch(r"[0-9a-f]{64}", str(audit.get("audit_sha256", ""))))
        result = allocate_meal(payload.get("total_grams"), payload.get("items"),
                               complete=payload.get("complete"), model=model if approved else {})
        if not approved and not result["available"]:
            result["reason"] = "逐菜统计分配正在复核数据来源。只剩一道未称菜时可用净重差值。"
        return result

    def estimate_mass(self, payload):
        method = payload.get("model", "default")
        if method not in ("default", "dpf"):
            raise ValueError("请选择可用的整餐估重模型。")
        model = self.dpf_estimator if method == "dpf" else self._mass_model()
        if model is None or not model.available:
            if method == "dpf":
                raise RuntimeError("本机缺少 DPF-Nutrition 整餐估重权重。")
            raise RuntimeError("重量模型尚未训练完成，当前不生成估计克数。")
        result = model.estimate(self._decode_image(payload))
        if (not isinstance(result, dict) or result.get("target_scope") != "meal_total"
                or result.get("mass_source") != "model_prediction"
                or type(result.get("grams_estimate")) not in (int, float)
                or not 0 < result["grams_estimate"] < float("inf")):
            raise RuntimeError("重量模型返回无效结果，未填入任何菜品份量。")
        return result

    def lookup_named_portion(self, payload):
        if "class_names" in payload:
            if "class_name" in payload:
                raise ValueError("请使用单个菜名或菜名列表。")
            return self.named_portion_reference.predict_many(self._decode_image(payload), payload["class_names"])
        return self.named_portion_reference.predict(self._decode_image(payload), payload.get("class_name"))

    def estimate_ingredient_portion(self, payload):
        return self.ingredient_photo_portion.predict(self._decode_image(payload), payload.get("class_name"))

    def estimate_ingredient_retrieval_portion(self, payload):
        return self.ingredient_retrieval_portion.predict(self._decode_image(payload), payload.get("class_name"))

    def estimate_chinese_plate(self, payload):
        image = self._decode_image(payload)
        return self.chinese_plate_estimator.predict(image)

    def preview_plate_dishes(self, payload):
        include_review = payload.get("include_review", False)
        include_scene = payload.get("include_scene", False)
        if type(include_review) is not bool or type(include_scene) is not bool:
            raise ValueError("核查选项需要布尔值。")
        image = self._decode_image(payload)
        if include_review:
            result = self.region_bag_preview.predict(image, include_review=True)
        else:
            result = self.region_bag_preview.predict(image)
        if include_scene and result["candidates"]:
            recognizer = self._open_model()
            if recognizer.state in ("unloaded", "ready"):
                try:
                    if recognizer.meal_scene(image) == "drink_only":
                        result = {**result, "possible_drink_only": True}
                except (RuntimeError, ValueError, OSError):
                    pass
        return result

    def compare_fused_portion(self, payload):
        image = self._decode_image(payload)
        return self.fused_portion_estimator.predict(
            image, upload_key(payload["image"]), payload.get("match_key"), payload.get("region_id"),
            payload.get("class_name"), self._estimate_data()["entries"])

    def lookup_regional_dish(self, payload):
        return self.regional_lookup.predict(self._decode_image(payload))

    def estimate_components(self, payload):
        model = self._component_model()
        if model is None or not model.available:
            raise RuntimeError("食物组重量模型尚未准备好，当前不生成食物组估计。")
        result = model.estimate(self._decode_image(payload))

        def valid_number(value, minimum=0, maximum=5000):
            return type(value) in (int, float) and minimum <= value <= maximum and math.isfinite(value)

        if (not isinstance(result, dict) or result.get("target_scope") != "ingredient_group_totals"
                or result.get("mass_source") != "model_prediction"
                or not valid_number(result.get("total_grams_estimate"), .001)
                or not valid_number(result.get("residual_grams_estimate"))
                or not isinstance(result.get("groups"), list) or len(result["groups"]) > 32):
            raise RuntimeError("食物组模型返回无效结果，未填入任何菜品份量。")
        identifiers = set()
        for group in result["groups"]:
            if (not isinstance(group, dict) or not isinstance(group.get("id"), str)
                    or not group["id"] or group["id"] in identifiers
                    or not isinstance(group.get("name_zh"), str) or not group["name_zh"]
                    or not valid_number(group.get("grams_estimate"))
                    or not valid_number(group.get("share"), 0, 1)):
                raise RuntimeError("食物组模型返回无效分组，未填入任何菜品份量。")
            identifiers.add(group["id"])
        # Rounded UI grams may differ by <= 0.05 g for each displayed group.
        displayed = sum(group["grams_estimate"] for group in result["groups"])
        if abs(displayed + result["residual_grams_estimate"] - result["total_grams_estimate"]) > .1 * (len(identifiers) + 2):
            raise RuntimeError("食物组模型分组重量不一致，请重试。")
        return {**result, "usage_status": "research_preview", "automatic_chinese_mass_available": False}

    def predict(self, payload):
        profile = self._profile(payload)
        if profile == "auto":
            return self._predict_single_dish(payload)
        if profile == "open_food":
            return self._predict_open(payload)
        if profile == "food101" and not self.course_available:
            raise RuntimeError("菜品模型尚未训练，当前不生成识别结果")
        rgb = self._decode_image(payload)
        regions = validate_regions(payload["regions"], rgb.size) if "regions" in payload else None
        images = ([isolate_region(rgb, region, 224 if profile == "chinese" else self.metadata["input_size"]) for region in regions]
                  if regions is not None else [rgb])
        predictions = self._classify_chinese_images(images) if profile == "chinese" else self._classify_images(images)
        note = (f"中餐单菜模型从{len(self.chinese_classifier.classes)}类菜品中给出候选。请核对相近做法和菜单外菜品。"
                if profile == "chinese" else "分类结果请核对；重量由你输入，不能从照片确定。")
        if regions is not None:
            return {"regions": [{**region, "predictions": candidates}
                                for region, candidates in zip(regions, predictions)],
                    "warnings": overlap_warnings(regions),
                    "profile": profile, "needs_review": profile == "chinese",
                    "note": note + "这是圈选区域的候选，并非自动检测或分割结果。"}
        return {"predictions": predictions[0],
                "profile": profile, "needs_review": profile == "chinese", "note": note}

    def _predict_single_dish(self, payload):
        from .single_dish import combine
        rgb = self._decode_image(payload)
        regions = validate_regions(payload["regions"], rgb.size) if "regions" in payload else None
        images = [isolate_region(rgb, region) for region in regions] if regions is not None else [rgb]
        if self.unified_classifier:
            predictions = self.unified_classifier.predict_scoped(images, "auto")
            routing = {"status": "selected", "preferred_profile": "unified", "available_profiles": ["unified"]}
            response = {"profile": "auto", "routing": routing, "needs_review": True,
                        "note": "同一个分类模型在180类菜品中给出前三个候选，请核对菜名及做法。"}
            if regions is not None:
                return {**response, "regions": [{**region, "predictions": top, "routing": routing, "needs_review": True}
                                                for region, top in zip(regions, predictions, strict=True)],
                        "warnings": overlap_warnings(regions)}
            return {**response, "predictions": predictions[0]}
        branches = {}
        failures = []
        classifiers = (("food101", self.model is not None, self._classify_images),
                       ("chinese", self.chinese_classifier.available, self._classify_chinese_images))
        for name, available, classify in classifiers:
            if not available:
                continue
            try:
                branches[name] = classify(images)
            except RuntimeError as error:
                failures.append(error)
        if not branches:
            if failures:
                raise RuntimeError("单菜识别模型未能完成推理，请重试。") from failures[0]
            raise RuntimeError("单菜识别模型未就绪，请检查本机模型文件。")
        ranked = [combine({key: batch[index] for key, batch in branches.items()},
                          self.instance.get("checkpoint_sha256"), self.chinese_classifier.metadata.get("weights_sha256"))
                  for index in range(len(images))]
        if regions is not None:
            return {"profile": "auto", "needs_review": True,
                    "regions": [{**region, **result} for region, result in zip(regions, ranked)],
                    "warnings": overlap_warnings(regions), "note": "已按圈选区域给出单菜候选，请分别核对。"}
        return {"profile": "auto", **ranked[0]}

    def detect(self, payload):
        """Locate supported visible foods; never invent a box or a portion."""
        if payload.get("method") == "fpb_portions":
            if payload.get("profile") != "open_food":
                raise ValueError("请在开放菜品范围使用 FPB 菜单。")
            return self._detect_fpb_portions(payload)
        profile = self._profile(payload)
        if profile == "auto":
            raise ValueError("联合识别用于单道菜品；中餐混盘请使用逐菜估重模式。")
        if profile == "open_food":
            return self._detect_open(payload)
        if profile == "chinese":
            return self._detect_chinese(payload)
        if not self.course_available:
            raise RuntimeError("菜品模型尚未训练，当前不生成识别结果")
        if not self.detector.available:
            raise RuntimeError("自动定位模型文件尚未准备好；请手动圈选或添加菜品。")
        rgb = self._decode_image(payload)
        if hasattr(self.detector, "detect_with_summary"):
            detected_result = self.detector.detect_with_summary(rgb)
            if not isinstance(detected_result, dict):
                raise RuntimeError("自动定位模型返回了无效结果，请重试或手动添加菜品。")
            detections = detected_result.get("regions")
            selection = detected_result.get("selection")
        else:
            detections = self.detector.detect(rgb)
            selection = {"candidate_count": len(detections) if isinstance(detections, list) else 0,
                         "returned_count": len(detections) if isinstance(detections, list) else 0,
                         "truncated": False}
        if not isinstance(detections, list):
            raise RuntimeError("自动定位模型返回了无效结果，请重试或手动添加菜品。")
        if (not isinstance(selection, dict)
                or type(selection.get("candidate_count")) is not int
                or type(selection.get("returned_count")) is not int
                or not 0 <= selection["returned_count"] <= selection["candidate_count"] <= 900
                or selection["returned_count"] != len(detections)
                or type(selection.get("truncated")) is not bool
                or selection["truncated"] != (selection["candidate_count"] > selection["returned_count"])):
            raise RuntimeError("自动定位模型返回了无效候选数量，请重试或手动添加菜品。")
        detector_metadata = getattr(self.detector, "metadata", {})
        detector_info = {"model": "IDEA-Research/grounding-dino-tiny", "region_type": "bounding_box",
                         **(detector_metadata if isinstance(detector_metadata, dict) else {})}
        if not detections:
            return {"regions": [], "warnings": [], "detector": detector_info, "selection": selection,
                    "note": "未检出支持的菜品。可以换一张更清晰的照片、手动圈选可见部分或添加菜品；完全被遮住的食物无法从图片恢复。"}
        try:
            regions = validate_regions(detections, rgb.size)
            for detected in detections:
                if detected.get("detected_class") not in self.config["classes"]:
                    raise ValueError("unsupported detection class")
                score = detected.get("detection_score")
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("invalid detection score")
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("自动定位模型返回了无效区域，请重试或手动添加菜品。") from exc
        images = [isolate_region(rgb, region, self.metadata["input_size"]) for region in regions]
        predictions = self._classify_images(images)
        warnings = [warning.replace("圈选区域", "自动定位框") for warning in overlap_warnings(regions)]
        if selection["truncated"]:
            warnings.append(f"去重后有{selection['candidate_count']}个候选，仅显示分数最高的{selection['returned_count']}个；可能还有食物未列出，请核对并手动补充。")
        return {"regions": [{**region, "detected_class": detected["detected_class"],
                             "detection_score": float(detected["detection_score"]),
                             "suggested_class": detected["detected_class"], "predictions": candidates,
                             "needs_review": detected["detected_class"] != candidates[0]["class_name"],
                             "review_reason": ("detector_classifier_disagreement"
                                               if detected["detected_class"] != candidates[0]["class_name"] else None)}
                            for region, detected, candidates in zip(regions, detections, predictions)],
                "warnings": warnings, "selection": selection,
                "detector": detector_info,
                "note": "已自动定位可见食物并给出局部分类候选。定位框可能包含遮挡物，也可能漏检或重复检出；请逐项核对菜品，每份食物只输入一次克数。完全遮住的食物需手动添加，重量不能从图片确定。"}

    def _recognize_open(self, image):
        from .open_food import validate_catalog
        output = self._open_model().predict(image)
        if not isinstance(output, dict) or not isinstance(output.get("foods"), list):
            raise RuntimeError("开放识别返回无效结果")
        catalog = validate_catalog(output.get("catalog"))
        names = {row["id"]: row["name"] for row in catalog}
        foods = output["foods"]
        geometry = validate_regions(foods, image.size) if foods else []
        clean = []
        for food, region in zip(foods, geometry):
            if food.get("class_name") not in names or food.get("name_zh") != names[food["class_name"]]:
                raise RuntimeError("开放识别的菜名与目录不一致")
            clean.append({**region, "class_name": food["class_name"], "name_zh": food["name_zh"]})
        selection = output.get("selection")
        if (not isinstance(selection, dict)
                or type(selection.get("candidate_count")) is not int
                or type(selection.get("returned_count")) is not int
                or not 0 <= selection["returned_count"] <= selection["candidate_count"] <= 64
                or selection["returned_count"] != len(clean)
                or type(selection.get("truncated")) is not bool
                or selection["truncated"] != (selection["candidate_count"] > len(clean))):
            raise RuntimeError("开放识别返回无效候选数量")
        return {**output, "foods": clean, "catalog": catalog}

    def _detect_fpb_portions(self, payload):
        from .instance_mass import ALIASES, FPB_PREPARATION_REFERENCES
        from .open_food import food_id
        from .regions import MIN_REGION_PIXELS
        image = self._decode_image(payload)
        detector = self._instance_mass_model()
        if not detector.available or not self.fused_portion_estimator.available:
            raise RuntimeError("请先准备 FPB 检测和融合估重权重。")
        output = detector.predict(image)
        catalog, regions = {}, []
        small = 0
        for row in output["regions"]:
            left, top, right, bottom = row["bbox"]
            width, height = (right - left) * image.width, (bottom - top) * image.height
            if min(width, height) < 4 or width * height < MIN_REGION_PIXELS:
                small += 1
                continue
            source = row["source_class"]
            label = ALIASES[source][0] if source in ALIASES else source.replace("_", " ")
            identifier, name = food_id(label)
            catalog[identifier] = {"id": identifier, "name": name, "nutrition_ready": False}
            original = row["grams_estimate"]
            mass = None
            if original is not None:
                try:
                    estimate = self.fused_portion_estimator.compare_region(image, row["bbox"], original)
                except ValueError:
                    pass  # Retain the detected food even when its weight is unavailable.
                else:
                    mass = {**estimate, "target_scope": "food_instance", "grams_estimate": estimate["estimated_g"],
                            "source_class": source, "source_bbox": row["bbox"],
                            "note": "融合估重采用原模型的 25% 和整图与菜框回归值的 75%。请按本餐食用量核对。"}
                    reference_id = FPB_PREPARATION_REFERENCES.get(source)
                    if reference_id in self.ingredient_entries:
                        mass["preparation_reference_id"] = reference_id
            regions.append({"id": row["id"], "bbox": row["bbox"],
                            "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]],
                            "detected_class": identifier, "suggested_class": identifier, "detected_name": name,
                            "predictions": [{"class_name": identifier, "name_zh": name}],
                            "needs_review": True, "review_reason": "open_food_requires_confirmation",
                            "source_class_id": row["source_class_id"], "source_class": source,
                            "upstream_g": original, "mass_estimate": mass})
        warnings = overlap_warnings(regions) + list(output.get("warnings", []))
        if small:
            warnings.append(f"另有 {small} 个候选框过小，无法在图上核对。")
        return {"profile": "open_food", "catalog": list(catalog.values()), "regions": regions,
                "image_predictions": [], "warnings": warnings,
                "selection": {"candidate_count": output["selection"]["candidate_count"], "returned_count": len(regions),
                              "truncated": output["selection"]["candidate_count"] > len(regions), "too_small": small},
                "detector": {**detector.metadata, "profile": "open_food", "method": "fpb_portions"},
                "needs_review": True, "note": "FPB 菜单覆盖 138 类，以中亚菜品为主。请核对框内菜名、份量及营养条目。"}

    def _detect_open(self, payload):
        from .instance_mass import associate_masses
        image = self._decode_image(payload)
        output = self._recognize_open(image)
        foods = output["foods"]
        masses, warnings = [None] * len(foods), []
        match_photo = None
        weight_model = self._instance_mass_model()
        weight_state = "not_installed"
        if foods and weight_model.available:
            try:
                weights = weight_model.predict(image)
                masses = associate_masses(foods, weights)
                if (self.fused_portion_estimator.available and any(masses) and not output["selection"]["truncated"]
                        and not weights.get("selection", {}).get("truncated", False)):
                    match_photo = upload_key(payload["image"])
                warnings.extend(weights.get("warnings", []))
                weight_state = "ready"
            except (RuntimeError, ValueError, OSError):
                weight_state = "failed"
                warnings.append("逐菜重量分析未完成，已保留菜品识别；可以重新识别重试。")
        regions = []
        for food, mass in zip(foods, masses):
            prediction = {"class_name": food["class_name"], "name_zh": food["name_zh"]}
            regions.append({"id": food["id"], "polygon": food["polygon"], "bbox": food["bbox"],
                            "detected_class": food["class_name"], "suggested_class": food["class_name"],
                            "detected_name": food["name_zh"], "predictions": [prediction],
                            "needs_review": True, "review_reason": "open_food_requires_confirmation",
                            "mass_estimate": mass})
            if mass and match_photo is not None:
                regions[-1]["fused_match_key"] = self.fused_portion_estimator.remember(match_photo, food["id"], mass)
        note = "已在本机识别可见食物，请核对菜名与边框。逐菜重量只有菜名和位置同时匹配时才显示，估计值需要核对。"
        return {"profile": "open_food", "regions": regions, "catalog": output["catalog"],
                "image_predictions": [{"class_name": row["id"], "name_zh": row["name"]} for row in output["catalog"]],
                "warnings": overlap_warnings(regions) + warnings, "selection": output["selection"],
                "detector": {**output.get("metadata", {}), "profile": "open_food"},
                "instance_mass": {"state": weight_state, "matched_count": sum(m is not None for m in masses),
                                  "metadata": weight_model.metadata},
                "needs_review": True, "note": note}

    def _predict_open(self, payload):
        if "regions" not in payload:
            result = self._detect_open(payload)
            return {**result, "predictions": result["image_predictions"]}
        from .open_food import validate_catalog
        image = self._decode_image(payload)
        regions = validate_regions(payload["regions"], image.size)
        catalog, predictions = {}, []
        for region in regions:
            crop, mask = isolate_region(image, region, 512, with_mask=True)
            output = self._recognize_open(crop)
            candidates, uncertain = region_name_candidates(output["foods"], mask)
            for candidate in candidates:
                key = candidate["class_name"]
                catalog[key] = {"id": key, "name": candidate["name_zh"], "nutrition_ready": False}
            predictions.append({**region, "predictions": candidates, "uncertain_names": uncertain, "mass_estimate": None})
        return {"profile": "open_food", "regions": predictions, "needs_review": True,
                "catalog": validate_catalog(list(catalog.values())), "warnings": overlap_warnings(regions),
                "note": "候选按圈内可见面积排列，请结合原图核对。圈选复核只更新候选，不估算重量。"}

    def _detect_chinese(self, payload):
        from .detection import CHINESE_DETECTION_NAMES, CHINESE_PROMPTS, CHINESE_STAPLES
        if not self.detector.available:
            raise RuntimeError("自动定位模型尚未安装，可改用整图中餐识别或手动圈选。")
        rgb = self._decode_image(payload)
        result = self.detector.detect_with_summary(rgb, prompts=dict(CHINESE_PROMPTS))
        if not isinstance(result, dict):
            raise RuntimeError("自动定位模型返回无效中餐结果。")
        detections, selection = result.get("regions"), result.get("selection")
        if (not isinstance(detections, list) or not isinstance(selection, dict)
                or type(selection.get("candidate_count")) is not int
                or type(selection.get("returned_count")) is not int
                or not 0 <= selection["returned_count"] <= selection["candidate_count"] <= 900
                or selection["returned_count"] != len(detections)
                or type(selection.get("truncated")) is not bool
                or selection["truncated"] != (selection["candidate_count"] > selection["returned_count"])):
            raise RuntimeError("自动定位模型返回无效中餐候选数量。")
        try:
            regions = validate_regions(detections, rgb.size) if detections else []
            for detection in detections:
                score = detection.get("detection_score")
                if (detection.get("detected_class") not in CHINESE_PROMPTS
                        or type(score) not in (int, float) or not 0 <= score <= 1):
                    raise ValueError("invalid Chinese localization")
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("自动定位模型返回无效中餐区域。") from exc
        # A bad localizer crop must not hide the actual full-image dish
        # classifier. These candidates describe the main dish in the image;
        # they are deliberately not extra detections or portion records.
        image_predictions = self._classify_chinese_images([rgb])[0]
        dish_indices = [i for i, detection in enumerate(detections)
                        if detection["detected_class"] not in CHINESE_STAPLES]
        crops = [isolate_region(rgb, regions[index], 224) for index in dish_indices]
        classified = self._classify_chinese_images(crops) if crops else []
        candidates_by_index = dict(zip(dish_indices, classified))
        output = []
        for index, (region, detection) in enumerate(zip(regions, detections)):
            name = detection["detected_class"]
            candidates = candidates_by_index.get(index, [])
            suggestion = name if name in CHINESE_STAPLES else (candidates[0]["class_name"] if candidates else None)
            output.append({**region, "detected_class": name, "detected_name": CHINESE_DETECTION_NAMES[name],
                           "detection_score": detection["detection_score"], "predictions": candidates,
                           "suggested_class": suggestion, "needs_review": True,
                           "review_reason": "chinese_candidate_requires_confirmation",
                           "nutrition_ready": False})
        warnings = overlap_warnings(regions)
        if selection["truncated"]:
            warnings.append(f"去重后有{selection['candidate_count']}个候选，仅显示{selection['returned_count']}个，请检查漏检。")
        return {"regions": output, "selection": selection, "warnings": warnings, "profile": "chinese",
                "image_predictions": image_predictions,
                "detector": {**self.detector.metadata, "prompts": dict(CHINESE_PROMPTS),
                             "classifier": self.chinese_classifier.metadata},
                "note": "整图参考候选针对主要菜肴，不是三种独立食物；逐框结果仍须核对，不能把重复区域重复计重。新菜品营养来源待补，不套用十类热量。"}


def create_server(app, port=8780):
    token = secrets.token_urlsafe(32)
    static = Path(__file__).parent / "static"
    inference_lock = threading.Lock()
    inference_routes = {
        "/api/predict", "/api/detect", "/api/estimate-mass",
        "/api/estimate-chinese-plate", "/api/lookup-regional-dish", "/api/estimate-components",
        "/api/named-portion-reference", "/api/ingredient-photo-portion", "/api/ingredient-retrieval-portion",
        "/api/preview-plate-dishes", "/api/estimate-mixed-plate",
        "/api/compare-fused-portion",
    }

    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/mixed-plate": ("index.html", "text/html; charset=utf-8"),
        "/mixed-plate.js": ("mixed-plate.js", "text/javascript; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        "/personal-portions.js": ("personal-portions.js", "text/javascript; charset=utf-8"),
        "/weighed-history.js": ("weighed-history.js", "text/javascript; charset=utf-8"),
        "/piece-weights.js": ("piece-weights.js", "text/javascript; charset=utf-8"),
        "/package-labels.js": ("package-labels.js", "text/javascript; charset=utf-8"),
        "/recipe-builder.js": ("recipe-builder.js", "text/javascript; charset=utf-8"),
        "/plate-total.js": ("plate-total.js", "text/javascript; charset=utf-8"),
        "/plate-leftovers.js": ("plate-leftovers.js", "text/javascript; charset=utf-8"),
        "/meal-timing.js": ("meal-timing.js", "text/javascript; charset=utf-8"),
        "/meal-log-backup.js": ("meal-log-backup.js", "text/javascript; charset=utf-8"),
        "/app.css": ("app.css", "text/css; charset=utf-8"),
        "/meal-example.jpg": ("meal-example.jpg", "image/jpeg"),
        "/meal-example-pizza.png": ("meal-example-pizza.png", "image/png"),
        "/meal-example-mixed.png": ("meal-example-mixed.png", "image/png"),
        "/meal-examples.js": ("meal-examples.js", "text/javascript; charset=utf-8"),
        **app.portion_photo_assets,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def local(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def reply(self, status, value, kind="application/json; charset=utf-8"):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                # Cancelling browser waiting does not interrupt model inference.
                # A finished result may therefore have no listening client.
                return

        def do_GET(self):
            if not self.local():
                return self.reply(403, {"error": "Local access only"})
            path = urlsplit(self.path).path
            if path == "/api/info":
                return self.reply(200, {**app.info(), "token": token})
            if path in assets:
                name, kind = assets[path]
                return self.reply(200, (static / name).read_bytes(), kind)
            return self.reply(404, {"error": "Not found"})

        def do_POST(self):
            if not self.local() or not secrets.compare_digest(self.headers.get("X-Food-Token", ""), token):
                return self.reply(403, {"error": "Invalid local session"})
            route = urlsplit(self.path).path
            actions = {"/api/predict": app.predict, "/api/detect": app.detect, "/api/estimate": app.estimate,
                       "/api/package-label-preview": app.preview_package_label,
                       "/api/estimate-meal": app.estimate_meal, "/api/estimate-mass": app.estimate_mass,
                       "/api/reconcile-plate-weight": app.reconcile_plate_weight,
                       "/api/estimate-chinese-plate": app.estimate_chinese_plate,
                       "/api/named-portion-reference": app.lookup_named_portion,
                       "/api/ingredient-photo-portion": app.estimate_ingredient_portion,
                       "/api/ingredient-retrieval-portion": app.estimate_ingredient_retrieval_portion,
                       "/api/preview-plate-dishes": app.preview_plate_dishes,
                       "/api/estimate-mixed-plate": app.estimate_mixed_plate,
                       "/api/compare-fused-portion": app.compare_fused_portion,
                       "/api/lookup-regional-dish": app.lookup_regional_dish,
                       "/api/estimate-components": app.estimate_components,
                       "/api/annotations/validate": app.validate_annotations,
                       "/api/weighed-photo/validate": app.validate_weighed_photo}
            if route not in actions:
                return self.reply(404, {"error": "Not found"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 12_000_000:
                    raise ValueError("请求大小不符合要求")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid request")
                if route in inference_routes:
                    # Transformers shares process-wide initialization state during
                    # from_pretrained. Separate model locks cannot protect cold starts.
                    with inference_lock:
                        result = actions[route](payload)
                else:
                    result = actions[route](payload)
                return self.reply(200, result)
            except RuntimeError as exc:
                return self.reply(503, {"error": str(exc)})
            except (ValueError, TypeError, KeyError, OSError) as exc:
                return self.reply(400, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
