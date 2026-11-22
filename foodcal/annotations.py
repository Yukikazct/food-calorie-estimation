"""Local review records: nutrition confirmation is never a ground-truth label.

The schema records visible regions and their portion membership separately.
Drafts can be exchanged, but only explicitly complete reviews enter evaluation.
"""
from copy import deepcopy
import hashlib
import io
import json
import re

from PIL import Image, ImageOps

from .instance_mass import MIN_MATCH_IOU, box_iou, valid_box
from .regions import MAX_REGIONS, validate_id, validate_regions

OCCLUSION = ("none", "partial", "heavy", "unknown")
SPLITS = ("unassigned", "train", "val", "test")
MAX_ANNOTATION_REGIONS = 256  # Ground truth must not inherit the detector's 12-box cap.


def _text(value, name, required=False, limit=2000):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f"{name}格式无效或尚未填写")
    return value.strip()


def image_identity(raw, filename=""):
    if len(raw) > 8_000_000:
        raise ValueError("请选择小于8MB的图片")
    try:
        with Image.open(io.BytesIO(raw)) as original:
            if original.width * original.height > 20_000_000:
                raise ValueError("图片超过2000万像素")
            image = ImageOps.exif_transpose(original)
            return {"sha256": hashlib.sha256(raw).hexdigest(), "width": image.width,
                    "height": image.height, "filename": filename}
    except Image.DecompressionBombError as exc:
        raise ValueError("图片超过2000万像素") from exc


def validate_annotation(document, classes, image_bytes=None, *, require_complete=False):
    """Validate and normalize a review; optionally bind it to actual image bytes."""
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("标注文件版本无效")
    # Reject NaN/Infinity in model metadata too; preserve raw model evidence.
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("标注必须是有限数值的JSON记录") from exc
    doc = deepcopy(document)
    identity, source, review = (doc.get(name) for name in ("image", "source", "review"))
    if not all(isinstance(value, dict) for value in (identity, source, review)):
        raise ValueError("标注缺少图片、来源或审核信息")
    if not isinstance(identity.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", identity["sha256"]):
        raise ValueError("原图SHA-256无效")
    width, height = identity.get("width"), identity.get("height")
    if any(type(n) is not int or n <= 0 for n in (width, height)) or width * height > 20_000_000:
        raise ValueError("原图尺寸无效")
    identity["filename"] = _text(identity.get("filename", ""), "图片文件名", limit=255)
    if image_bytes is not None:
        actual = image_identity(image_bytes)
        if any(identity[key] != actual[key] for key in ("sha256", "width", "height")):
            raise ValueError("标注与当前图片的哈希或EXIF校正后尺寸不一致")
    complete = review.get("complete")
    if type(complete) is not bool:
        raise ValueError("需要明确标注是否完成审核")
    review["reviewer"] = _text(review.get("reviewer", ""), "审核者", required=complete, limit=200)
    review["reviewed_at"] = review.get("reviewed_at")
    if complete and (not isinstance(review["reviewed_at"], str) or not review["reviewed_at"].strip()):
        raise ValueError("完成审核须记录审核时间")
    if require_complete and not complete:
        raise ValueError("草稿尚未完整审核，不能用于评估或训练标注")
    for key in ("dataset", "reference", "group_id", "permission"):
        source[key] = _text(source.get(key, ""), "来源" + key, required=complete)
    if source.get("split") not in SPLITS or source.get("domain") not in ("public", "canteen", "other"):
        raise ValueError("来源划分或场景类型无效")
    regions, portions = doc.get("regions"), doc.get("portions")
    if not isinstance(regions, list) or len(regions) > MAX_ANNOTATION_REGIONS:
        raise ValueError("离线标注最多包含256个可见区域")
    if not isinstance(portions, list) or len(portions) > MAX_ANNOTATION_REGIONS:
        raise ValueError("离线标注最多包含256份食物")
    if regions:
        if any(not isinstance(region, dict) for region in regions):
            raise ValueError("区域记录无效")
        identifiers = [validate_id(region.get("id")) for region in regions]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("区域编号不能重复")
        geometry = []
        for offset in range(0, len(regions), MAX_REGIONS):
            geometry.extend(validate_regions(regions[offset:offset + MAX_REGIONS], (width, height)))
        for region, normal in zip(regions, geometry):
            region.update(normal)
    portion_ids, membership, region_ids = set(), {}, {region["id"] for region in regions}
    for portion in portions:
        if not isinstance(portion, dict):
            raise ValueError("份量记录无效")
        identifier = validate_id(portion.get("id"))
        if identifier in portion_ids:
            raise ValueError("份量编号重复")
        portion_ids.add(identifier)
        refs = portion.get("region_ids")
        if not isinstance(refs, list) or len(refs) > MAX_ANNOTATION_REGIONS:
            raise ValueError("份量关联区域无效")
        for ref in refs:
            validate_id(ref)
            if ref not in region_ids or ref in membership:
                raise ValueError("区域不存在或重复归属多份食物")
            membership[ref] = identifier
        if portion.get("status") not in ("included", "excluded"):
            raise ValueError("份量状态无效")
        if portion.get("class_name") is not None and portion["class_name"] not in classes:
            raise ValueError("份量类别不在支持列表内")
        if complete and portion["status"] == "included" and portion.get("class_name") is None:
            raise ValueError("完整审核的份量必须明确实际类别")
        if type(portion.get("nutrition_confirmed")) is not bool:
            raise ValueError("营养确认状态无效")
        grams = portion.get("grams")
        if grams is not None and (type(grams) not in (int, float) or not 0 < grams <= 5000):
            raise ValueError("份量必须为空或0至5000克之间的有效值")
        if portion["nutrition_confirmed"] and (portion.get("class_name") is None or grams is None or portion["status"] == "excluded"):
            raise ValueError("营养确认须有明确类别和克数，未估算项不能确认营养值")
        portion["reason"] = _text(portion.get("reason", ""), "未估算原因", required=portion["status"] == "excluded")
    for region in regions:
        if region.get("portion_id") not in portion_ids or membership.get(region["id"]) != region["portion_id"]:
            raise ValueError("可见区域与份量归属不一致")
        if type(region.get("reviewed")) is not bool or type(region.get("ignore")) is not bool:
            raise ValueError("区域审核或忽略状态无效")
        if region.get("occlusion") not in OCCLUSION:
            raise ValueError("遮挡程度无效")
        if region.get("class_name") is not None and region["class_name"] not in classes:
            raise ValueError("区域类别不在支持列表内")
        region["ignore_reason"] = _text(region.get("ignore_reason", ""), "忽略区域原因", required=region["ignore"])
        if complete and not region["reviewed"]:
            raise ValueError("仍有未审核区域，不能标记完整审核")
        if complete and not region["ignore"] and region.get("class_name") is None:
            raise ValueError("已审核目标必须明确类别；无法确认时标记忽略区域")
        portion = next(p for p in portions if p["id"] == region["portion_id"])
        if not region["ignore"] and region.get("class_name") is not None and portion.get("class_name") is not None and portion["class_name"] != region["class_name"]:
            raise ValueError("同一份量的区域类别与已核对份量类别不一致")
        original = region.get("original", {})
        if not isinstance(original, dict):
            raise ValueError("原始预测记录无效")
        # Only the original detector region owns this hint. Keep the raw
        # prediction in original when normalizing an edited review for export.
        mass = region.get("mass_estimate")
        if mass is not None:
            same_target = (region.get("current_origin") != "manual"
                           and region["polygon"] == original.get("polygon")
                           and original.get("detected_class") is not None
                           and original["detected_class"] == region.get("class_name") == portion.get("class_name"))
            if (not same_target or not isinstance(mass, dict) or not valid_box(mass.get("source_bbox"))
                    or box_iou(region["bbox"], mass["source_bbox"]) < MIN_MATCH_IOU):
                region["mass_estimate"] = None
    if not isinstance(doc.get("model_metadata", {}), dict):
        raise ValueError("模型来源记录无效")
    for identifier in portion_ids:
        labels = {region["class_name"] for region in regions if region["portion_id"] == identifier
                  and not region["ignore"] and region.get("class_name") is not None}
        if len(labels) > 1:
            raise ValueError("同一份量不能包含不同菜品类别的区域")
    doc["notes"] = _text(doc.get("notes", ""), "备注", limit=5000)
    # A review may be a true negative only after explicit full-image review.
    doc["label_status"] = "reviewed" if complete else "draft"
    return doc


def validate_dataset(records, classes, *, require_complete=True, food101_splits=None):
    """Reject cross-split copies/capture groups and changes to original splits."""
    if not isinstance(records, list) or not records:
        raise ValueError("没有可用的标注记录")
    hashes, groups, normalized = {}, {}, []
    for record in records:
        doc = validate_annotation(record, classes, require_complete=require_complete)
        source, sha = doc["source"], doc["image"]["sha256"]
        split = source["split"]
        if split == "unassigned":
            raise ValueError("请先按原图或餐次分组确定划分")
        if sha in hashes:
            raise ValueError("同一原图存在重复记录，不能重复计入或跨集合")
        hashes[sha] = split
        # The global group id also catches a scene given differing dataset names.
        group = source["group_id"]
        if group in groups and groups[group] != split:
            raise ValueError("同一拍摄场景/餐次不能跨训练、验证和测试")
        groups[group] = split
        if food101_splits and sha in food101_splits and food101_splits[sha] != split:
            raise ValueError("不能更改已有Food-101图片的原始派生划分")
        normalized.append(doc)
    return normalized
