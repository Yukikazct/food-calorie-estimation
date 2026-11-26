"""Validate user-attested weighed portions bound to a local photo."""

from decimal import Decimal

from .annotations import MAX_ANNOTATION_REGIONS, OCCLUSION, SPLITS, _text, image_identity
from .nutrition import MAX_GRAMS
from .regions import validate_id, validate_regions


METHODS = {"plate_scale_add": 1, "plate_scale_remove": -1, "scale_container": 1}
SOURCE_FIELDS = {"dataset": "数据来源", "reference": "来源说明", "group_id": "餐次或场景编号", "permission": "使用许可"}


def _ticks(value):
    if type(value) not in (int, float):
        raise ValueError("秤读数和份量须为非负数字，最多两位小数")
    decimal = Decimal(str(value))
    if not decimal.is_finite() or decimal < 0:
        raise ValueError("秤读数和份量须为有限的非负数字")
    numerator, denominator = decimal.as_integer_ratio()
    ticks, remainder = divmod(numerator * 100, denominator)
    if remainder:
        raise ValueError("秤读数和份量最多保留两位小数")
    return ticks


def _measurement(measurement):
    if not isinstance(measurement, dict):
        raise ValueError("请提供实际秤读数")
    method, readings = measurement.get("method"), measurement.get("readings")
    if not isinstance(method, str) or method not in METHODS or not isinstance(readings, list) or not readings:
        raise ValueError("请选择称重方式并填写前后秤读数")
    total, clean = 0, []
    for reading in readings:
        if not isinstance(reading, dict):
            raise ValueError("秤读数格式无效")
        before, after = reading.get("before_grams"), reading.get("after_grams")
        change = METHODS[method] * (_ticks(after) - _ticks(before))
        if change <= 0:
            raise ValueError("前后秤读数与所选称重方向不符")
        total += change
        if total > MAX_GRAMS * 100:
            raise ValueError("单份累计重量不得超过 5000 克")
        clean.append({"before_grams": before, "after_grams": after})
    return {"method": method, "readings": clean}, total


def validate_weighed_photo(record, entries, image_bytes):
    """Check the source, visible regions and scale arithmetic without storing data."""
    if (not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1
            or record.get("kind") != "foodcal_weighed_photo" or record.get("attested") is not True):
        raise ValueError("实称样本记录格式无效或尚未声明实称")
    image, source, portions = (record.get(key) for key in ("image", "source", "portions"))
    if not isinstance(image, dict) or not isinstance(source, dict):
        raise ValueError("实称样本缺少原图或来源信息")
    filename = _text(image.get("filename", ""), "图片文件名", limit=255)
    identity = image_identity(image_bytes, filename)
    if (image.get("sha256") != identity["sha256"] or any(
            type(image.get(key)) is not int or image[key] != identity[key] for key in ("width", "height"))):
        raise ValueError("实称样本与当前图片的哈希或EXIF校正后尺寸不一致")
    if source.get("domain") not in ("public", "canteen", "other") or source.get("split") not in SPLITS:
        raise ValueError("来源划分或场景类型无效")
    clean_source = {key: _text(source.get(key, ""), label, required=True) for key, label in SOURCE_FIELDS.items()}
    clean_source.update(domain=source["domain"], split=source["split"],
                        participant_id=_text(source.get("participant_id", ""), "参与者编号", limit=200))
    if not isinstance(portions, list) or not 1 <= len(portions) <= MAX_ANNOTATION_REGIONS:
        raise ValueError("请提供至少一份有可见区域的实称食物")
    clean_portions, portion_ids, region_ids = [], set(), set()
    size = (identity["width"], identity["height"])
    for portion in portions:
        if not isinstance(portion, dict):
            raise ValueError("实称份量格式无效")
        identifier, class_name = validate_id(portion.get("id")), portion.get("class_name")
        if identifier in portion_ids:
            raise ValueError("实称份量编号不能重复")
        portion_ids.add(identifier)
        if not isinstance(class_name, str) or class_name not in entries:
            raise ValueError("实称份量需要选定有来源的菜品条目")
        measurement, total = _measurement(portion.get("measurement"))
        if _ticks(portion.get("grams")) != total:
            raise ValueError("填写的份量与秤读数复算结果不一致")
        regions = validate_regions(portion.get("regions"), size)
        for region, original in zip(regions, portion["regions"], strict=True):
            if region["id"] in region_ids:
                raise ValueError("同一可见区域不能归属多份实称食物")
            region_ids.add(region["id"])
            if original.get("occlusion") not in OCCLUSION:
                raise ValueError("遮挡程度无效")
            region["occlusion"] = original["occlusion"]
        if len(region_ids) > MAX_ANNOTATION_REGIONS:
            raise ValueError("实称样本的可见区域数量过多")
        clean_portions.append({"id": identifier, "class_name": class_name, "name": entries[class_name]["name_zh"],
                               "grams": total / 100, "regions": regions, "measurement": measurement})
    return {"schema_version": 1, "kind": "foodcal_weighed_photo", "attested": True,
            "image": identity, "source": clean_source, "portions": clean_portions}
