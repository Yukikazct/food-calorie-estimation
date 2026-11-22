"""Validate and isolate user-selected visible food regions.

These polygons are supplied by the user, not detections or segmentation-model
output. Coordinates refer to the EXIF-corrected image. The existing classifier
and its whole-image preprocessing remain unchanged.
"""

import math
import re

from PIL import Image, ImageDraw


MAX_REGIONS = 12
MAX_VERTICES = 32
MIN_REGION_PIXELS = 64
# ImageNet mean, rounded to the nearest RGB byte. No invented image content.
BACKGROUND = (124, 116, 104)


def validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("每项需要由字母、数字、下划线或短横线组成的唯一编号（最多64字符）")
    return value


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (abs(_cross(a, b, p)) <= 1e-12
            and min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12)


def _intersects(a, b, c, d):
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    return ((ab_c * ab_d < 0 and cd_a * cd_b < 0)
            or _on_segment(a, b, c) or _on_segment(a, b, d)
            or _on_segment(c, d, a) or _on_segment(c, d, b))


def validate_regions(regions, size):
    """Return normalized geometry after rejecting ambiguous or excessive input."""
    if not isinstance(regions, list) or not 1 <= len(regions) <= MAX_REGIONS:
        raise ValueError(f"请圈选1至{MAX_REGIONS}个食物区域")
    width, height = size
    validated, ids = [], set()
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("食物区域格式无效")
        identifier = validate_id(region.get("id"))
        if identifier in ids:
            raise ValueError("食物区域编号不能重复")
        ids.add(identifier)
        polygon = region.get("polygon")
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= MAX_VERTICES:
            raise ValueError(f"每个区域需要3至{MAX_VERTICES}个边界点")
        points = []
        for point in polygon:
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point)):
                raise ValueError("区域坐标必须为0到1之间的有限数值")
            points.append([float(v) for v in point])
        if len({tuple(point) for point in points}) != len(points):
            raise ValueError("区域边界点不能重复；完成圈选时无需重复起点")
        count = len(points)
        for i in range(count):
            # Adjacent edges may meet, but may not turn back along each other.
            a, b, c = points[i - 1], points[i], points[(i + 1) % count]
            if _on_segment(a, b, c) or _on_segment(b, c, a):
                raise ValueError("区域边界不能折返或重叠")
            for j in range(i + 1, count):
                if j == i + 1 or (i == 0 and j == count - 1):
                    continue
                if _intersects(points[i], points[(i + 1) % count], points[j], points[(j + 1) % count]):
                    raise ValueError("区域边界不能自相交，请沿食物可见边缘重新圈选")
        area = abs(sum(points[i][0] * points[(i + 1) % count][1]
                       - points[(i + 1) % count][0] * points[i][1] for i in range(count))) / 2
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
        if (area * width * height < MIN_REGION_PIXELS
                or (bbox[2] - bbox[0]) * width < 4 or (bbox[3] - bbox[1]) * height < 4):
            raise ValueError("圈选区域太小，请至少圈出64像素面积且宽高均不少于4像素的可见食物")
        validated.append({"id": identifier, "polygon": points, "bbox": bbox})
    return validated


def _pixel_geometry(region, size):
    width, height = size
    left, top, right, bottom = region["bbox"]
    box = (math.floor(left * width), math.floor(top * height),
           min(width, math.ceil(right * width)), min(height, math.ceil(bottom * height)))
    points = [(x * width - box[0], y * height - box[1]) for x, y in region["polygon"]]
    return box, points


def isolate_region(image, region, input_size=224, *, with_mask=False):
    """Mask distractors and pad so the classifier center crop retains the ROI.

    The target occupies the center input_size/resize_size fraction of the
    square; the existing resize-then-center-crop consequently retains all of it.
    With with_mask=True, also return the aligned mask for checking crop predictions.
    """
    box, points = _pixel_geometry(region, image.size)
    crop = image.crop(box)
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    isolated = Image.composite(crop, Image.new("RGB", crop.size, BACKGROUND), mask)
    # Bound the padded square even for very wide/tall source images.
    limit = max(512, input_size * 2)
    if max(isolated.size) > limit:
        scale = limit / max(isolated.size)
        isolated = isolated.resize((max(1, round(isolated.width * scale)),
                                    max(1, round(isolated.height * scale))), Image.Resampling.BILINEAR)
    resize_size = round(input_size * 256 / 224)
    side = math.ceil(max(isolated.size) * resize_size / input_size) + 2
    square = Image.new("RGB", (side, side), BACKGROUND)
    offset = ((side - isolated.width) // 2, (side - isolated.height) // 2)
    square.paste(isolated, offset)
    if with_mask:
        selected = Image.new("L", square.size, 0)
        selected.paste(mask.resize(isolated.size, Image.Resampling.NEAREST), offset)
        return square, selected
    return square


def region_name_candidates(foods, mask):
    """Rank distinct returned names by visible support within the selected polygon."""
    supported, uncertain = [], []
    for food in foods:
        left, top, right, bottom = food["bbox"]
        box = (math.floor(left * mask.width), math.floor(top * mask.height),
               math.ceil(right * mask.width), math.ceil(bottom * mask.height))
        pixels = mask.crop(box)
        area = pixels.width * pixels.height
        inside = pixels.histogram()[255]
        if area and inside * 2 >= area:
            supported.append((inside, food))
        elif inside:
            uncertain.append(food)
    candidates = {}
    for _, food in sorted(supported, key=lambda entry: -entry[0]):
        candidates.setdefault(food["class_name"], {"class_name": food["class_name"], "name_zh": food["name_zh"]})
    uncertain_names = list(dict.fromkeys(food["name_zh"] for food in uncertain if food["class_name"] not in candidates))
    return list(candidates.values()), uncertain_names


def overlap_warnings(regions):
    """Conservative geometry-only warnings; no inference about food identity."""
    pairs = []
    for i, first in enumerate(regions):
        for second in regions[i + 1:]:
            a, b = first["bbox"], second["bbox"]
            if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
                continue
            # Rasterize only for this warning; exact geometry stays unchanged.
            masks = []
            for region in (first, second):
                mask = Image.new("1", (256, 256))
                ImageDraw.Draw(mask).polygon([(x * 255, y * 255) for x, y in region["polygon"]], fill=1)
                masks.append(mask)
            from PIL import ImageChops
            if ImageChops.logical_and(*masks).getbbox():
                pairs.append(f"{first['id']} / {second['id']}")
    if not pairs:
        return []
    return ["圈选区域可能重叠（" + "、".join(pairs) + "）。请检查是否包含其他食物；同一份食物的克数只计一次。"]
