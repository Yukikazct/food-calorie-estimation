"""Build a brand-specific reference from matching SunnyHills package labels."""
from hashlib import sha256
import json
import re

from prepare_chinese_portions import ROOT


RAW = ROOT / "data/raw/taiwan_brand_foods"
OUTPUT = ROOT / "data/taiwan_brand_foods.json"
PAGES = {
    5: "9ac5f6ccf354012553d94104bb2c45c788e7d852ed9702bc85012c7febd39aba",
    10: "57219e169f44235341300228ffbf1af416b3a5b96bf1c95ad4897eedfd310b86",
}
SOURCE = "https://www.sunnyhills.com.sg/products/pineapple-cake-{}pcs"


def package_values(count, digest):
    path = RAW / f"sunnyhills-pineapple-cake-{count}pcs.html"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"SunnyHills {count}-piece product page differs from its pinned snapshot")
    page = raw.decode("utf-8")
    if f"Pineapple Cake - {count}pcs" not in page:
        raise ValueError(f"Incorrect SunnyHills product page for {count}-piece package")
    grams = re.findall(r"<strong>Serving Size</strong>: (\d+)g \(each piece\)", page)
    kcal = re.findall(r"<strong>Nutrition Information \(per serving\)</strong>: Calories (\d+)kcal", page)
    if len(grams) != 1 or len(kcal) != 1:
        raise ValueError("Expected one labeled portion weight and energy value per product page")
    return int(grams[0]), int(kcal[0])


def prepare():
    portions = {package_values(count, digest) for count, digest in PAGES.items()}
    if len(portions) != 1:
        raise ValueError("The SunnyHills package labels disagree")
    (grams, kcal), = portions
    per100 = kcal * 100 / grams
    source_label = "微热山丘 · 新加坡商品营养标签"
    sources = [SOURCE.format(count) for count in PAGES]
    entry = {
        "name_zh": "凤梨酥（微热山丘，新加坡标签）",
        "status": "verified_reference",
        "category": "台湾糕点（品牌标签）",
        "search_names": ["凤梨酥", "鳳梨酥", "微熱山丘", "SunnyHills pineapple cake"],
        "source_label": source_label,
        "kcal_per_100g_low": per100,
        "kcal_per_100g_high": per100,
        "source_urls": sources,
        "references": [{"description": f"{source_label} · 每个 {grams} 克，{kcal} 千卡",
                        "kcal_per_100g": per100, "url": sources[0]}],
        "note": "5 个装和 10 个装的发布标签一致。此值对应微热山丘的新加坡商品页面，请按实际包装和食用克数核对。",
        "serving": {"grams": grams, "unit": "个", "source": sources[0], "source_label": source_label},
    }
    return {"schema_version": 1, "unit": "kcal_per_100g",
            "entries": {"tw_brand_sunnyhills_pineapple_sg": entry},
            "source_sha256": {SOURCE.format(count): digest for count, digest in PAGES.items()}}


if __name__ == "__main__":
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(prepare(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)
