"""Build extra prepared dishes and gram-based tea servings from pinned CFS sources."""

from hashlib import sha256
import json
import re
import subprocess
import unicodedata

from foodcal.nutrition import OBSERVED_SAMPLE_RANGE
from prepare_cfs_menu import CFS_SOURCE, EXPECTED, WORKBOOK, excel_rows
from prepare_chinese_portions import ROOT


OUTPUT = ROOT / "data/cfs_regional_foods.json"
TEA_REPORT = WORKBOOK.with_name("tea_en.pdf")
TEA_SHA256 = "39426e9461c5b330c67179cd2ed7e8bc9130febfa7138a21d003b0bc9bcddbea"
TEA_SOURCE = ("https://www.cfs.gov.hk/english/programme/programme_rafs/files/"
              "Sugar_and_energy_in_tea_based_beverages.pdf#page=36")
LABEL = "香港食物安全中心"
NOTE = "按香港食物安全中心参考样本和你输入的可食重量计算。配料、油糖用量和烹调方式会影响实际热量。"

WORKBOOK_NAMES = {
    "中式面包与糕点": {
        "菠萝包 (2002)", "菠萝包 (2018)", "牛脷酥", "油炸鬼", "炸两", "奶油多", "占酱多",
        "叉烧餐包", "椰丝奶油包", "菠萝红豆包", "肉松包", "红豆包", "栗子包", "鸡尾包 (2008)",
        "鸡尾包 (2018)", "叉烧菠萝包", "小蛋挞", "蛋挞", "椰丝挞", "葡挞", "鲜奶挞", "纸包蛋糕",
        "皮蛋酥 (焗)", "笑口枣", "油角", "豆沙锅饼", "葱油饼", "鸡蛋仔",
        "格仔饼（含牛油, 花生酱, 炼奶, 砂糖）",
    },
    "烧卤与炸物": {
        "叉烧", "烧肉", "乳猪", "豉油鸡", "炸鸡脾", "盐酥鸡", "烧鸭", "卤水鹅肾", "卤水鹅肠",
        "卤水鹅", "烧鹅 (2019)",
    },
    "中式汤羹": {
        "响螺煲鸡汤", "酸辣汤", "粉葛汤", "青红萝卜猪肉汤", "西湖牛肉羹", "海鲜羹", "碗仔翅", "鱼肉生菜",
    },
}
SEARCH_NAMES = {
    "菠萝包 (2002)": ["菠萝包", "菠蘿包"],
    "菠萝包 (2018)": ["菠萝包", "菠蘿包"],
    "油炸鬼": ["油条", "油條"],
    "小蛋挞": ["蛋挞", "蛋撻"],
    "葡挞": ["葡式蛋挞", "葡式蛋撻"],
    "油角": ["角仔"],
    "乳猪": ["烤乳猪", "烧乳猪"],
    "豉油鸡": ["酱油鸡"],
    "盐酥鸡": ["咸酥鸡", "鹹酥雞"],
    "烧鹅 (2019)": ["烧鹅", "燒鵝"],
    "豆腐花": ["豆花"],
    "芒果布甸": ["芒果布丁"],
    "花生糯米糍": ["麻糬", "麻薯", "糯米糍"],
    "芒果糯米糍": ["麻糬", "麻薯", "糯米糍"],
    "西米布甸": ["西米布丁"],
    "擂沙汤丸": ["擂沙汤圆", "汤圆", "湯圓"],
    "芝麻汤丸糖水": ["芝麻汤圆", "汤圆", "湯圓"],
}
# Traditional Chinese row names on page 36, with their English translations.
TEA_NAMES = (
    ("珍珠奶茶", "珍珠奶茶", "Pearl tapioca milk tea"),
    ("芋香奶茶", "芋香奶茶", "Taro milk tea"),
    ("芝士奶盖绿茶", "芝士奶蓋／奶蓋綠茶", "Cheese milk foam/Milk foam"),
    ("抹茶拿铁", "抹茶拿鐵", "Matcha Latte"),
    ("百香果红茶", "百香果紅茶", "Passion fruit black tea"),
    ("芒果绿茶", "芒果綠茶", "Mango green tea"),
    ("茉莉绿茶", "茉莉綠茶", "Jasmine green tea"),
    ("蜂蜜绿茶", "蜂蜜綠茶", "Honey green tea"),
)


def clean(value):
    return " ".join(value.split())


def food(entry_name, category, search_names, low, high, references, source, note=NOTE):
    if not 0 < low <= high <= 1000:
        raise ValueError(f"Unexpected calorie value for {entry_name}")
    return {
        "name_zh": entry_name,
        "status": "verified_reference",
        "category": category,
        "source_label": LABEL,
        "search_names": list(dict.fromkeys(name for name in search_names if name != entry_name)),
        "kcal_per_100g_low": low,
        "kcal_per_100g_high": high,
        "source_urls": [source],
        "references": references,
        "note": note,
    }


def reference(description, value, url):
    return {"description": description, "kcal_per_100g": value, "url": url}


def workbook_entries():
    raw = WORKBOOK.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("The CFS workbook differs from the pinned source")
    english, traditional, simplified = [list(excel_rows(raw, sheet=sheet)) for sheet in (1, 2, 3)]
    header = next(row for row in simplified if "E" in row)
    if simplified[0]["A"] != "营养资料查询系统 (NIIS) - 营养成分 (每100克)" or header["E"] != "能量\n(千卡)":
        raise ValueError("Unexpected CFS energy unit")
    curated = {name: category for category, names in WORKBOOK_NAMES.items() for name in names}
    found = set()
    for en, zh, row in zip(*([r for r in rows if r.get("D") == "C"] for rows in
                             (english, traditional, simplified)), strict=True):
        name = clean(row["C"])
        if row["A"] == "即食食物" and row["B"] != "三文治、汉堡包及有馅面包":
            continue
        if row["B"] == "甜品" and name != "印度椰汁千层糕":
            category = "中式甜品与糖水"
        elif name in curated:
            category = curated[name]
            found.add(name)
        else:
            continue
        kcal = float(row["E"])
        if float(en["E"]) != kcal or float(zh["E"]) != kcal:
            raise ValueError(f"CFS workbook languages disagree for {name}")
        aliases = [clean(zh["C"]), clean(en["C"]), *SEARCH_NAMES.get(name, ())]
        yield food(name, category, aliases, kcal, kcal,
                   [reference(f"{LABEL}营养成分表 · {name}（每100克 {kcal:g} 千卡）", kcal, CFS_SOURCE)],
                   CFS_SOURCE)
    if found != curated.keys():
        raise ValueError(f"Missing CFS regional names: {curated.keys() - found}")


def tea_entries():
    if sha256(TEA_REPORT.read_bytes()).hexdigest() != TEA_SHA256:
        raise ValueError("The CFS tea report differs from the pinned source")
    table = subprocess.run(["pdftotext", "-f", "36", "-l", "36", "-layout", str(TEA_REPORT), "-"],
                           capture_output=True, text=True, check=True).stdout
    table = unicodedata.normalize("NFKC", table)
    if "Mean energy level [range]" not in table or "(kcal/100 g)" not in table or "portion (g)" not in table:
        raise ValueError("CFS tea table does not provide explicit energy and mass units")
    lines = table.splitlines()
    number_cells = re.compile(r"\s+(\d+)\s+(\d+)\s+\((\d+)-(\d+)\)\s*$")
    for name, traditional, english in TEA_NAMES:
        matches = [i for i, line in enumerate(lines) if unicodedata.normalize("NFKC", traditional) in line]
        if len(matches) != 1:
            raise ValueError(f"Missing CFS report row for {traditional}")
        i = matches[0]
        if english not in " ".join(lines[i:i+3]):
            raise ValueError(f"English CFS report label disagrees for {traditional}")
        row = next((match for line in lines[i:i+2] if (match := number_cells.search(line))), None)
        if not row:
            raise ValueError(f"Missing grams or calorie values for {traditional}")
        grams, mean, low, high = map(int, row.groups())
        if not low <= mean <= high or not 0 < grams <= 5000:
            raise ValueError(f"Invalid CFS serving values for {traditional}")
        label = f"{name}（原味，2018）"
        refs = [reference(f"香港食安中心茶饮研究第36页 · {name}原味样本每100克能量{bound} {value} 千卡", value, TEA_SOURCE)
                for bound, value in (("最低", low), ("最高", high))]
        note = (f"2018年香港非预包装原味样本均值为每100克 {mean} 千卡。"
                "热量区间按该研究中观测到的最低与最高能量密度和你输入的实际可食克数计算。")
        entry = food(label, "茶饮", [name, traditional, english], low, high, refs, TEA_SOURCE, note)
        entry["range_kind"] = OBSERVED_SAMPLE_RANGE
        entry["serving"] = {"grams": grams, "unit": "杯", "source": TEA_SOURCE,
                            "source_label": "香港食安中心茶饮研究 · 第36页"}
        yield entry


def prepare():
    entries = {}
    for entry in [*workbook_entries(), *tea_entries()]:
        key = "cfs_regional_" + sha256(entry["name_zh"].encode()).hexdigest()[:12]
        if key in entries:
            raise ValueError(f"Duplicate CFS regional entry {entry['name_zh']}")
        entries[key] = entry
    return {"schema_version": 1, "unit": "kcal_per_100g", "entries": entries,
            "source_sha256": {CFS_SOURCE: EXPECTED, TEA_SOURCE: TEA_SHA256}}


if __name__ == "__main__":
    result = prepare()
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)
    print(len(result["entries"]), "CFS regional food references")
