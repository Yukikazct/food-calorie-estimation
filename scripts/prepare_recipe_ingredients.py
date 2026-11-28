"""Build or verify the small kitchen-ingredient menu against fixed public releases."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from foodcal.nutrition import load_nutrition

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/recipe_ingredients.json"
RAW = ROOT / "data/raw"
CFS_URL = "https://www.cfs.gov.hk/resources/Nutrient%20profiles_FRL.xlsx"
FDC_BULK = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"
ARS_BULK = "https://www.ars.usda.gov/ARSUserFiles/80400525/Data/SR-Legacy/SR-Leg_ASC.zip"
INPUTS = {
    "hk_cfs": ("hk_cfs_nutrients/Nutrient profiles_FRL.xlsx", CFS_URL,
               "75c77d304a3d2199a1bac3326e9e0458e798f5519e569f4422556b3104ec475d"),
    "usda_fdc": ("usda_sr_legacy_201804/fdc_sr_legacy_201804.zip", FDC_BULK,
                 "b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0"),
    "usda_ars": ("usda_sr_legacy_201804/sr_legacy_ascii.zip", ARS_BULK,
                 "79705f75a7306d0910ad16dd4d66a5caf602dad528b99b77c7a510bfaf3d6e14"),
}

# Row numbers are Excel's physical row identifiers, including its empty second row.
# Fixed descriptions prevent a similarly named dish or a shifted translation being used.
CFS = (
    (88, "花生油", "Peanut oil", "peanut_oil", "花生油", "食用油脂", "食用油"),
    (89, "粟米油", "Corn oil", "corn_oil", "玉米油（粟米油）", "食用油脂", "玉米胚芽油"),
    (90, "芥花籽油", "Canola oil", "canola_oil", "低芥酸菜籽油（芥花籽油）", "食用油脂", "菜籽油"),
    (91, "橄榄油", "Olive oil", "olive_oil", "橄榄油", "食用油脂", "食用油"),
    (92, "牛油", "Butter", "butter", "黄油（乳制牛油）", "食用油脂", "奶油块"),
    (96, "猪油", "Lard", "lard", "猪油", "食用油脂", "猪脂"),
    (81, "甜豉油", "Soy sauce (sweetened)", "sweet_soy_sauce", "甜酱油（甜豉油）", "糖与调味品", "甜酱油"),
    (83, "蚝油", "Oyster sauce", "oyster_sauce", "蚝油", "糖与调味品", "蠔油"),
    (722, "灼菜心(不加油)", "Boiled flowering white cabbage (without oil)",
     "boiled_choy_sum", "菜心（水煮，不加油）", "蔬菜与菌菇", "白灼菜心"),
    (743, "蒸节瓜", "Steamed hairy melon", "steamed_hairy_melon", "节瓜（蒸熟）", "蔬菜与菌菇", "毛瓜"),
    (58, "牛角酥", "Croissant", "croissant", "原味可颂（牛角酥）", "面包与糕点", "可颂"),
)

# Historical NDB codes identify the chosen form. Energy is always read from the files.
USDA = {
    "糖与调味品": [
        ("19335", "白砂糖（颗粒状）", "白糖"), ("19334", "褐砂糖（美式红糖）", "红糖"),
        ("11935", "番茄沙司（普通调味款）", "番茄沙司 番茄调味酱 Ketchup"),
        ("19296", "蜂蜜（原味）", "蜂蜜"),
    ],
    "面粉与淀粉": [
        ("20481", "通用白面粉（未强化，干粉）", "小麦粉 中筋面粉"), ("20080", "全麦面粉（干粉）", "全麦粉"),
        ("20027", "玉米淀粉（干粉）", "粟粉 生粉"),
    ],
    "米与面": [
        ("20444", "长粒白米（生米，未强化）", "大米 生大米 白米"),
        ("20445", "长粒白米饭（煮熟，无盐，未强化）", "米饭 熟白米饭"),
        ("20036", "长粒糙米（生米）", "生糙米"), ("20037", "长粒糙米饭（煮熟）", "熟糙米饭"),
        ("20409", "鸡蛋面（干面，未强化）", "干面条"), ("20410", "鸡蛋面（煮熟，无添加盐，未强化）", "熟面条"),
        ("20133", "米粉（干米线）", "干米粉 米线"), ("20134", "米粉（煮熟米线）", "熟米粉 米线"),
        ("20420", "意大利面（干面，未强化）", "干意面"), ("20421", "意大利面（煮熟，无添加盐，未强化）", "熟意面"),
    ],
    "蛋与豆制品": [
        ("01123", "鸡蛋（生，全蛋去壳）", "鸡蛋液 生鸡蛋"), ("01129", "鸡蛋（水煮全熟，去壳）", "水煮蛋 熟鸡蛋"),
        ("01124", "鸡蛋清（生）", "蛋白 蛋清"), ("16426", "硬豆腐（未烹调，硫酸钙点制）", "石膏豆腐 硬豆腐"),
        ("16427", "普通豆腐（未烹调，硫酸钙点制）", "石膏豆腐"),
    ],
    "禽肉与肉类": [
        ("05062", "鸡胸肉（生，去皮去骨）", "鸡脯肉 生鸡胸"), ("05064", "鸡胸肉（烤熟，仅肉）", "烤鸡胸 熟鸡胸"),
        ("10060", "猪里脊（生，仅瘦肉）", "猪柳 猪里脊肉"), ("10061", "猪里脊（烤熟，仅瘦肉）", "烤猪里脊"),
        ("23562", "牛肉末（生，90% 瘦肉）", "牛肉馅 碎牛肉"), ("23565", "牛肉末（锅炒熟，90% 瘦肉）", "炒牛肉末"),
    ],
    "鱼虾": [
        ("15149", "虾仁（生，混合品种）", "生虾 鲜虾"), ("15151", "虾仁（湿热烹熟，混合品种）", "熟虾"),
    ],
    "蔬菜与菌菇": [
        ("11529", "番茄（生，成熟红番茄）", "西红柿"), ("11090", "西兰花（生）", "花椰菜 青花菜"),
        ("11124", "胡萝卜（生）", "红萝卜"), ("11282", "洋葱（生）", "圆葱"),
        ("11333", "绿甜椒（生）", "青椒 甜椒"), ("11215", "大蒜（生）", "蒜头 蒜瓣"),
        ("11216", "生姜（生）", "姜 姜根"), ("11260", "白蘑菇（生）", "口蘑 洋菇"),
        ("11352", "马铃薯（生，带皮）", "土豆 洋芋"), ("11365", "马铃薯（带皮水煮后取肉，无盐）", "熟土豆"),
        ("11457", "菠菜（生）", "菠菜叶"), ("11109", "卷心菜（生）", "圆白菜 包菜 甘蓝"),
    ],
    "果干": [
        ("09032", "杏干（硫处理，未炖煮）", "杏干 干杏"),
        ("09298", "深色葡萄干（无籽）", "深色无籽葡萄干"),
    ],
    "坚果": [
        ("12155", "普通核桃仁（去壳）", "普通核桃仁 欧洲核桃仁"),
        ("12061", "原味扁桃仁（去壳）", "扁桃仁 巴旦木仁"),
    ],
    "饮品": [
        ("14209", "黑咖啡（冲泡，不加奶糖）", "滤泡咖啡 美式黑咖啡"),
        ("14210", "意式浓缩咖啡（不加奶糖）", "意式浓缩 Espresso"),
        ("14278", "绿茶（冲泡，不加糖）", "清泡绿茶"),
        ("14355", "红茶（冲泡，不加奶糖）", "清泡红茶"),
        ("01211", "全脂牛奶（乳脂 3.25%）", "全脂奶"),
        ("14148", "普通含糖可乐（非无糖）", "含糖可乐"),
        ("14003", "普通啤酒（非淡啤）", "啤酒"),
    ],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_release(source, download):
    relative, url, expected = INPUTS[source]
    path = RAW / relative
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Use --download to retrieve the fixed source.")
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        require(sha256(raw).hexdigest() == expected, f"Source changed: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Incorrect reference hash: {path}")
    return raw


def cfs_worksheets(raw):
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(BytesIO(raw)) as book:
        pres = ET.fromstring(book.read("xl/workbook.xml")).findall("./x:sheets/x:sheet", ns)
        require([e.get("name") for e in pres] == ["Eng", "繁", "简"], "Unexpected CFS worksheet order")
        strings = ["".join(s.itertext()) for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheets = {}
        for index, tab in enumerate(("Eng", "繁", "简"), 1):
            records = {}
            xml = ET.fromstring(book.read(f"xl/worksheets/sheet{index}.xml"))
            for row in xml.findall("./x:sheetData/x:row", ns):
                fields = {}
                for cell in row.findall("x:c", ns):
                    column = cell.attrib["r"].rstrip("0123456789")
                    if column not in ("A", "C", "D", "E"):
                        continue
                    value = cell.findtext("x:v", "", ns)
                    if value:
                        fields[column] = strings[int(value)].strip() if cell.get("t") == "s" else value
                records[int(row.attrib["r"])] = fields
            sheets[tab] = records
    require("per 100g" in sheets["Eng"][1]["A"] and sheets["Eng"][3]["E"] == "Energy\n(kcal)",
            "Unexpected CFS basis or energy column")
    return sheets


def entry(name, category, aliases, source, record, note):
    kcal = record["kcal_per_100g"]
    return {"name_zh": name, "status": "verified_reference", "category": category, "source_label": source,
            "search_names": list(dict.fromkeys([name, *aliases, record["source_description"]])),
            "kcal_per_100g_low": kcal, "kcal_per_100g_high": kcal, "source_urls": [record["url"]],
            "references": [record], "note": note}


def cfs_entries(raw):
    sheets = cfs_worksheets(raw)
    entries = {}
    for row, cn, en, key, name, category, alias in CFS:
        trans = [sheets[lang][row] for lang in ("简", "Eng", "繁")]
        require(trans[0]["C"] == cn and trans[1]["C"] == en, f"CFS food identity changed on row {row}")
        require(len({Decimal(t["E"]) for t in trans}) == 1 and all(t["D"] == "C" for t in trans),
                f"CFS translated values or source codes differ on row {row}")
        value = float(Decimal(trans[0]["E"]))
        reference = {"description": f"香港食物安全中心 · {cn}，简表 E{row}，每 100 克 {value:g} 千卡",
                     "source_description": en, "source_name_zh": cn, "source_name_zh_hant": trans[2]["C"],
                     "source_sheet": "简", "source_row": row, "energy_cell": f"E{row}", "source_code": "C",
                     "nutrient_unit": "KCAL", "basis_grams": 100, "kcal_per_100g": value, "url": CFS_URL}
        entries["ingredient_cfs_" + key] = entry(name, category, [cn, trans[2]["C"], alias], "香港食物安全中心", reference,
            "使用香港食物安全中心每 100 克可食部分参考值，请按实际加入并食用的克数填写。")
    return entries


def read_csv_table(book, members, table):
    with book.open(members[table]) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def historical_energy(raw):
    """Cross-check NDB food identities and nutrient 208 in the original ARS release."""
    with ZipFile(BytesIO(raw)) as book:
        def table(filename):
            for line in book.read(filename).decode("latin1").splitlines():
                yield [field.strip("~") for field in line.split("^")]
        require(any(row[:4] == ["208", "kcal", "ENERC_KCAL", "Energy"] for row in table("NUTR_DEF.txt")),
                "USDA historical energy units changed")
        names = {r[0]: r[2] for r in table("FOOD_DES.txt")}
        values = {r[0]: Decimal(r[2]) for r in table("NUT_DATA.txt") if r[1] == "208"}
    return names, values


def usda_entries(raw_fdc, raw_ars):
    needed = {code for rows in USDA.values() for code, _, _ in rows}
    with ZipFile(BytesIO(raw_fdc)) as book:
        members = {PurePosixPath(n).name: n for n in book.namelist()}
        energy = [r for r in read_csv_table(book, members, "nutrient.csv") if r["id"] == "1008"]
        require(len(energy) == 1 and (energy[0]["name"], energy[0]["unit_name"], energy[0]["nutrient_nbr"]) ==
                ("Energy", "KCAL", "208"), "USDA current energy definition changed")
        crosswalk = {r["NDB_number"].zfill(5): int(r["fdc_id"])
                     for r in read_csv_table(book, members, "sr_legacy_food.csv") if r["NDB_number"].zfill(5) in needed}
        selected = set(crosswalk.values())
        require(needed == crosswalk.keys() and len(selected) == len(needed), "Missing or ambiguous USDA source identity")
        foods = {int(r["fdc_id"]): r for r in read_csv_table(book, members, "food.csv") if int(r["fdc_id"]) in selected}
        nutrients = {}
        for row in read_csv_table(book, members, "food_nutrient.csv"):
            if row["nutrient_id"] == "1008" and int(row["fdc_id"]) in selected:
                fdc = int(row["fdc_id"])
                require(fdc not in nutrients, "Duplicated FoodData Central energy value")
                nutrients[fdc] = row
    old_names, old_energy = historical_energy(raw_ars)
    entries = {}
    for category, items in USDA.items():
        for code, name, aliases in items:
            fdc = crosswalk[code]
            food = foods[fdc]
            require(food["data_type"] == "sr_legacy_food" and old_names[code] == food["description"],
                    f"USDA releases disagree on food identity: {code}")
            nutrient = nutrients[fdc]
            value = Decimal(nutrient["amount"])
            require(value == old_energy[code] and 0 < value <= 1000, f"USDA releases disagree on energy: {code}")
            reference = {"description": f"USDA SR Legacy · FDC {fdc} · {food['description']}，每 100 克 {value:g} 千卡",
                         "source_description": food["description"], "fdc_id": fdc, "ndb_number": code,
                         "data_type": "SR Legacy", "published_date": food["publication_date"], "nutrient_id": 1008,
                         "energy_record_id": int(nutrient["id"]), "nutrient_unit": "KCAL", "basis_grams": 100,
                         "kcal_per_100g": float(value), "url": FDC_BULK}
            entries[f"ingredient_fdc_{fdc}"] = entry(name, category, aliases.split(), "USDA FoodData Central", reference,
                "请称可食部分，并选择与称重时生熟和加工状态一致的食材。")
    return entries


def build(download=False):
    entries = cfs_entries(load_release("hk_cfs", download))
    entries.update(usda_entries(load_release("usda_fdc", download), load_release("usda_ars", download)))
    expected = len(CFS) + sum(len(items) for items in USDA.values())
    require(len(entries) == expected == len({e["name_zh"] for e in entries.values()}), "Duplicate or missing ingredient")
    return {"schema_version": 1, "unit": "kcal_per_100g", "source_releases": {
                key: {"url": url, "sha256": hashed} for key, (_, url, hashed) in INPUTS.items()},
            "entries": entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing official release files and verify digests")
    parser.add_argument("--check", action="store_true", help="Confirm the checked-in JSON exactly matches the original tables")
    args = parser.parse_args()
    encoded = json.dumps(build(args.download), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(OUTPUT.read_text() == encoded, "Shipped ingredient data differs from the verified releases")
    else:
        with NamedTemporaryFile(dir=OUTPUT.parent, mode="w", encoding="utf-8", delete=False) as temporary:
            temporary.write(encoded)
        staged = Path(temporary.name)
        try:
            load_nutrition(staged)
            staged.replace(OUTPUT)
        finally:
            staged.unlink(missing_ok=True)
    print(f"Verified {len(load_nutrition(OUTPUT)['entries'])} ingredients in {OUTPUT}")
