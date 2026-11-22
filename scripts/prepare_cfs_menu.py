"""Extract ready-to-eat dishes from the Hong Kong CFS trilingual reference workbook."""
import json
from hashlib import sha256
import re
import subprocess
import unicodedata

from foodcal.nutrition import CFS_DIM_SUM_SOURCE, CFS_MENU_PATH, CFS_SOURCE, CFS_SERVING_SOURCE
from prepare_chinese_portions import ROOT, excel_rows


WORKBOOK = ROOT / "data/raw/hk_cfs_nutrients/Nutrient profiles_FRL.xlsx"
EXPECTED = "75c77d304a3d2199a1bac3326e9e0458e798f5519e569f4422556b3104ec475d"
GROUPS = {"中式点心", "粥", "港式小菜", "饭", "即食粉面", "其它即食食物"}
# Piece / roll units are specified in tables 1–4 or the example menus on pp. 18–19.
PIECES = ("鮮竹卷", "山竹牛肉", "鮮蝦腸粉", "雞包仔", "叉燒酥", "煎馬蹄糕", "蒸蘿蔔糕",
          "蛋黃蓮蓉包", "上素蒸粉果", "小籠包", "牛肉腸粉", "糯米卷", "叉燒包", "燒賣",
          "奶皇包", "叉燒腸粉", "蝦餃", "鹹水角")


def name_key(name):
    return "".join(unicodedata.normalize("NFKC", name).split()).replace("麪", "麵")


def serving_weights():
    sources = (("zh", "90bd2b836f36a19966145e89f40193d658b6b7f2bc020b203b714681ee9cb488",
                "本地粥粉麪飯的營養素含量（每個單位）"),
               ("en", "dba6a16528f6dcb797375f8133932659269fb5ae5249965df8543b3707d89080",
                "Nutrient Contents of Indigenous Congee, Rice and Noodle Dishes (per unit)"))
    columns = {}
    for lang, expected, heading in sources:
        path = WORKBOOK.with_name(f"rice_{lang}.pdf")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed CFS portion report ({lang})")
        text = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                              capture_output=True, encoding="utf-8").stdout
        _, sep, annex = text.rpartition(heading)
        if not sep:
            raise ValueError("Missing portion-weight annex")
        rows = []
        for line in annex.splitlines():
            # The first numeric column is measured unit weight; energy comes next.
            match = re.match(r"^(.*?)\s{2,}(\d \d{3}|\d{2,4})\s+(?=\d)", line)
            if match:
                rows.append((name_key(match[1]), int(match[2].replace(" ", ""))))
        columns[lang] = rows
    zh, en = columns["zh"], columns["en"]
    if len(zh) != 110 or [w for _, w in zh] != [w for _, w in en] or len(dict(zh)) != len(zh):
        raise ValueError("English and Chinese per-unit columns disagree")
    return dict(zh)


def dim_sum_pieces():
    path = WORKBOOK.with_name("dimsum_en.pdf")
    if sha256(path.read_bytes()).hexdigest() != "6f1582dd7158165ca3221304226e77d78ee7555a34bac3306f49520fd37b38a0":
        raise ValueError("Changed dim sum study")
    text = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                          capture_output=True, encoding="utf-8").stdout
    annex = unicodedata.normalize("NFKC", text).split("Nutrient contents of Chinese dim sum (per 100 g)",1)[1]
    per100, unit = annex.split("Nutrient contents of Chinese dim sum (per serving/unit)",1)
    def nutrients(block, name, expected):
        lines = block.splitlines()
        indices = [i for i,line in enumerate(lines) if "("+name+")" in line]
        if len(indices) != 1:
            raise ValueError("Missing or ambiguous annex item: " + name)
        i = indices[0]
        # For long English dish names the Chinese name may wrap to its own line.
        for line in (lines[i], lines[i-1], lines[i+1]):
            cols = re.search(r"(?:^|\s{2,})((?:\d|Trace).+?)\s*$", line)
            if cols and len(values := cols[1].split()) == expected:
                return values
        raise ValueError("Missing nutrient columns for " + name)
    portions = {}
    for name in PIECES:
        per = nutrients(per100,name,10)
        each = nutrients(unit.split("Annex VII")[0],name,14)
        # The two published energy column means are rounded to two significant figures.
        # Carbohydrate, protein and fat columns check alignment across page breaks.
        grams = 100 * float(each[0]) / float(per[0])
        for i,j in ((1,1),(3,2),(5,3)):
            if "Trace" in (each[i],per[j]) or float(per[j]) == 0:
                continue
            ratio = 100 * float(each[i]) / float(per[j])
            if not .90 <= ratio/grams <= 1.10:
                raise ValueError("Energy and macronutrient columns disagree for " + name)
        portions[name] = {"kcal_per_unit":float(each[0]), "study_kcal_per_100g":float(per[0]),
                          "unit":"条" if "腸粉" in name else "个"}
    return portions


def prepare():
    raw = WORKBOOK.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("The published CFS workbook has changed")
    simplified = list(excel_rows(raw, sheet=3))
    english = list(excel_rows(raw, sheet=1))
    traditional = list(excel_rows(raw, sheet=2))
    portions = serving_weights()
    pieces = dim_sum_pieces()
    if simplified[0]["A"] != "营养资料查询系统 (NIIS) - 营养成分 (每100克)":
        raise ValueError("Unexpected reference unit")
    header = next(row for row in simplified if "E" in row)
    if header["E"] != "能量\n(千卡)":
        raise ValueError("Unexpected energy column")
    foods = []
    food_sheets = ([r for r in sheet if r.get("D") == "C"] for sheet in (simplified, english, traditional))
    for row, translation, original in zip(*food_sheets, strict=True):
        if row.get("A") != "即食食物" or row.get("B") not in GROUPS:
            continue
        if not float(row["E"]) == float(translation["E"]) == float(original["E"]) or row["D"] != translation["D"]:
            raise ValueError("English and Chinese sheets disagree")
        name = row["C"]
        # Stable across row reordering. Retain preparation qualifiers in the name.
        food = {"id": "cfs_" + sha256(name.encode()).hexdigest()[:12], "name": name,
                "name_en": translation["C"], "name_zh_hant": original["C"],
                "category": row["B"], "kcal_per_100g": float(row["E"])}
        key = name_key(original["C"])
        if row["B"] in {"粥", "即食粉面", "饭"} and key in portions:
            food["serving_grams"] = portions[key]
        if row["B"] == "中式点心" and key in pieces:
            food["piece_reference"] = pieces.pop(key)
        foods.append(food)
    if pieces or len({f["id"] for f in foods}) != len(foods) or {f["category"] for f in foods} != GROUPS:
        raise ValueError("Unexpected CFS names or categories")
    return {"source": CFS_SOURCE, "workbook_sha256": EXPECTED, "unit": "kcal_per_100g",
            "serving_source": CFS_SERVING_SOURCE, "piece_source": CFS_DIM_SUM_SOURCE, "foods": foods}


if __name__ == "__main__":
    result = prepare()
    CFS_MENU_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(len(result["foods"]), "food references")
