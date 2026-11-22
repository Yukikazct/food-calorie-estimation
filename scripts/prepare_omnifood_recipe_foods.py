"""Build explicit research-recipe references only where OmniFood8K energy can be reconstructed."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re

from prepare_chinese_portions import excel_rows
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_omnifood_source_audit import RAW, RUN

SOURCE = "https://doi.org/10.48550/arXiv.2604.12356"
ARCHIVE = "https://drive.google.com/file/d/1tUIa1jXMLxRGLyex_jVkmqmHneIMU0wG/view"
EXPECTED = {
    "8k-result.xlsx":"81ccd88cd355e4662ce11cbf5f84823f4ba63204c1a6fdf6f802b2ba22d20dac",
    "ingred-nutrition.xlsx":"bd813c63beb1de78c09bf9de1de7528b486430ea7985d5279dcdd61df0029458",
}
EPS = Decimal(".012")


def column(index):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[index] if index < 26 else letters[index//26-1]+letters[index%26]


def by_id(rows):
    ids = [r for r in rows if r.get("A","").isdigit()]
    result = {int(r["A"]):r for r in ids}
    if len(result)!=len(ids):
        raise ValueError("Duplicate published ID")
    return result


def books():
    for name,digest in EXPECTED.items():
        if digest_file(RAW/name)!=digest:
            raise ValueError("Archive worksheet differs from the verified release")
    standard=iter(excel_rows((RAW/"ingred-nutrition.xlsx").read_bytes()))
    header=next(standard)
    if (header["C"],header["D"])!=("Calories (kJ)","Calories (kJ)"):
        raise ValueError("Unexpected reference energy unit")
    density=defaultdict(set)
    ingredient_rows=by_id(standard)
    for key,item in ingredient_rows.items():
        # The display column C is offset by one row after ID 4. Check the numeric
        # D field against the adjacent literal before using it to reproduce the recipe.
        reference_rows=[item] if key<5 else [ingredient_rows.get(key+1,{})]
        for reading in reference_rows:
            value=re.fullmatch(r"([0-9.]+)(?:\s*kJ)?",reading.get("C",""),re.IGNORECASE)
            if value and Decimal(value[1])==Decimal(item["D"]):
                density[item["B"].casefold()].add(Decimal(item["D"]))
    raw=(RAW/"8k-result.xlsx").read_bytes()
    named=iter(excel_rows(raw,sheet=2))
    header=next(named)
    if [header[column] for column in ("A","C","E","F")] != ["ID","Name","Total Weight","Total Energy"]:
        raise ValueError("Unexpected recipe table")
    return density,by_id(excel_rows(raw)),by_id(named)


def build():
    density,scene,named = books()
    entries,confirmed,excluded={},[],[]
    for key,row in named.items():
        composition=scene[key]
        if any(abs(Decimal(composition[a])-Decimal(row[b]))>EPS for a,b in zip("BCDEF","EFGHI")):
            raise ValueError("Recipe and panel report conflicting totals")
        components=[]
        rejected=[]
        for offset in range(6,54,6):
            label=composition.get(column(offset))
            if not label:
                continue
            mass=composition.get(column(offset+1))
            energy=composition.get(column(offset+2))
            if not mass or not energy:
                rejected.append(label)
                continue
            g,kj=Decimal(mass),Decimal(energy)
            matches=[d for d in density[label.casefold()] if abs(g*d/100-kj)<=EPS]
            if g<=0 or len(matches)!=1:
                rejected.append(label)
            else:
                components.append((label,g,kj,matches[0]))
        published=Decimal(row["F"])
        weight=Decimal(row["E"])
        if rejected or not components or abs(sum(kj for _,_,kj,_ in components)-published)>EPS or weight<=0:
            excluded.append({"id":key,"name":row["C"],"unverified_ingredients":rejected})
            continue
        value=float((100*published/weight/Decimal("4.184")).quantize(Decimal(".1")))
        name=row["C"]
        entries[f"omni_recipe_{key}"] = {
            "name_zh":name+"（OmniFood8K 研究配方）","status":"verified_reference",
            "category":"研究配方","source_label":"OmniFood8K · 食材能量换算",
            "search_names":[name,row["D"]],"kcal_per_100g_low":value,"kcal_per_100g_high":value,
            "source_urls":[SOURCE,ARCHIVE],
            "references":[{"description":f"OmniFood8K · {name}，配方 ID {key}，每100克 {value:g} 千卡",
                           "kcal_per_100g":value,"url":ARCHIVE}],
            "note":"用研究记录的样品重量及食材能量总和换算，仅对应此研究配方。食用时请按实际克数填写。"}
        confirmed.append({"id":key,"name":name,"reported_sample_grams":float(weight),
                          "raw_ingredient_grams":float(sum(g for _,g,_,_ in components)),"published_kj":float(published),
                          "kcal_per_100g":value,
                          "ingredients":[{"name":n,"grams":float(g),"recorded_kj":float(k),"density_kj_per_100g":float(d)}
                                         for n,g,k,d in components]})
    if len(named)!=141 or len(entries)!=36 or len({v["name_zh"] for v in entries.values()})!=len(entries):
        raise ValueError(f"Verified recipe set changed ({len(entries)} of {len(named)})")
    return {"schema_version":1,"unit":"kcal_per_100g","entries":entries}, {
        "source":ARCHIVE,"paper":SOURCE,"worksheet_hashes":EXPECTED,"included":confirmed,"excluded":excluded,
        "energy_formula":"100 × sum(ingredient kJ) / reported finished-sample grams / 4.184; rounded to 0.1 kcal/100g",
        "recipe_quantity_scope":"Reference energy per reported gram; there is no typical serving size."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"data/omnifood_recipe_foods.json")
    parser.add_argument("--evidence",type=Path,default=RUN/"recipe_validation.json")
    args=parser.parse_args()
    data,audit=build()
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    write_json(args.evidence,audit)
    print(len(data["entries"]),len(audit["excluded"]))
