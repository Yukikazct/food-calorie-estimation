"""Independently transcribe and cross-check published app energies and S2 serving units on Figure S1."""

from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from prepare_nutrients_2024_commercial_photos import ROOT,RAW,OUT,sha,write

TARGET = OUT/"published_reference"
APPS = ("MyFitnessPal","Foodvisor","HealthifyMe","Fastic")
VERSIONS = dict(zip(APPS,("24.10.0","5.15.0-1","11.1.0","1.165.0"),strict=True))
# Figure panels are defined by the original rendered S1 labels and reviewed left to right, top to bottom.
# Dish amounts come from S2 pp4-5. No calories are inferred for the five single foods absent from Table 9.
SLOTS = [
    ("A11","Latte Coffee with Full Cream Milk",4,"220 mL","mL",220),
    ("A12","Vanilla Ice Cream",4,"79 g","g",79),
    ("A13","Iced Tea (Black Tea)",5,"250 mL","mL",250),
    ("A21","Instant Cup Noodles-Nongshim Shin",5,"68 g","g",68),
    ("A22","Boiled Egg",5,"1 egg","unit",None),
    ("A23","Green Tea",5,"200 mL","mL",200),
    ("A31","Brown Rice (steamed)",5,"200 g","g",200),
    ("A32","Beer - Bottled",4,"325 mL","mL",325),
    ("A33","Side Salad",4,"65 g","g",65),
    ("A41","Garlic Bread",4,"2 slices (52 g)","g",52),
    ("A42","Potato Chips",4,"21 g","g",21),
    ("A43","Savoury Biscuit (Sakata Seaweed cracker)",5,"21 g","g",21),
    ("A51","Kimchi",5,"50 g","g",50),
    ("A52","Galbi-Korean BBQ Marinated Beef Short Ribs",5,"150 g","g",150),
    ("A53","Pepsi Max Can",4,"355 mL","mL",355),
    ("B11","Eggs on toast with butter",4,"White toast 2 slices; fried egg 1 egg; butter 20 g","mixed_units",None),
    ("B12","Hamburger",4,"300 g","g",300),("B13","Bibimbap",5,"219 g","g",219),
    ("B21","Spaghetti Bolognese",4,"312 g","g",312),("B22","Beef Pho",5,"357 g","g",357),
    ("B23","Pearl Milk Tea (Full sugar)",5,"633 mL","mL",633),
    ("B31","Beef and Vegetable Stir Fry",5,"274 g","g",274)]
# Independent visual reading of the print PDF tables on pp19-20: reference, then signed delta kJ in the four app columns.
VISUAL_KJ = {
 "A21":[1195,None,None,207,18],"A22":[235,50,12,87,50],"A11":[430,-7,-242,319,198],"A53":[6,None,None,None,-6],
 "A42":[487,136,-77,-56,659],"A23":[14,-14,-14,None,-14],"A13":[121,-111,-121,None,297],
 "A43":[334,None,None,None,294],"A52":[1820,-1109,-1176,None,None],"A51":[29,65,None,-12,34],
 "B11":[1623,-569,-556,155,-368],"B21":[1489,-192,-443,369,394],"B12":[2299,-1044,15,-667,-416],
 "B31":[1503,-591,-708,999,-185],"B22":[1424,233,701,170,40],"B13":[1100,2967,92,1373,-54],
 "B23":[2594,-1430,None,-1966,-1264]}


def plain(node):
    return re.sub(r"\s+"," ","".join(node.itertext())).strip()


def number(text):
    if text=="N/A":
        return None
    return int(text.strip("%").replace("−","-"))


def cells(row,table):
    values = [plain(c) for c in row]
    pos = (2,5,8,11) if table==10 and len(values)==14 else (2,4,6,8)
    return values[0],number(values[1]),[(number(values[i]),number(values[i+1])) for i in pos]


def product_values(ref,app_values,absence=None):
    rows = {}
    for app,(delta,percent) in zip(APPS,app_values,strict=True):
        if delta is None:
            status = absence or "published_NA_not_identified_or_not_applicable"
            total = None
        else:
            if ref is None:
                raise ValueError("Numerical app delta without reference")
            status = "numeric"
            total = ref+delta
            if total<0:
                raise ValueError("Negative reconstructed energy")
        rows[app] = {"status":status,"published_delta_kj":delta,"published_delta_percent":percent,
                     "reconstructed_app_kj":total,"reconstructed_app_kcal":total/4.184 if total is not None else None}
    return rows


def main():
    import json
    if sha(RAW/"article.xml")!="1d25d291a7ec1f2403d3974b342603f66968263fb03915edb09c63cbe28099a2":
        raise ValueError("Article XML changed")
    geom = json.loads((OUT/"figure_geometry.json").read_text())
    lock = json.loads((OUT/"image_lock.json").read_text())
    if sha(OUT/"figure_geometry.json")!=lock["geometry_sha256"] or sha(OUT/"images_only.json")!=lock["images_sha256"]:
        raise ValueError("Image lock changed before source alignment")
    by_slot = {f"{r['panel']}{r['row']}{r['column']}":r for r in geom}
    root = ET.parse(RAW/"article.xml").getroot()
    by_name = {v[1]:v for v in SLOTS}
    tabulated,component_rows = {},[]
    for table in root.findall(".//table-wrap"):
        label = plain(table.find("label"))
        if label not in ("Table 9","Table 10"):
            continue
        n = int(label.split()[-1])
        mixed_slot = None
        for tr in table.findall(".//tbody/tr"):
            first = plain(tr[0])
            if len(tr)==1 or first.startswith("Mean energy difference"):
                continue
            label,ref,app = cells(tr,n)
            if label in by_name and ((n==10 and by_name[label][0].startswith("B")) or n==9):
                slot = by_name[label][0]
                if [ref,*[v[0] for v in app]]!=VISUAL_KJ[slot]:
                    raise ValueError(f"XML differs from independently read print table {n} at {slot}")
                if slot in tabulated:
                    raise ValueError("More than one printed dish-level output for one image")
                tabulated[slot] = (n,ref,app)
                if n==10:
                    mixed_slot = slot
            elif n==10 and mixed_slot:
                entry = {"photo":by_slot[mixed_slot]["photo"],"component":label,"reference_kj":ref,"products":product_values(ref,app)}
                if len(tr)==14:
                    entry["published_component_identification_notes"] = {key:plain(tr[i]) for key,i in zip(APPS,(4,7,10,13),strict=True)}
                component_rows.append(entry)
            else:
                raise ValueError(f"Unmapped published row {label}")
    if set(tabulated)!=set(VISUAL_KJ) or len(tabulated)!=17 or len(SLOTS)!=len(by_slot):
        raise ValueError("Unmapped published whole-dish row")
    result = []
    for slot,label,page,amount,unit,value in SLOTS:
        src = by_slot[slot]
        table,ref,app = tabulated.get(slot,(None,None,[(None,None)]*len(APPS)))
        result.append({"photo":src["photo"],"image_sha256":src["sha256"],"figure_slot":slot,"supplement_page":src["page"],
            "printed_dish":label,"s2_page":page,"s2_amount":amount,"s2_unit":unit,"reference_serving_g":value if unit=="g" else None,
            "reported_ml":value if unit=="mL" else None,"table":table,"source_reference_kj":ref,
            "source_reference_kcal":ref/4.184 if ref is not None else None,
            "products":product_values(ref,app,"whole_photo_row_not_published" if table is None else None)})
    TARGET.mkdir(exist_ok=False)
    write(TARGET/"reference_rows.json",result)
    write(TARGET/"component_rows.json",component_rows)
    authors = [plain(r.find("given-names"))+" "+plain(r.find("surname")) for r in root.findall(".//article-meta/contrib-group/contrib[@contrib-type='author']/name")]
    rights = plain(root.find(".//article-meta/permissions"))
    receipt = {"utc":datetime.now(timezone.utc).isoformat(),"doi":"10.3390/nu16152573","authors":authors,"license":rights,
        "license_url":"https://creativecommons.org/licenses/by/4.0/","article_url":"https://doi.org/10.3390/nu16152573",
        "article_pdf_url":"https://mdpi-res.com/d_attachment/nutrients/nutrients-16-02573/article_deploy/nutrients-16-02573.pdf",
        "article_xml_url":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11314244/fullTextXML",
        "publisher_supplement_url":lock["publisher_archive"],"versions":VERSIONS,
        "design":"Methods 2.2.4 and 2.3.4, results 3.4.1–3.4.2, Tables 8–10. Researchers photographed real food at 45 degrees from 30 cm "
            "in controlled lighting/background and uploaded 22 images. Four of seven apps automatically returned an energy estimate "
            "from image-recognized food; three other apps reported recognition but no automatic energy. The AI energy workflow does not "
            "document manual gram entry, portion overrides or recognition corrections. Defaults and any required taps per individual app "
            "were not logged. The separate manual food logging arm is excluded. Mixed-dish name recognition was credited with all main "
            "components, even without individual identification; this study's component-% cannot be compared directly to exact matched named portions.",
        "units":"Presented app values are reconstructed integers in kJ: reference + published signed (app minus reference) kJ. kcal uses "
            "1 kcal = 4.184 kJ. Percent columns are retained as printed; they are not used to reconstruct energy. Literal N/A is not zero, "
            "and absent whole-photo table rows are not N/A. Numeric zero is retained. No app-specific portion weights, original API logs or "
            "actual original phone files are provided. For mixed foods use only the whole-recipe rows for meal energy (components may not sum to meal).",
        "scale_reference":"S2 gives recipe or serving amounts. Only explicitly gram-denominated total portions are comparable in g. "
            "Do not convert six mL beverages, one count-only egg or the count-plus-butter dish to total grams; no milk/other density assumption. "
            "The cup noodles list 68g and the amount of preparation water is unspecified. Recipes were entered with exact weights into Foodworks.online; "
            "packaged products used the same or similar database entries; Australian supermarket/Gongcha references filled some gaps. "
            "S2 does not establish that every item was independently weighed as plated; preserve this wording and keep missing energy references absent.",
        "independence":"All 22 rows retained irrespective of app coverage or local model behavior. Mapping uses figure order, visible food identity, "
            "and the printed S2 list. Comparisons use published captures reprinted from the authors' figure. This is not an API rerun. "
            "Coordinates, cropped PNG size and SHA256 are locked separately. Whole-dish kJ and each of four signed differences were cross-checked "
            "between Europe PMC JATS and a separate visual transcription of the print PDF pp19–20; S2 and S1 visually verified on supplement pp4–7.",
        "coverage":{"all_photos":len(result),"whole_photo_energy_reference":sum(r["source_reference_kj"] is not None for r in result),
                    "whole_photo_amount_units":dict(Counter(r["s2_unit"] for r in result)),
                    "commercial_numeric_outputs":{a:sum(r["products"][a]["status"]=="numeric" for r in result) for a in APPS},
                    "component_rows_separate":len(component_rows)},
        "files_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [RAW/"article.xml",RAW/"article.pdf",RAW/"publisher_supplement.zip",RAW/"supplement.pdf",
            OUT/"image_lock.json",Path(__file__),TARGET/"reference_rows.json",TARGET/"component_rows.json"]}}
    write(TARGET/"source_receipt.json",receipt)
    print("Locked official source and scoped complete table",receipt["coverage"])


if __name__=="__main__":
    main()
