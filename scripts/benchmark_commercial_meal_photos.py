"""Lock RGB-only FoodCal and published whole-plate predictions on the market study photographs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_named_rgb_mass import digest,read,write_new

SOURCE=ROOT/"runs/commercial_nutrients_2024_v1/images_only.json"
OUT=ROOT/"runs/commercial_22_local_models_v1"


def freeze():
    photos=read(SOURCE)
    if (digest(SOURCE)!="6772ce08c210724a95932a29f50970953c9c41df5ad4da49ee2fc23d22a58772" or len(photos)!=22
            or any(set(r)!={"photo","path","width","height","sha256"} for r in photos)):
        raise ValueError("Unrecognized commercial-panel upload manifest")
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json",{"scope":"All 22 published Figure S1 image panels in their original order. No answer labels, grams, energy, recognition outputs, supplemental meal names or source headers enter inference. The published panels preserve author composition but original handset bytes are unavailable. Run all methods on the same extracted PNGs. Sources and estimators were selected before per-image reference or commercial outputs were viewed by this analyst.",
        "primary_product":"Default local open Qwen/FPB HTTP with strict name, box, source and portion availability, recorded by an independent workflow. User confirmation remains mandatory. A partial subtotal is never scored as a complete default meal.",
        "secondary_product":"Optional fixed DFood-TJ WSDDN/set-prediction model with per-name estimates and official DFood kcal/100g. Sum all candidates it actually reports exactly as the research CLI. Flag zero proposals as abstention. Include arbitrary non-Chinese photos; no restriction to samples it recognizes correctly. Candidate sum is a simulated pre-confirmation research quantity, separate from default product output.",
        "research_controls":"Published DPF-Nutrition Food2K pretrained multi-task model, unmodified RGB + predicted relative depth, read its own mass (g) and calories (kcal) heads. Additional photo-only student Cafe1 meal model uses only the existing 1873 Cafe1 training photographs and training-group CV for all method choices. Its whole-meal calorie value is a research estimate distinct from the user's confirmed energy. One optional open FoodLMM total estimate uses released native learned heads and Q2 freely generated markers; show actual coverage and ambiguous totals.",
        "score":"Reference recipe/data kJ is distinct from calorimetry. Convert to kcal using exactly 4.184 kJ/kcal. For each actual commercial product use only published/reconstructible item results and its original workflow. On each named comparison show coverage and missingness for all 22, compare same served set, report kcal mean/median absolute error, signed error and more/less/equal absolute error and sample-level records. Separate items and combined meals where source allows. Do not label commercial mass differences if the article supplies only energy. Give original methods and limits for any corrections/portion defaults/screenshots. No method may be chosen by the 22-photo result.",
        "locked":{str(p.relative_to(ROOT)):digest(p) for p in (SOURCE,Path(__file__),ROOT/"scripts/infer_dfood_set_prediction.py",
                  ROOT/"runs/dfood_set_prediction_v1/model.json",ROOT/"foodcal/dpf_mass.py",ROOT/"models/dpf-nutrition/dpf_nutrition.py")}})


def inputs():
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["locked"].items()):
        raise ValueError("Benchmark inputs changed")
    return read(SOURCE)


def run(arm):
    rows=inputs()
    torch.set_num_threads(2)
    if arm=="dfood":
        import cv2
        from infer_dfood_set_prediction import OUTPUT,PlateFeatures,run as dish_predictions
        cv2.setNumThreads(1)
        encoder=PlateFeatures()
    elif arm=="dpf":
        from foodcal.dpf_mass import DpfMealEstimator
        encoder=DpfMealEstimator("cpu")
        encoder._load()
        captured={}
        hook=encoder.model.register_forward_hook(lambda _m,_x,out: captured.update({k:float(v.item()) for k,v in out.items()}))
    else:
        raise ValueError("Unexpected model")
    journal=OUT/(arm+".jsonl")
    prior=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r["photo"] for r in prior]!=[r["photo"] for r in rows[:len(prior)]]: raise ValueError("Unexpected journal")
    with journal.open("a") as stream:
        for row in rows[len(prior):]:
            path=ROOT/row["path"]
            if digest(path)!=row["sha256"]: raise ValueError("Photograph changed")
            if arm=="dfood":
                output=dish_predictions(path,OUTPUT,encoder)
                items=[{k:r[k] for k in ("food_id","name","estimated_g","kcal_per_100g","estimated_kcal_preview")} for r in output["candidates"]]
                values={"located":output["located"],"items":items,"grams":sum(r["estimated_g"] for r in items) if items else None,
                        "kcal":sum(r["estimated_kcal_preview"] for r in items) if items else None,"requires_confirmation":True}
            else:
                captured.clear()
                with Image.open(path) as raw: result=encoder.estimate(raw.convert("RGB"))
                if not all(np.isfinite(captured.get(k,np.nan)) for k in ("calories","mass")):
                    raise ValueError("Missing native whole-plate head output")
                values={"grams":captured["mass"],"kcal":captured["calories"],"raw_heads":dict(captured),"web_mass":result}
            stream.write(json.dumps({"photo":row["photo"],"sha256":row["sha256"],**values},ensure_ascii=False,allow_nan=False)+"\n");stream.flush()
    if arm=="dpf": hook.remove()
    write_new(OUT/(arm+"_lock.json"),{"sha256":digest(journal),"photos":len(rows),"plan":digest(OUT/"protocol.json")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","dfood","dpf"))
    phase=cli.parse_args().phase
    freeze() if phase=="freeze" else run(phase)
