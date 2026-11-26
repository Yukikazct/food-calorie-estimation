"""Compare automatic ingredient names and mass on the same previously unused cafeteria RGBs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import unicodedata
import re

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_foodlmm_q2_answer_formats import named_items
from compare_dfood_external_auto_portions import OUT as UPSTREAM, counts, summarize
from prepare_named_rgb_mass import digest,read,write_new
from study_nutrition5k_auto_portions import OUT as LEARNED, infer,load_models

COHORT=ROOT/"runs/nutrition5k_cafe2_external_v1"
META=ROOT/"data/raw/nutrition5k/metadata/ingredients_metadata.csv"
OUT=ROOT/"runs/nutrition5k_cafe2_auto_vs_foodlmm_v1"


def normalized(name):
    return " ".join(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",name).casefold()))


def singular(word):
    if word.endswith("ies") and len(word)>4:
        return word[:-3]+"y"
    if word.endswith(("atoes","ches","shes","xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss","us","as")) and len(word)>3:
        return word[:-1]
    return word


def freeze():
    receipt=read(COHORT/"full_menu_lock.json")
    photos=read(COHORT/"photos.json")
    if digest(COHORT/"photos.json")!=receipt["image_only_sha256"] or len(photos)!=48:
        raise ValueError("Independent image-only cohort changed")
    if any(set(r)!={"photo","group","path","image_sha256"} for r in photos):
        raise ValueError("The image-only manifest contains extra metadata")
    with META.open(newline="") as f:
        dictionary={normalized(r["ingr"]) for r in csv.DictReader(f)}
    simplified=defaultdict(set)
    for name in dictionary:
        words=name.split()
        if words:
            simplified[" ".join(words[:-1]+[singular(words[-1])])].add(name)
    lex={k:next(iter(v)) for k,v in simplified.items() if len(v)==1}
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"foodlmm_inputs.json",photos)
    write_new(OUT/"lexicon.json",{"exact":sorted(dictionary),"singular_unique":lex})
    paths=(Path(__file__),LEARNED/"model.json",LEARNED/"selection.json",COHORT/"photos.json",COHORT/"full_menu_lock.json",
           ROOT/"scripts/replay_foodlmm_automatic_q2.py",ROOT/"scripts/audit_foodlmm_q2_answer_formats.py",META,
           UPSTREAM/"foodlmm_weight_receipt.json")
    write_new(OUT/"protocol.json",{"scope":"Automatic end-to-end identification and weight on 48 original Cafe2 RGB images; all positive weighed ingredients including "
              "training-OOV items enter the full denominator. Do not provide names, ranks, centering hints or ground-truth counts to either method. "
              "Use the preselected Cafe1 model as primary and retain its three training-selected ablations. FPB has a different cuisine-level vocabulary. "
              "The comparator here is released FoodLMM chat with its unchanged Q2 prompt, native freely generated mass markers, original mass-head weights, "
              "same greedy 512-token cap and audited Q2/Q0 output grammars. Keep unparseable, absent and truncated items visible in coverage. "
              "Include false positives and misses; add predicted grams by canonical ingredient within each photo. Primary English comparison normalizes case/punctuation "
              "and uses only an unambiguous singular/plural variant of the official source dictionary. A second strict match uses exact normalized strings. "
              "Do not collapse preparations, specific cuts, ingredients and finished recipes or generic things/specific species. Report all photos and common true positives. "
              "Report grams separately from name recognition; no gram value is assigned to a missed dish for a conditional MAE. "
              "kcal conversion of spurious out-of-dictionary names is undefined, so report per-true-item weight-induced kcal for known dictionary names "
              "and any extra grams lacking a conversion separately. These may understate complete energy error.",
              "artifacts_sha256":{p:digest(OUT/p) for p in ("foodlmm_inputs.json","lexicon.json")},
              "hashes":{str(p.relative_to(ROOT)):digest(p) for p in paths}})
    for name in ("foodlmm_unquantized","foodlmm_mass_head.safetensors"):
        (OUT/name).symlink_to(UPSTREAM/name,target_is_directory=(UPSTREAM/name).is_dir())
    shutil.copyfile(UPSTREAM/"foodlmm_weight_receipt.json",OUT/"foodlmm_weight_receipt.json")


def local():
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["hashes"].items()):
        raise ValueError("Ingredients comparison recipe changed")
    torch.set_num_threads(2)
    names,models,encoder=load_models(all_arms=True)
    items=[]
    for row in read(OUT/"foodlmm_inputs.json"):
        path=ROOT/row["path"]
        if digest(path)!=row["image_sha256"]:
            raise ValueError("Source RGB changed")
        with Image.open(path) as raw:
            results=infer(ImageOps.exif_transpose(raw).convert("RGB"),names,models,encoder)
        items.append({"photo":row["photo"],"group":row["group"],"outputs":results})
    write_new(OUT/"local_predictions.json",items)
    write_new(OUT/"local_lock.json",{"sha256":digest(OUT/"local_predictions.json"),"photos":len(items),"selected":read(LEARNED/"model.json")["chosen"]})


def bind():
    journal=OUT/"foodlmm_predictions.jsonl"
    if digest(journal)!=read(OUT/"foodlmm_receipt.json")["sha256"]:
        raise ValueError("External prediction was not locked")
    inputs=read(OUT/"foodlmm_inputs.json")
    saved=[json.loads(line) for line in journal.read_text().splitlines()]
    if [r["photo"] for r in inputs]!=[r["photo"] for r in saved]:
        raise ValueError("FoodLMM output did not cover all images")
    results=[]
    invalid=Counter()
    for row in saved:
        items,grammars,unbound=named_items(row)
        invalid["unassociated_markers"]+=len(unbound)
        invalid["generated_markers"]+=len(row["markers"])
        invalid["capped_photos"]+=int(not row["stopped_at_eos"])
        selected=[]
        for item in items:
            value=item["grams_estimate"]
            if value is None or not math.isfinite(value) or value<=0:
                invalid["without_positive_mass"]+=1
                continue
            selected.append({"name":item["source_class"],"estimated_g":value})
        results.append({"photo":row["photo"],"items":selected})
    write_new(OUT/"public_bound.json",results)
    write_new(OUT/"public_bound_lock.json",{"sha256":digest(OUT/"public_bound.json"),"invalid_or_truncated":dict(invalid),
              "source_journal":digest(journal),"parser_sha256":digest(ROOT/"scripts/audit_foodlmm_q2_answer_formats.py")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    phases={"freeze":freeze,"local":local,"bind":bind}
    parser.add_argument("phase",choices=phases)
    phases[parser.parse_args().phase]()
