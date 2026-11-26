"""Run the fixed, released Food-R1 comparator on a reviewed menu-free named-photo manifest."""
import argparse
import json
from pathlib import Path

from prepare_food_r1_referred_ingredients import make_prompt
from prepare_named_rgb_mass import ROOT, digest, read, write_new
from study_named_mass_ensemble import OUT as SETTINGS, load_public, predict_public


def run(manifest, output):
    rows = read(manifest)
    allowed = {"photo","group","path","image_sha256","target_name","class_name","query_id"}
    if not rows or any(set(r) != allowed for r in rows) or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Provide only the registered image, one known name and query identifiers")
    jobs = [make_prompt(r["query_id"],r["photo"],r["group"],r["path"],r["image_sha256"],r["target_name"]) for r in rows]
    output.mkdir(exist_ok=False)
    write_new(output/"protocol.json",{"method":"Original BF16 Food-R1. Identical prompt and greedy settings to the historical named-ingredient comparisons. No change based on the new image or intake answer.",
        "manifest":digest(manifest),"queries":jobs,"sources":{str(p.relative_to(ROOT)):digest(p) for p in
        (Path(__file__),SETTINGS/"protocol.json",ROOT/"scripts/study_named_mass_ensemble.py",ROOT/"scripts/prepare_food_r1_referred_ingredients.py")}})
    model, proc, mx = load_public()
    spec = read(SETTINGS/"protocol.json")
    pred = [predict_public(job,model,proc,mx,spec) for job in jobs]
    path = output/"predictions.json"
    write_new(path,pred)
    write_new(output/"lock.json",{"sha256":digest(path),"protocol":digest(output/"protocol.json"),"n":len(jobs)})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.manifest,args.output)
