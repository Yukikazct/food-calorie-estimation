"""Use the locked training mix of Food-R1 and the FoodCal head on another cafeteria."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_named_rgb_mass import digest,read,write_new
from study_named_mass_ensemble import OUT as TRAINING,blend,load_public,predict_public

COHORT=ROOT/"runs/nutrition5k_cafe2_external_v1"
OUT=ROOT/"runs/nutrition5k_cafe2_named_ensemble_v1"


def freeze():
    inputs=COHORT/"queries.json"
    if digest(inputs)!="1c17d93804fb703eccd3ffbe6a0153abf45884d02eb8dd22f9b4624aff52a118":
        raise ValueError("The externally frozen Cafeteria 2 queries changed")
    paths=(Path(__file__),Path(__file__).with_name("study_named_mass_ensemble.py"),TRAINING/"protocol.json",inputs,
           COHORT/"local_predictions.json",COHORT/"local_lock.json",COHORT/"full_menu_lock.json",COHORT/"plan.json")
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json",{"external":"Use every available, isolated, frozen RGB+name query from Cafeteria 2. "
              "Apply the Food-R1 fraction chosen solely on Cafe1 out-of-fold predictions. Share is identical for every queried name. "
              "When the local training vocabulary lacks a name, use Food-R1 alone. If Food-R1 does not give parseable mass, use the local estimate if available. "
              "If both abstain, keep an explicit abstention. Record model components and coverage. Compare external same-photo public and ensemble errors "
              "over all 144 targets and then over the local-supported intersection, plus the rank strata and confidence intervals grouped by scan session. "
              "Actual names/ranks/grams in the separate answer key cannot select parameters, membership, or the public share.",
              "input_sha256":{str(p.relative_to(ROOT)):digest(p) for p in paths}})


def run():
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["input_sha256"].items()):
        raise ValueError("Frozen external task changed")
    selection=read(TRAINING/"selection.json")
    if digest(TRAINING/"train_public.jsonl")!=selection["training_predictions_sha256"]:
        raise ValueError("Cafe1 selection source changed")
    fraction=selection["public_fraction"]
    locked=OUT/"generation_plan.json"
    recipe={"public_fraction":fraction,"selection_sha256":digest(TRAINING/"selection.json"),
            "cohort_sha256":digest(COHORT/"queries.json"),"train_generation":digest(TRAINING/"protocol.json")}
    if locked.exists():
        if recipe!=read(locked):
            raise ValueError("Selection changed during Cafeteria 2 generation")
    else:
        write_new(locked,recipe)
    jobs=read(COHORT/"queries.json")
    local={r["query_id"]:r for r in read(COHORT/"local_predictions.json")}
    if set(local)!={r["query_id"] for r in jobs}:
        raise ValueError("Local and external query targets differ")
    journal=OUT/"predictions.jsonl"
    prior=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [q["query_id"] for q in prior]!=[q["query_id"] for q in jobs[:len(prior)]]:
        raise ValueError("Changed query order")
    settings=read(TRAINING/"protocol.json")
    if len(prior)<len(jobs):
        model,processor,mx=load_public()
        with journal.open("a",encoding="utf8") as stream:
            for i,job in enumerate(jobs[len(prior):],len(prior)+1):
                row=predict_public(job,model,processor,mx,settings)
                ours=local[job["query_id"]]
                if (ours["photo"],ours["target_name"])!=(job["photo"],job["target_name"]):
                    raise ValueError("Different target received under the same query ID")
                a,b=ours["candidate"],row["public_g"]
                combined=b if a is None else blend(a,b,fraction)
                response={"query_id":job["query_id"],"photo":job["photo"],"group":job["group"],"target_name":job["target_name"],
                          "local":a,"food_r1":b,"ensemble":combined,"raw":row["raw"]}
                stream.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+"\n")
                stream.flush()
                if i%12==0 or i==len(jobs):
                    print("Cafeteria 2 named queries",i,"/",len(jobs),flush=True)
    write_new(OUT/"prediction_lock.json",{"predictions_sha256":digest(journal),"queries":len(jobs),"photos":len({j["photo"] for j in jobs}),
                                         "plan_sha256":digest(locked),"answer_key_used":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    (freeze if parser.parse_args().phase=="freeze" else run)()
