"""Apply the Café 1 training-selected Food-R1 mix to the independently sealed camera-A side images."""

import argparse
import json
from pathlib import Path

from prepare_named_rgb_mass import digest, read, write_new
from study_named_mass_ensemble import OUT as TRAINING, blend, load_public, predict_public

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "runs/nutrition5k_mixed_side_external_v1"
OUT = ROOT / "runs/nutrition5k_mixed_side_named_ensemble_v1"
INPUT_HASH = "6653f7f1c02da157050e7a83c9a31081d1182b67c226a6e9ccafb15b831568e4"


def freeze():
    if digest(COHORT / "queries.json") != INPUT_HASH:
        raise ValueError("Sealed side-view inputs changed")
    source = (Path(__file__), ROOT / "scripts/study_named_mass_ensemble.py", TRAINING / "protocol.json",
              COHORT / "queries.json", COHORT / "local_predictions.json", COHORT / "eligibility.json",
              COHORT / "local_lock.json", COHORT / "independent_input_verification.json")
    OUT.mkdir(exist_ok=True)
    write_new(OUT / "protocol.json", {
        "scope":"One unchanged public Food-R1 prompt per given name and camera-A first frame, and the same named local estimator and mixing fraction as the Café2 overhead evaluation. Use all 45 queries, including four unsupported by the local model. Restrict the local/median conditional comparison to its reported coverage. The 15 scan sessions are independent of the named training and historical evaluation; two have never appeared in the broader historical overhead or singleton-side roles. Report that two-session subset descriptively.",
        "inference":"Use the unchanged frozen Food-R1 release, greedy output, pixel specification and parser from the Cafe1 training-selection protocol. Use the training-selected fraction globally. If only one component gives grams, keep it; if neither does, record null. Do not choose a camera, class, threshold or model weight using the held portions.",
        "input_sha256":{str(p.relative_to(ROOT)):digest(p) for p in source},
    })


def lock_once(path, payload):
    if path.exists():
        if payload != read(path):
            raise ValueError(f"The existing lock {path} differs")
    else:
        write_new(path,payload)


def run():
    protocol = read(OUT / "protocol.json")
    if any(digest(ROOT / p) != h for p,h in protocol["input_sha256"].items()):
        raise ValueError("Frozen side-view recipe or local estimator inputs changed")
    selected = read(TRAINING / "selection.json")
    journal_hash = digest(TRAINING / "train_public.jsonl")
    if journal_hash != selected["training_predictions_sha256"] or journal_hash != read(TRAINING / "train_public_lock.json")["journal"]:
        raise ValueError("Training-only selection changed")
    fraction = selected["public_fraction"]
    plan = OUT / "generation_plan.json"
    lock_once(plan, {"public_fraction":fraction, "selection_sha256":digest(TRAINING / "selection.json"),
                     "cohort_sha256":INPUT_HASH, "train_generation":digest(TRAINING / "protocol.json")})
    jobs = read(COHORT / "queries.json")
    ours = {r["query_id"]:r for r in read(COHORT / "local_predictions.json")}
    if len(jobs) != 45 or len(ours) != 45 or set(ours) != {j["query_id"] for j in jobs}:
        raise ValueError("Missing or duplicated side target")
    output = OUT / "predictions.jsonl"
    previous = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    if [r["query_id"] for r in previous] != [r["query_id"] for r in jobs[:len(previous)]]:
        raise ValueError("Changed partial journal order")
    settings = read(TRAINING / "protocol.json")
    if len(previous) < len(jobs):
        model, processor, mx = load_public()
        with output.open("a", encoding="utf8") as stream:
            for index, job in enumerate(jobs[len(previous):], len(previous)+1):
                response = predict_public(job, model, processor, mx, settings)
                local = ours[job["query_id"]]
                if any(local[key] != job[key] for key in ("photo","group","target_name")):
                    raise ValueError("Local and public side-view inputs differ")
                a,b = local["candidate"],response["public_g"]
                value = b if a is None else blend(a,b,fraction)
                record = {k:job[k] for k in ("query_id","photo","group","target_name")}
                record.update(local=a,food_r1=b,ensemble=value,raw=response["raw"])
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
                stream.flush()
                if index % 6 == 0 or index == len(jobs):
                    print("Side Food-R1",index,"/",len(jobs),flush=True)
    lock_once(OUT / "prediction_lock.json",{"predictions_sha256":digest(output),"queries":len(jobs),
              "photos":len({j["photo"] for j in jobs}),"plan_sha256":digest(plan),"answer_key_used":False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    (freeze if parser.parse_args().phase=="freeze" else run)()
