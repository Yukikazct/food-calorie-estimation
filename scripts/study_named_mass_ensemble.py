"""Compare training-selected combinations of Food-R1 and the local RGB portion regressor."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_food_r1_referred_ingredients import make_prompt
from prepare_named_rgb_mass import digest, read, write_new
from replay_referred_portion_prompt import MODEL_RECEIPT, RELEASE, parse

OUT = ROOT / "runs/nutrition5k_named_ensemble_v1"
LOCAL = ROOT / "runs/nutrition5k_named_mass_single_rgb_v2"
VISION = ROOT / "runs/food_r1_official_mlx_bf16_v1"
TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k/train.json"
SHARES = (0., .25, .5, .75, 1.)


def hashed(value):
    return sha256(("nutrition5k-portion-ensemble/" + value).encode()).hexdigest()


def freeze():
    train = read(TRAIN)
    choices = read(LOCAL / "selection.json")
    weights = read(VISION / "protocol.json")
    oof = defaultdict(list)
    for number, expected in enumerate(choices["fold_sha256"]):
        path = LOCAL / f"fold_{number}.json"
        if digest(path) != expected:
            raise ValueError("Out-of-fold training estimates changed")
        for record in read(path)["records"]:
            oof[record["idx"]].append(record)
    by_group = defaultdict(list)
    for i in oof:
        if len(oof[i]) == 3 and len({r["name"] for r in oof[i]}) == 3:
            by_group[train[i]["validation_group"]].append(i)
    groups = sorted(by_group, key=hashed)[:48]
    jobs, refs = [], {}
    for group in groups:
        i = min(by_group[group], key=lambda index: hashed(train[index]["photo"]))
        row = train[i]
        for record in sorted(oof[i], key=lambda r: hashed(r["name"])):
            name = record["name"]
            key = row["photo"] + "-" + hashed(name)[:12]
            jobs.append(make_prompt(key, row["photo"], row["group"], row["path"], row["image_sha256"], name))
            refs[key] = {"validation_group": group, "group": row["group"], "actual":record["grams"],
                         "local": record["values"][choices["best"]], "rank":record["rank"]}
    if len(jobs) != len(refs) or len(groups) < 20 or len(jobs) != 3*len(groups):
        raise ValueError("The independent training sample is too small or duplicates queries")
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "train_prompts.json",jobs)
    write_new(OUT / "train_oof_targets.json",refs)
    sources = (Path(__file__), TRAIN, LOCAL/"selection.json", LOCAL/"single_rgb_lock.json", VISION/"protocol.json",
               MODEL_RECEIPT, ROOT/"scripts/prepare_food_r1_referred_ingredients.py", ROOT/"scripts/replay_referred_portion_prompt.py")
    write_new(OUT/"protocol.json",{"purpose":"Learn a convex combination of the public Food-R1 response and the frozen local named RGB estimator. "
              "Use three named ingredients from one weighed training scan per source/near-duplicate connected group, up to 48 groups, selected by "
              "a fixed identifier hash. The group is absent from training the local prediction used to choose the blending fraction. "
              "Protein, energy, rank, other ingredients and measured weights do not enter either estimator. Choose the public fraction by mean "
              "absolute grams across all three targets on training groups, then largest public fraction on exact ties. An unparseable Food-R1 "
              "answer falls back to the local model. Separately report both component baselines and all covered cases. "
              "Apply the fixed fraction to the previously studied 30 scans/90 targets only after writing the training selection. "
              "This is an ensemble using Food-R1 at inference. No claim of matching it without the public model.",
              "units":"g per named ingredient", "fraction_grid":SHARES, "groups":len(groups), "jobs":len(jobs),
              "temperature":weights["temperature"],"seed":weights["seed"],"max_tokens":weights["max_tokens"],"image_processor_size":weights["image_processor_size"],
              "sources":{str(p.relative_to(ROOT)):digest(p) for p in sources},"prompts":digest(OUT/"train_prompts.json"),
              "targets":digest(OUT/"train_oof_targets.json")})
    print("Frozen",len(groups),"training groups,",len(jobs),"queries",flush=True)


def load_public():
    import mlx.core as mx
    from mlx_vlm import load
    receipt = read(MODEL_RECEIPT)
    for r in receipt["files"]:
        if digest(RELEASE/r["file"]) != r["sha256"]:
            raise ValueError("Food-R1 source weights changed")
    model, processor = load(str(RELEASE), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = read(VISION/"protocol.json")["image_processor_size"].copy()
    return model, processor, mx


def predict_public(job, model, processor, mx, spec):
    from mlx_vlm import generate
    path = ROOT/job["path"]
    if digest(path) != job["image_sha256"]:
        raise ValueError("Frozen RGB changed")
    with Image.open(path) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB")
    messages = [{"role":"system","content":[{"type":"text","text":job["system"]}]},
                {"role":"user","content":[{"type":"image"},{"type":"text","text":job["prompt"]}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    mx.random.seed(spec["seed"])
    answer = generate(model, processor, prompt, image=[photo], verbose=False, temperature=spec["temperature"], max_tokens=spec["max_tokens"]).text
    return {"query_id":job["query_id"], "raw":answer, "public_g":parse(answer)}


def generate_training():
    spec = read(OUT/"protocol.json")
    if any(digest(ROOT/p) != expected for p,expected in spec["sources"].items()) or digest(OUT/"train_prompts.json")!=spec["prompts"]:
        raise ValueError("Locked procedure changed")
    jobs = read(OUT/"train_prompts.json")
    path = OUT/"train_public.jsonl"
    prev = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if [x["query_id"] for x in prev] != [x["query_id"] for x in jobs[:len(prev)]]:
        raise ValueError("Food-R1 journal changed order")
    if len(prev)<len(jobs):
        model, proc, mx = load_public()
        with path.open("a", encoding="utf8") as f:
            for i,job in enumerate(jobs[len(prev):],len(prev)+1):
                result=predict_public(job,model,proc,mx,spec)
                f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
                if i%12==0 or i==1 or i==len(jobs):
                    print("Food-R1 training",i,"/",len(jobs),flush=True)
    write_new(OUT/"train_public_lock.json",{"journal":digest(path),"queries":len(jobs)})


def blend(learned, public, share):
    return learned if public is None else (1-share)*learned+share*public


def select():
    spec = read(OUT/"protocol.json")
    path = OUT/"train_public.jsonl"
    if digest(path)!=read(OUT/"train_public_lock.json")["journal"] or digest(OUT/"train_oof_targets.json")!=spec["targets"]:
        raise ValueError("Training references or predictions changed")
    targets=read(OUT/"train_oof_targets.json")
    answers={r["query_id"]:r["public_g"] for line in path.read_text().splitlines() if (r:=json.loads(line))}
    if set(answers)!=set(targets):
        raise ValueError("Missing Food-R1 training attempt")
    errors={}
    for share in SHARES:
        err=[abs(blend(r["local"],answers[q],share)-r["actual"]) for q,r in targets.items()]
        errors[share]=float(np.mean(err))
    best=min(errors,key=lambda w:(errors[w],-w))
    write_new(OUT/"selection.json",{"public_fraction":best,"train_portion_mae_g":errors,"valid_public":sum(x is not None for x in answers.values()),
              "queries":len(targets),"training_predictions_sha256":digest(path),"selection_criterion":"all named portions MAE in out-of-fold training scans"})
    print("Chosen Food-R1 fraction",best,"training errors",errors,flush=True)


def replay():
    choice=read(OUT/"selection.json")
    lp=LOCAL/"single_rgb_predictions.json"
    vp=VISION/"predictions.jsonl"
    if digest(lp)!=read(LOCAL/"single_rgb_lock.json")["predictions_sha256"] or digest(vp)!=read(VISION/"independent_score.json")["prediction_sha256"]:
        raise ValueError("Frozen single-photo predictions changed")
    source={r["query_id"]:r["grams"] for line in vp.read_text().splitlines() if (r:=json.loads(line))["role"]=="nutrition5k"}
    local=read(lp)
    if {r["query_id"] for r in local}!=source.keys():
        raise ValueError("Queries differ between models")
    jobs=[{"query_id":r["query_id"],"group":r["group"],"local":r["candidate"],"public":source[r["query_id"]],
           "ensemble":blend(r["candidate"],source[r["query_id"]],choice["public_fraction"])} for r in local]
    write_new(OUT/"predictions.json",jobs)
    write_new(OUT/"prediction_lock.json",{"sha256":digest(OUT/"predictions.json"),"selection":digest(OUT/"selection.json")})


def score():
    path=OUT/"predictions.json"
    if digest(path)!=read(OUT/"prediction_lock.json")["sha256"]:
        raise ValueError("Seal estimates before scoring")
    predicted=read(path)
    truth={r["query_id"]:r for r in read(LOCAL/"scored.json")}
    result={}
    for label,rank in (("top_three",None),("heaviest",1),("second",2),("third",3)):
        rows=[r for r in predicted if rank is None or truth[r["query_id"]]["rank"]==rank]
        if not all(r["public"] is not None for r in rows):
            raise ValueError("Historical Food-R1 coverage changed")
        clusters=sorted({r["group"] for r in rows})
        idx=np.random.default_rng(20261126).integers(len(clusters),size=(4000,len(clusters)))
        error=np.array([[abs(r[k]-truth[r["query_id"]]["grams"]) for k in ("ensemble","local","public")] for r in rows])
        sums=np.array([error[[r["group"]==c for r in rows]].sum(axis=0) for c in clusters])
        sizes=np.array([sum(r["group"]==c for r in rows) for c in clusters])
        boots=sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)[:,None]
        kcal=error*np.array([truth[r["query_id"]]["kcal_per_g"] for r in rows])[:,None]
        result[label]={"n":len(rows),"mae_g":dict(zip(("ensemble","local","public"),error.mean(axis=0))),
                    "grams_induced_kcal_mae":dict(zip(("ensemble","local","public"),kcal.mean(axis=0))),
                    "ensemble_minus_public_session_paired_95_g":np.quantile(boots[:,0]-boots[:,2],[.025,.975]).tolist()}
    write_new(OUT/"metrics.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    phases={"freeze":freeze,"generate":generate_training,"select":select,"replay":replay,"score":score}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=phases)
    phases[parser.parse_args().phase]()
