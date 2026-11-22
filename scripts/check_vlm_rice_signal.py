"""Fixed single-target rice prompt; test whether direct grams rank larger measured portions."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean, median
import time

from PIL import Image, ImageOps
from benchmark_direct_vlm_mass import IMAGE_SIZE, KNOWN_PROMPT, MAX_TOKENS, MODEL, OUT, RAW, ROOT, SEED, digest, dump, parse, rank, read, references

DEST = OUT / "rice_visual_signal"
SIDE = OUT / "nutrition5k_new_side"


def sample():
    photos, _, splits, groups, _ = references()
    selected = []
    for role in ("train","calibration","held_out"):
        by_meal = defaultdict(list)
        for i in splits[role]:
            if any(x["food_id"] == 0 for x in photos[i]["portions"]):
                by_meal[groups[i]].append(i)
        for meal, ids in by_meal.items():
            i = min(ids,key=lambda i:rank(i,"foodcal-open-rice-v1/"))
            selected.append({"role":role, "source":"dfood", "id":i, "group":meal, "cluster":photos[i]["patient_group"],
                             "path":str((RAW/(i+".png")).relative_to(ROOT)), "image_sha256":digest(RAW/(i+".png"))})
    for row in read(SIDE/"shared_rows.json"):
        if row["source_food"] == "white rice":
            selected.append({"role":"fresh_side","source":"nutrition5k","id":row["id"],"group":row["group"],
                             "cluster":row["group"],"path":row["path"],"image_sha256":row["image_sha256"]})
    return sorted(selected,key=lambda r:rank(r["source"]+"/"+r["id"]))


def lock():
    DEST.mkdir(parents=True,exist_ok=True)
    path = DEST/"protocol.json"
    plan = {"primary":digest(OUT/"protocol.json"),"fresh_source":digest(SIDE/"protocol.json"),
            "prompt":KNOWN_PROMPT.format(names=json.dumps(["米饭"],ensure_ascii=False)),
            "model":read(MODEL/"provenance.json")["revision"],"temperature":0,"seed":SEED,"max_tokens":MAX_TOKENS,
            "image_processor_size":IMAGE_SIZE,"conditions":["whole-photo RGB","same-size uniform RGB(128,128,128)"],
            "scope":"Secondary diagnostic. Only target-specific rice presence supplied. Same prompt on every photo, independent of actual amount, other foods and source. Fixed one rice-positive view per DFood meal (same hash as production rice audit), plus both new Nutrition5k singleton rice frames. Uniform frames reproduce missing visual information; cache one deterministic blank output per original dimensions.",
            "statistics":"Train median fit from DFood training meals only. Report calibration and held-out separately, no use for model tuning. Empirical portion discrimination compares all distinct-weight same-person, different-meal pairs: count correct, tied, reversed estimates, and within-person permutation-null mean absolute error (2000 fixed-seed shuffles). Conditions evaluated on common numeric support; blanks may abstain. Solely diagnostic, no deployment.",
            "sample":sample()}
    if path.exists() and read(path) != plan:
        raise ValueError("Rice diagnostic protocol changed")
    if not path.exists():
        dump(path,plan)
    return plan,digest(path)


def run():
    import mlx.core as mx
    from mlx_vlm import generate,load
    from mlx_vlm.prompt_utils import apply_chat_template
    plan,fingerprint=lock()
    model,processor=load(str(MODEL),local_files_only=True,trust_remote_code=False)
    processor.image_processor.size=IMAGE_SIZE.copy()
    prompt=apply_chat_template(processor,model.config,plan["prompt"],num_images=1)
    def question(rgb):
        mx.random.seed(SEED)
        result=generate(model,processor,prompt,image=[rgb],temperature=0.,max_tokens=MAX_TOKENS,verbose=False)
        parsed=parse(result.text)
        matches=[f["grams"] for f in parsed["items"] if f["name"]=="米饭"]
        return {"raw":result.text,"grams":matches[0] if len(matches)==1 else None}
    cache={}
    journal=DEST/"predictions.jsonl"
    prior=[json.loads(s)for s in journal.read_text().splitlines()] if journal.exists() else []
    for prediction, r in zip(prior,plan["sample"]):
        if prediction["id"]!=r["id"] or prediction["protocol_sha256"]!=fingerprint:
            raise ValueError("Rice prediction journal mismatch")
        cache[tuple(prediction["dimensions"])]=prediction["no_image"]
    with journal.open("a") as out:
        for n,r in enumerate(plan["sample"][len(prior):],len(prior)+1):
            p=ROOT/r["path"]
            if digest(p)!=r["image_sha256"]:
                raise ValueError("Changed source")
            with Image.open(p) as img:
                rgb=ImageOps.exif_transpose(img).convert("RGB")
            visual=question(rgb)
            if rgb.size not in cache:
                cache[rgb.size]=question(Image.new("RGB",rgb.size,(128,128,128)))
            pred={"protocol_sha256":fingerprint,"id":r["id"],"source":r["source"],
                  "dimensions":rgb.size,"image":visual,"no_image":cache[rgb.size]}
            out.write(json.dumps(pred,ensure_ascii=False)+"\n")
            out.flush()
            if n%20==0 or n==len(plan["sample"]):
                print(n,"/",len(plan["sample"]),flush=True)


def comparison(rows):
    pairs=Counter()
    groups=defaultdict(list)
    for r in rows:
        groups[r["cluster"]].append(r)
    for within in groups.values():
        for a,b in combinations(within,2):
            delta=(a["estimated"]-b["estimated"])*(a["actual"]-b["actual"])
            if a["actual"]!=b["actual"]:
                pairs["ordered" if delta>0 else "reversed" if delta<0 else "tied"]+=1
    mae=mean(abs(r["estimated"]-r["actual"]) for r in rows)
    rng=random.Random(SEED)
    null=[]
    for _ in range(2000):
        total=0
        for within in groups.values():
            shuffled=[r["estimated"] for r in within]
            rng.shuffle(shuffled)
            total+=sum(abs(v-r["actual"]) for v,r in zip(shuffled,within))
        null.append(total/len(rows))
    return {"paired_weights":len(rows),"paired_independent_clusters":len(groups),"mae_grams":mae,
            "same_cluster_distinct_weight_pairs":dict(pairs),
            "concordance_ties_half":(pairs["ordered"]+.5*pairs["tied"])/sum(pairs.values()) if sum(pairs.values()) else None,
            "within_cluster_permutation_mean_mae_grams":mean(null),
            "permutation_one_sided_p_mae_no_worse_than_observed":(1+sum(n<=mae for n in null))/(len(null)+1) if sum(pairs.values()) else None}


def plate_views():
    """Parallel readout with FoodLMM's exact ellipse crop; peripheral scale display removed."""
    import mlx.core as mx
    from mlx_vlm import generate,load
    from mlx_vlm.prompt_utils import apply_chat_template
    from evaluate_foodlmm_mass import reference_image
    from hashlib import sha256
    plan,original_hash=lock()
    foodlmm_file=OUT.parent/"foodlmm/protocol.json"
    cohort=[r for r in read(foodlmm_file)["samples"] if r["dataset"]=="dfood"]
    protocol={"single_target_protocol":original_hash,"foodlmm_protocol":digest(foodlmm_file),
              "same_prompt":plan["prompt"],"view":"Use evaluate_foodlmm_mass.reference_image(original,'plate',row) with the frozen plate ellipse. Same preprocessing/token budget and numeric parser as the whole-frame diagnostic; store the cropped RGB pixel checksum.",
              "sample":[r["id"] for r in cohort]}
    dest=DEST/"plate_protocol.json"
    if dest.exists() and read(dest)!=protocol:
        raise ValueError("Changed plate-view input")
    dump(dest,protocol)
    model,processor=load(str(MODEL),local_files_only=True,trust_remote_code=False)
    processor.image_processor.size=IMAGE_SIZE.copy()
    prompt=apply_chat_template(processor,model.config,plan["prompt"],num_images=1)
    path=DEST/"plate_readouts.jsonl"
    done=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in done]!=protocol["sample"][:len(done)]:
        raise ValueError("Plate journal disagrees with the fixed case order")
    with path.open("a") as stream:
        for n,r in enumerate(cohort[len(done):],len(done)+1):
            source=ROOT/r["path"]
            if digest(source)!=r["sha256"]:
                raise ValueError("Original image changed")
            with Image.open(source) as img:
                plate=reference_image(ImageOps.exif_transpose(img).convert("RGB"),"plate",r)
            row={"id":r["id"],"role":r["partition"],"group":r["group"],"photo_sha256":r["sha256"],
                 "located":plate is not None,"grams":None}
            if plate is not None:
                row["crop_rgb_sha256"]=sha256(plate.tobytes()).hexdigest()
                row["dimensions"]=list(plate.size)
                mx.random.seed(SEED)
                out=generate(model,processor,prompt,image=[plate],temperature=0.,max_tokens=MAX_TOKENS,verbose=False)
                row["raw"]=out.text
                estimates=[i["grams"] for i in parse(out.text)["items"] if i["name"]=="米饭"]
                row["grams"]=estimates[0] if len(estimates)==1 else None
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
            stream.flush()
            if n%20==0 or n==len(cohort):
                print(n,"/",len(cohort),flush=True)
    original={r["id"]:r for r in read(DEST/"observations.json") if r["source"]=="dfood"}
    journal=[json.loads(s) for s in path.read_text().splitlines()]
    result={}
    for role in ("calibration","held_out"):
        samples=[r for r in journal if r["role"]==role]
        pairs=[(r["grams"],original[r["id"]]) for r in samples if r["grams"] is not None and original[r["id"]]["estimated"] is not None]
        result[role]={"planned":len(samples),"located":sum(r["located"] for r in samples),"pairs":len(pairs),
                      "original_mae_grams":mean(abs(o["estimated"]-o["actual"]) for _,o in pairs) if pairs else None,
                      "plate_mae_grams":mean(abs(g-o["actual"])for g,o in pairs) if pairs else None,
                      "plate_value_counts":dict(Counter(g for g,_ in pairs))}
    dump(DEST/"plate_metrics.json",{"plate_protocol":digest(dest),"journal":digest(path),"results":result})


def score():
    plan,fingerprint=lock()
    photos,*_=references()
    external={r["id"]:r for r in read(SIDE/"shared_rows.json")}
    rows=[]
    for r, pred in zip(plan["sample"],[json.loads(s)for s in (DEST/"predictions.jsonl").read_text().splitlines()],strict=True):
        if r["id"]!=pred["id"] or pred["protocol_sha256"]!=fingerprint:
            raise ValueError("Rice observations differ from protocol")
        actual=sum(p["grams"] for p in photos[r["id"]]["portions"] if p["food_id"]==0) if r["source"]=="dfood" else external[r["id"]]["actual_grams"]
        rows.append({**r,"actual":actual,"estimated":pred["image"]["grams"],"no_image":pred["no_image"]["grams"]})
    train_median=median(r["actual"] for r in rows if r["role"]=="train")
    results={}
    for role in ("train","calibration","held_out","fresh_side"):
        population=[r for r in rows if r["role"]==role]
        paired=[r for r in population if r["estimated"] is not None]
        blank=[r for r in population if r["no_image"] is not None]
        both=[r for r in paired if r["no_image"] is not None]
        med=train_median if role!="fresh_side" else external[population[0]["id"]]["class_median_grams"]
        results[role]={"photos":len(population),"numeric":len(paired),"blank_numeric":len(blank),
                       "observed_grams_range":[min(r["actual"]for r in population),max(r["actual"]for r in population)],
                       "output_value_counts":dict(Counter(r["estimated"]for r in paired)),
                       "train_median_grams":med,"same_pair_median_mae":mean(abs(med-r["actual"])for r in paired) if paired else None,
                       "blank_mae_on_its_numeric_rows":mean(abs(r["no_image"]-r["actual"])for r in blank) if blank else None,
                       "paired_image_blank_n":len(both),"paired_image_mae":mean(abs(r["estimated"]-r["actual"])for r in both) if both else None,
                       "paired_blank_mae":mean(abs(r["no_image"]-r["actual"])for r in both) if both else None,
                       "image":comparison(paired) if paired else None}
    dump(DEST/"observations.json",rows)
    dump(DEST/"metrics.json",{"protocol_sha256":fingerprint,"predictions_sha256":digest(DEST/"predictions.jsonl"),"results":results})
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("plan","predict","score","plate"))
    args=cli.parse_args()
    if args.stage=="plan":
        plan,_=lock()
        print("Locked",len(plan["sample"]),"separate physical meals.")
    elif args.stage=="predict":
        run()
    elif args.stage=="plate":
        plate_views()
    else:
        score()
