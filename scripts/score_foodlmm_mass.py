"""Independent scoring of FoodLMM mass readouts and free transcripts against the frozen photo cohorts."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/direct_mass_models_v1/foodlmm"
VLM = RUN.parent / "vlm"
DFOOD = ROOT / "data/processed/chinese_portions_v2/photos.json"
GROUPS = ROOT / "data/processed/chinese_plate_meals_v1/meals.json"
SPLITS = ROOT / "runs/chinese_portion_study_v1/menu/splits.json"
MENU = ROOT / "data/chinese_portion_menu.json"
ECUST = ROOT / "data/processed/ecustfd_portion_mass_v1/manifest.csv"
RICE_AUDIT = ROOT / "runs/open_rice_weighed_v1/predictions.jsonl"
RICE_VLM = VLM / "rice_visual_signal/observations.json"
SIDE = VLM / "nutrition5k_new_side"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def journal(path, partial=False):
    if not path.exists() and partial:
        return []
    text = path.read_bytes()
    if partial and text and not text.endswith(b"\n"):
        text = text.rsplit(b"\n", 1)[0] if b"\n" in text else b""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 < value <= 5000


def key(row):
    return row["dataset"], row["id"], row["target"], row["view"]


def measured():
    # Derive the rice prior from independent training meals, pooling repeated measured
    # views within the same meal before taking the training median.
    photos = {r["id"]: r for r in read(DFOOD)}
    groups = read(GROUPS)
    split = read(SPLITS)
    rice = {i: sum(p["grams"] for p in r["portions"] if p["food_id"] == 0) for i,r in photos.items()}
    train_meals = defaultdict(list)
    train_people = {photos[i]["patient_group"] for i in split["train"]}
    for i in split["train"]:
        if rice[i] > 0:
            train_meals[groups[i]].append(rice[i])
    rice_prior = median(median(v) for v in train_meals.values())
    rice_log = {r["image"]:r for r in journal(RICE_AUDIT)}
    single = {r["id"]:r for r in read(RICE_VLM) if r["source"] == "dfood"}
    prior_pairs = {(r["source"],r["id"],r["dish"]):r for r in read(VLM/"paired_dishes.json") if r["arm"] == "given_names"}
    names = read(VLM/"protocol.json")["ecust_names"]
    with ECUST.open(newline="") as f:
        records = list(csv.DictReader(f))
    test_groups = {r["physical_group_id"] for r in records if r["split"]=="test"}
    by_image = defaultdict(float)
    by_group = defaultdict(list)
    for r in records:
        image = Path(r["image_path"]).name
        by_image[r["split"], r["physical_group_id"], image, names[r["class_name"]]] += float(r["measured_grams"])
    ecust_test = {}
    for (role, group, image, name), grams in by_image.items():
        if role == "train":
            if group in test_groups:
                raise ValueError("ECUST physical-group leak")
            by_group[group,name].append(grams)
        elif role == "test":
            ecust_test[image,name] = group,grams
    by_name = defaultdict(list)
    for (_,name), values in by_group.items():
        by_name[name].append(median(values))
    global_ecust = median(v for values in by_name.values() for v in values)
    ecust_prior = {name:median(v) for name,v in by_name.items()}
    side_rows = {r["id"]:r for r in read(SIDE/"shared_rows.json")}
    side_qwen = {(r["id"],r["dish"]):r for r in read(SIDE/"paired_dishes.json") if r["arm"]=="given_names"}
    def join(r):
        dataset,i,n = r["dataset"],r["id"],r["known_dish"]
        other = None
        if dataset == "dfood":
            ref = rice_log[i]
            if (i not in split[r["partition"]] or r["group"] in train_people or groups[i] in train_meals
                    or r["group"] != photos[i]["patient_group"] or r["meal"] != groups[i]
                    or r["sha256"] != ref["image_sha256"] or r["target"] != "rice" or ref["rice_grams"] != rice[i]):
                raise ValueError("Conflicting DFood target/split")
            truth,prior = rice[i],rice_prior
            same = single[i]
            if same["actual"] != truth or same["group"]!=r["meal"]:
                raise ValueError("Qwen rice comparison targets differ")
            qwen = same["estimated"]
            hints = ref["matched_rice_grams"]
            other = hints[0] if len(hints)==1 else None
        elif dataset == "ecust":
            group,truth = ecust_test[i,n]
            prior = ecust_prior.get(n,global_ecust)
            pair = prior_pairs["ecust",i,n]
            if group != r["group"] or truth != pair["actual"] or prior != pair["class_median"]:
                raise ValueError("ECUST source, group or training median mismatch")
            qwen=pair["predicted"]
        elif dataset == "nutrition5k_side":
            ref = side_rows[i]
            pair = side_qwen[i,n]
            truth,prior = ref["actual_grams"],ref["class_median_grams"]
            if (r["group"]!=ref["group"] or r["sha256"]!=ref["image_sha256"] or r["target"]!=ref["source_food"]
                    or truth!=pair["actual"] or prior!=pair["class_median"]):
                raise ValueError("Side-frame target or training median mismatch")
            qwen=pair["predicted"]
        else:
            raise ValueError("Unrecognised cohort")
        return {**r,"actual":truth,"class_median":prior,"qwen_given_names":qwen,"production_rice_hint":other}
    return join, {"rice_median_grams":rice_prior,"training_rice_meals":len(train_meals),
                  "training_rice_participants":len({photos[i]["patient_group"] for i in split["train"] if rice[i]>0}),
                  "ecust_train_physical_groups":len({g for g,n in by_group}),
                  "ecust_train_class_medians":ecust_prior,
                  "nutrition5k_side_manifest_sha256":digest(SIDE/"shared_rows.json")}


def plan():
    main = read(RUN/"protocol.json")
    side = read(RUN/"side_protocol.json")
    if side["cohort_sha256"] != digest(SIDE/"shared_rows.json"):
        raise ValueError("FoodLMM external cohort mismatch")
    join,priors = measured()
    rows = []
    paths = {}
    for r in main["samples"] + side["sample"]:
        previous = paths.get(r["path"])
        if previous is None:
            paths[r["path"]] = digest(ROOT/r["path"])
        if paths[r["path"]] != r["sha256"]:
            raise ValueError("Changed RGB bytes")
        sample = join(r)
        for view in (("original","plate") if r["dataset"] == "dfood" else ("original",)):
            rows.append({**sample,"view":view})
    if len(set(map(key,rows))) != len(rows):
        raise ValueError("Duplicate ground-truth join keys")
    details = {"model_sha":main["revision"],"main_protocol_sha256":digest(RUN/"protocol.json"),
               "side_protocol_sha256":digest(RUN/"side_protocol.json"),
               "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in
                (DFOOD,GROUPS,SPLITS,ECUST,RICE_AUDIT,RICE_VLM,VLM/"paired_dishes.json",SIDE/"shared_rows.json",SIDE/"paired_dishes.json")},
               "numeric_rule":"Finite source-head estimate > 0 and <= 5000 grams; record invalid outputs and all protocol denominators.",
               "marker_rule":"Teacher-forcing the named answer prefix always exposes a head activation. Score that conditioned arm separately from cases in which the model itself prefers a [MASSn] token immediately after that supplied prefix. Neither arm performs end-to-end dish recognition.",
               "aggregation":"MAE and P90 in grams on valid paired rows. Group-balanced MAE gives each participant, physical portion group, or fresh capture session equal weight. P90 is the linearly interpolated empirical quantile at (n-1)*0.9. Medians use source training only. Qwen uses one fixed rice name for DFood; its ECUST/side prompts supply all true food names on the plate.",
               "priors":priors,"rows":rows}
    path = RUN/"scoring_protocol.json"
    if path.exists() and read(path) != details:
        raise ValueError("Locked scoring inputs changed")
    if not path.exists():
        write(path,details)
    return rows


def statistics(rows,field):
    if not rows:
        return None
    groups = defaultdict(list)
    error = []
    for r in rows:
        signed = r[field] - r["actual"]
        error.append(signed)
        groups[r["group"]].append(abs(signed))
    ae = sorted(abs(e) for e in error)
    pos = .9*(len(ae)-1)
    lo = int(pos)
    p90 = ae[lo] + (pos-lo)*(ae[min(lo+1,len(ae)-1)]-ae[lo])
    return {"n":len(rows), "groups":len(groups), "mae_grams":mean(ae),
            "group_balanced_mae_grams":mean(mean(v) for v in groups.values()), "p90_abs_error_grams":p90,
            "actual_mean_grams":mean(r["actual"] for r in rows), "predicted_mean_grams":mean(r[field] for r in rows),
            "signed_bias_grams":mean(error)}


def summaries(rows):
    complete = [r for r in rows if r["in_journal"]]
    valid = [r for r in complete if numeric(r["grams"])]
    preferred = [r for r in valid if r["marker_would_be_generated"]]
    paired = {}
    for name in ("qwen_same_view","production_rice_hint"):
        intersect = [r for r in valid if numeric(r[name])]
        paired[name] = {"n":len(intersect),"available_on_planned":sum(numeric(r[name]) for r in rows),
                        "foodlmm":statistics(intersect,"grams"),"comparator":statistics(intersect,name),
                        "class_median":statistics(intersect,"class_median")}
    return {"planned":len(rows),"completed":len(complete),"valid_grams":len(valid),"valid_coverage_of_plan":len(valid)/len(rows),
            "pending":len(rows)-len(complete),"invalid_completed_grams":len(complete)-len(valid),
            "preferred_any_marker":sum(r["marker_would_be_generated"] for r in complete),
            "preferred_first_marker":sum(r["next_token"]=="[MASS1]" for r in complete),
            "valid_and_marker_coverage":len(preferred)/len(rows), "teacher_forced":statistics(valid,"grams"),
            "same_row_class_median":statistics(valid,"class_median"),"all_row_class_median":statistics(rows,"class_median"),
            "valid_and_marker_preferred":statistics(preferred,"grams"),
            "marker_preferred_same_row_class_median":statistics(preferred,"class_median"),"intersections":paired}


def english_normalized(s):
    return " ".join(re.findall(r"[a-z0-9]+",s.lower()))


RICE_NAME = r"(?:\b(?:(?:white|plain|steamed|cooked)\s+)*rice\b|白米饭|米饭)"
MARKER = re.compile(r"\[MASS(\d+)\]")
RICE_TO_MARKER = re.compile(RICE_NAME + r"\s*(?:\(\s*)?(?:(?:approximately|about|weighs|weighing|weighs about|weight|mass)\s*)?[:=\-]?\s*$",re.I)


def free_report(expected,partial):
    IDs = sorted({r["id"] for r in expected if r["dataset"]=="dfood" and r["partition"]=="held_out"},
                 key=lambda i:hashlib.sha256(i.encode()).hexdigest())[:8]
    p = RUN/"free_generation.json"
    free = read(p) if p.exists() else []
    if [r["id"] for r in free] != IDs[:len(free)] or not partial and len(free)!=len(IDs):
        raise ValueError("Free transcripts do not match the fixed 8 held-out photos")
    annotations={r["id"]:r for r in read(DFOOD)}
    menu={f["id"]:f for f in read(MENU)["foods"]}
    photos=[]
    for r in free:
        text=r["text"]
        normalized=" "+english_normalized(text)+" "
        foods={s["food_id"]:menu[s["food_id"]] for s in annotations[r["id"]]["portions"]}
        direct=[f["name"] for f in foods.values() if " "+english_normalized(f["name_en"])+" " in normalized]
        tokens=list(MARKER.finditer(text))
        reported=r["mass_tokens"]
        aligned=[m.group(0) for m in tokens] == [p["marker"] for p in reported]
        rice_grams=[]
        markers=[]
        previous_end=0
        for i,pred in enumerate(reported):
            if not aligned:
                # Literal marker text can be spelt using normal subword tokens.
                # Only a logged special token drives the food mass head.
                markers.append({**pred,"immediate_context":None,"explicit_rice_before_marker":False})
                continue
            match=tokens[i]
            preceding=text[previous_end:match.start()].rsplit("\n",1)[-1][-140:]
            rice=bool(RICE_TO_MARKER.search(preceding)) and not bool(re.search(r"(?:fried|brown|wild|mixed|sticky|black|sushi)\s+rice\b",preceding,re.I))
            if rice and numeric(pred["grams"]):
                rice_grams.append(pred["grams"])
            markers.append({**pred,"immediate_context":preceding,"explicit_rice_before_marker":rice})
            previous_end=match.end()
        photos.append({"id":r["id"],"expected_dishes":[f["name"] for f in foods.values()],
                       "expected_english":[f["name_en"] for f in foods.values()],"canonical_english_mentions":direct,
                       "rice_word_mentioned":bool(re.search(RICE_NAME,text,re.I)),
                       "any_mass_marker":bool(markers),"any_valid_grams":any(numeric(m["grams"]) for m in markers),
                       "explicit_rice_marker_valid_grams":rice_grams,"text_and_special_markers_align":aligned,
                       "textual_marker_strings":[m.group() for m in tokens],"markers":markers,"transcript":text})
    return {"planned":len(IDs),"completed":len(photos),"pending":len(IDs)-len(photos),
            "with_any_mass_marker":sum(r["any_mass_marker"] for r in photos),
            "with_any_valid_marker_grams":sum(r["any_valid_grams"] for r in photos),
            "rice_word_mentioned":sum(r["rice_word_mentioned"] for r in photos),
            "automatic_immediate_phrase_matches":sum(bool(r["explicit_rice_marker_valid_grams"]) for r in photos),
            "criteria":"Exact normalized upstream English dish mentions and literal rice-word mentions are descriptive. Rice gram association requires an immediate rice-name / optional weight cue immediately before a generated mass marker. Preserve every context/raw transcript to inspect ambiguous answers. All 8 include weighed plain rice.",
            "photos":photos}


def score(partial):
    expected=plan()
    predfile=RUN/"predictions.jsonl"
    predicted=journal(predfile,partial)
    lookup={key(r):r for r in predicted}
    if len(lookup)!=len(predicted) or set(lookup)-set(map(key,expected)):
        raise ValueError("Foreign or duplicate prediction records")
    if not partial and len(lookup)!=len(expected):
        raise ValueError("Missing prediction records")
    qwen_plate_file=VLM/"rice_visual_signal/plate_readouts.jsonl"
    qwen_plate={r["id"]:r for r in journal(qwen_plate_file,partial=True)}
    rows=[]
    by_role=defaultdict(list)
    for reference in expected:
        p=lookup.get(key(reference))
        if p:
            marker=p["next_token"]
            if p["marker_would_be_generated"] != bool(re.fullmatch(r"\[MASS(?:[1-9]|1[0-9]|20)\]",marker)):
                raise ValueError("Marker flag mismatch")
        r={**reference,"in_journal":p is not None,"grams":p["grams"] if p else None,
           "next_token":p["next_token"] if p else None,"marker_would_be_generated":p["marker_would_be_generated"] if p else False}
        if r["view"]=="plate":
            same=qwen_plate.get(r["id"])
            if same and (same["photo_sha256"] != r["sha256"] or same["group"] != r["group"] or same["role"] != r["partition"]):
                raise ValueError("Mismatched crop readout")
            r["qwen_same_view"]=same["grams"] if same else None
        else:
            r["qwen_same_view"]=r["qwen_given_names"]
        rows.append(r)
        by_role[r["dataset"],r["partition"],r["view"]].append(r)
    cohorts={}
    for (source,role,view),samples in sorted(by_role.items()):
        cohorts.setdefault(source,{}).setdefault(role,{})[view]=summaries(samples)
    free=free_report(expected,partial)
    review_file=RUN/"free_review.json"
    if review_file.exists() and free["completed"]==free["planned"]:
        reviewed=read(review_file)
        if reviewed["source_free_generation_sha256"]!=digest(RUN/"free_generation.json"):
            raise ValueError("Passage review belongs to an older free-generation transcript")
        free["passage_review"]={k:reviewed[k] for k in ("explicit_plain_white_with_marker","other_rice_food_only",
            "duplicate_plain_white_readouts","unique_plain_white_readouts","unique_without_other_named_rice",
            "unique_plain_white_mae_grams","all_eight_truncated_at_limit")}
        free["passage_review_sha256"]=digest(review_file)
    result={"complete":len(lookup)==len(expected) and free["completed"]==free["planned"],
            "scoring_protocol_sha256":digest(RUN/"scoring_protocol.json"),"prediction_rows":len(predicted),"expected_rows":len(expected),
            "prediction_journal_sha256":digest(predfile) if predfile.exists() else None,
            "qwen_same_plate_journal_sha256":digest(qwen_plate_file) if qwen_plate_file.exists() else None,"cohorts":cohorts,
            "free_generation":free,"interpretation":"FoodLMM uses supplied true dish names and a teacher-forced regression marker. Original and plate are separate observations of the same meal; do not pool across views. Nutrition5k is one upstream training source of FoodLMM; the newly retrieved scans are disjoint from this project's prior local sessions, upstream per-scan training membership is unknown."}
    if result["complete"]:
        write(RUN/"paired_foodlmm.json",rows)
        write(RUN/"metrics.json",result)
    else:
        write(RUN/"scoring_progress.json",result)
    print("FoodLMM",len(predicted),"/",len(expected),"readouts;",free["completed"],"/",free["planned"],"free transcripts",flush=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",action="store_true")
    cli.add_argument("--partial",action="store_true")
    opts=cli.parse_args()
    if opts.plan:
        print("Locked",len(plan()),"held-out/cross-source readouts.")
    else:
        score(opts.partial)
