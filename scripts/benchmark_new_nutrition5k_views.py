"""New official Nutrition5k side-camera scans with one measured food and previously unseen sessions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
from statistics import median

from benchmark_direct_vlm_mass import OUT, ROOT, digest, dump, normalize_name, predict, rank, read
from prepare_nutrition5k_mass import PREFIX, capture_groups, download_object, list_objects, verify_object
from score_direct_vlm_mass import group_medians, report

FRESH = OUT / "nutrition5k_new_side"
RAW = ROOT / "data/raw/nutrition5k"
SIDE = ROOT / "data/raw/nutrition5k_side_single_food_v1"
MANIFEST = ROOT / "data/processed/nutrition5k_mass_v1/manifest.csv"
SPLITS = RAW / "dish_ids/splits"
TABLES = [RAW / "metadata" / ("dish_metadata_" + cafe + ".csv") for cafe in ("cafe1", "cafe2")]
NAMES = {"apple": "苹果", "asparagus": "芦笋", "avocado": "牛油果", "bacon": "培根", "banana": "香蕉", "beef": "牛肉",
         "bell peppers": "甜椒", "berries": "浆果", "broccoli": "西兰花", "brussels sprouts": "抱子甘蓝",
         "cantaloupe": "哈密瓜", "carrot": "胡萝卜", "cauliflower": "花菜", "cheese": "奶酪", "chicken": "鸡肉",
         "chilaquiles": "墨西哥酱汁玉米片", "corn": "玉米", "cucumbers": "黄瓜", "egg whites": "蛋白", "ham": "火腿",
         "kiwi": "猕猴桃", "lemon": "柠檬", "mixed greens": "混合绿叶菜", "mushroom": "蘑菇", "nuts": "坚果",
         "oatmeal": "燕麦粥", "olives": "橄榄", "orange": "橙子", "pineapple": "菠萝", "potato chips": "薯片",
         "potatoes": "土豆", "sausage": "香肠", "scrambled eggs": "炒鸡蛋", "shrimp": "虾", "tofu": "豆腐",
         "tomatoes": "番茄", "tortilla": "墨西哥薄饼", "white rice": "米饭"}


def tables():
    scans = {}
    index = {o["name"]:o for o in read(RAW / "source_inventory.json")["objects"]}
    for p in TABLES + [SPLITS / "rgb_test_ids.txt", SPLITS / "rgb_train_ids.txt"]:
        if not verify_object(p, index[PREFIX + p.relative_to(RAW).as_posix()]):
            raise ValueError("Upstream checksum mismatch: " + str(p))
    for p in TABLES:
        with p.open(newline="") as f:
            for row in csv.reader(f):
                dish = row[0].strip()
                if dish in scans and scans[dish] != row:
                    raise ValueError("Conflicting source scan: " + dish)
                scans[dish] = row
    return scans


def single_food(row):
    if len(row) < 13 or (len(row) - 6) % 7 or len({s.strip() for s in row[6::7]}) != 1:
        return None
    names = {s.strip().lower() for s in row[7::7]}
    mass = float(row[2])
    subtotal = sum(float(s.strip()) for s in row[8::7])
    if len(names) != 1 or not math.isfinite(mass) or not math.isfinite(subtotal) or not 0 < mass <= 5000:
        return None
    if abs(subtotal - mass) > max(1, .02 * mass):
        return None
    name, = names
    return name, mass, subtotal


def sample_and_baselines():
    scans = tables()
    groups = capture_groups(scans)
    with MANIFEST.open(newline="") as f:
        local = list(csv.DictReader(f))
    local_sessions = {groups[r["dish_id"]] for r in local}
    official_test = set((SPLITS / "rgb_test_ids.txt").read_text().split())
    official_train = set((SPLITS / "rgb_train_ids.txt").read_text().split())
    if official_train & official_test:
        raise ValueError("Official RGB splits overlap")
    samples = defaultdict(lambda:defaultdict(list))
    session_test = [i for i in sorted(official_test) if i in scans and groups[i] not in local_sessions]
    for i in session_test:
        single = single_food(scans[i])
        if single:
            name = single[0]
            samples[groups[i]][name].append(i)
    selected = []
    for session, foods in sorted(samples.items()):
        # Up to two different food names in a session, giving plain rice first priority.
        choices = sorted(foods, key=lambda n:(n != "white rice",rank(session+"/"+n)))
        for name in choices[:2]:
            i = min(foods[name], key=rank)
            selected.append({"id": i, "group": session, "source_food": name, "name_zh": NAMES[name],
                             "expected_video": PREFIX + "imagery/side_angles/" + i + "/camera_A.h264"})
    train = []
    for r in local:
        i = r["dish_id"]
        if r["split"] == "train" and i in official_train and (s := single_food(scans[i])):
            n = NAMES.get(s[0],s[0])
            train.append((groups[i], normalize_name(n), s[1]))
    seen = {r["group"] for r in selected}
    if not train or seen & {g for g,_,_ in train} or seen & local_sessions:
        raise ValueError("Missing or nonisolated training baseline")
    stats = {"official_rgb_test_scans_without_any_prior_local_overhead_session": len(session_test),
             "eligible_single_food_scans": sum(len(v) for foods in samples.values() for v in foods.values()),
             "eligible_sessions": len(samples), "selected": len(selected), "selection": selected,
             "baseline_train_observations": len(train), "baseline_train_sessions": len({g for g,_,_ in train}),
             "source_sha256": {str(p.relative_to(ROOT)):digest(p) for p in [MANIFEST,*TABLES,SPLITS/"rgb_train_ids.txt",SPLITS/"rgb_test_ids.txt"]}}
    return scans, stats, group_medians(train)


def prepare():
    import cv2
    import numpy as np
    from PIL import Image
    FRESH.mkdir(parents=True, exist_ok=True)
    SIDE.mkdir(parents=True, exist_ok=True)
    frames = FRESH / "frames"
    frames.mkdir(exist_ok=True)
    scans, selection, (classes, global_median) = sample_and_baselines()
    select_file = FRESH / "selection.json"
    if select_file.exists() and read(select_file) != selection:
        raise ValueError("Frozen side-view sample changed")
    if not select_file.exists():
        dump(select_file,selection)
    def fetch(r):
        name = r["expected_video"]
        folder = list_objects(name.rsplit("/", 1)[0] + "/")
        matches = [o for o in folder if o["name"] == name]
        if not matches and folder:
            return {"id":r["id"], "unavailable":"official_camera_A_absent",
                    "official_camera_files":[o["name"] for o in folder]}
        obj, = matches
        video = download_object(obj, SIDE)
        cap = cv2.VideoCapture(str(video))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None or frame.dtype != np.uint8 or frame.ndim != 3:
            raise ValueError("First video frame not decodable: " + name)
        jpg = frames / (r["id"] + ".png")
        # Encode losslessly without any source metadata or filename visible to inference.
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(jpg)
        measured = single_food(scans[r["id"]])
        return {**r, "source": "nutrition5k_side", "cluster": r["group"], "names": [r["name_zh"]],
                "path": str(jpg.relative_to(ROOT)), "image_sha256": digest(jpg), "width": frame.shape[1], "height": frame.shape[0],
                "actual_grams": measured[1], "ingredient_grams": measured[2],
                "class_median_grams": classes.get(normalize_name(r["name_zh"]), global_median),
                "training_class_seen": normalize_name(r["name_zh"]) in classes, "global_median_grams": global_median,
                "video_object": obj, "video_path": str(video.relative_to(ROOT)), "video_sha256": digest(video)}
    def safe_fetch(r):
        try:
            item = fetch(r)
            print("Verified side frame" if "path" in item else "Missing official camera A",r["id"],flush=True)
            return item
        except (OSError, ValueError, RuntimeError) as error:
            print("Unavailable",r["id"],type(error).__name__,str(error)[:180],flush=True)
            return {"id":r["id"],"unavailable":type(error).__name__}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = list(pool.map(safe_fetch,selection["selection"]))
    available = [r for r in fetched if "path" in r]
    unavailable = [r for r in fetched if "path" not in r]
    dump(FRESH/"download_status.json",{"unavailable":unavailable,"verified":len(available)})
    if any(r["unavailable"] != "official_camera_A_absent" for r in unavailable) or not available:
        raise ValueError("Transient source failure; retry the unchanged sample")
    if len({r["image_sha256"] for r in available}) != len(available):
        raise ValueError("Duplicate first-frame bytes")
    if (FRESH/"shared_rows.json").exists() and read(FRESH/"shared_rows.json") != available:
        raise ValueError("Frozen side-view image or metadata changed")
    dump(FRESH/"shared_rows.json", available)
    primary = read(OUT/"protocol.json")
    plan = {k:primary[k] for k in ("method","units","model","open_prompt","given_names_template","max_tokens",
                "image_processor_size","temperature","seed","name_aliases","schema")}
    plan.update({"primary_protocol_sha256": digest(OUT/"protocol.json"),"selection_sha256":digest(select_file),
                 "shared_rows_sha256":digest(FRESH/"shared_rows.json"),"source":"https://github.com/google-research-datasets/Nutrition5k",
                 "available_camera_A":len(available), "planned_scans":len(fetched), "source_unavailable":unavailable,
                 "license":"CC BY 4.0", "selection": "Previously unused official RGB test scans. Compute capture sessions from all source timestamps (one-hour maximum contiguous gap). Exclude all sessions containing any overhead photo in this project's prior Nutrition5k manifest, including all training, validation and test photos. Require one distinct source ingredient and ingredient subtotal within max(1 g, 2%) of the scale-recorded total. Per eligible session choose <=2 distinct ingredients by fixed hash, preferring white rice, then one hash-ranked scan/ingredient. Target is total measured food mass in this single-food scan.",
                 "caveat":"Some official RGB train video IDs may share these broad sessions. Never used to fit our baselines or local models. All training medians use earlier local official-train singleton overhead scans in disjoint capture sessions; no side-camera train images. One camera-A first decoded RGB frame per scan, without scale readings or depth metadata. Generic model pretraining membership unknown.",
                 "opencv":cv2.__version__, "training_medians":classes, "global_train_median":global_median,
                 "sample":[{k:r[k] for k in ("source","id","group","cluster","path","image_sha256","names")} for r in available]})
    if (FRESH/"protocol.json").exists() and read(FRESH/"protocol.json") != plan:
        raise ValueError("Changed source or input protocol")
    dump(FRESH/"protocol.json",plan)
    print("Locked", len(available),"new camera-A frames over",len({r["group"] for r in available}),"unseen sessions",flush=True)


def score():
    scans, _, priors = sample_and_baselines()
    available = read(FRESH/"shared_rows.json")
    truth = {r["id"]: {normalize_name(r["name_zh"]): single_food(scans[r["id"]])[1]} for r in available}
    result = report(FRESH,{"nutrition5k_side":truth},{"nutrition5k_side":priors})
    for arm,s in result["sources"]["nutrition5k_side"].items():
        print(arm,s["matched_weight_count"],s["measured_dishes"],s["vlm_paired"],s["class_median_same_pairs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","predict","score"))
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "predict":
        predict(lambda:(read(FRESH/"protocol.json"),digest(FRESH/"protocol.json")), FRESH)
    else:
        score()
