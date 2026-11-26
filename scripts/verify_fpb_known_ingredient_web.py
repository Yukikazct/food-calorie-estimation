"""Independently check the external scale table, training baselines and raw-image model predictions."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import io
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch
from transformers import AutoModel

from prepare_fpb_known_ingredient_web import OUT, ROOT, TRAIN, author_classes, digest, read, write
from foodcal.context_mass import letterbox_tensor
from study_nutrition5k_depth_teacher import GeometryPortions, OUT as TRAINED


def check_original_tables(scored, photos, names):
    archive = ROOT / "runs/chinese_portion_sources_v1/transfer_code.zip"
    assert digest(archive) == "16645093092571871403b6258a6f188f0a39f1f75547fb5d29731f83d4ad8496"
    source = {}
    with ZipFile(archive) as zipfile:
        table = "foodmass-transfer-1.0/sets/fpb_test.csv"
        for r in csv.DictReader(io.StringIO(zipfile.read(table).decode())):
            if r["image_file"] in photos:
                assert r["image_file"] not in source
                source[r["image_file"]] = [(names[int(c)],Decimal(g)) for slot in r["portion"].split(";") for c,g in [slot.split(":")]]
    assert source.keys() == photos.keys()
    mapping = read(OUT/"protocol.json")["mapped"]
    targets = {(p,m["target_name"]):[g for c,g in source[p] if c==m["fpb_name"]] for p in photos for m in mapping}
    assert {k for k,v in targets.items() if v} == {(r["photo"],r["target"]) for r in scored}
    for r in scored:
        obs = targets[(r["photo"],r["target"])]
        assert len(obs) == len(r["source_boxes"]) and float(sum(obs))==r["truth_g"]
    return source


def check_cafe1_priors(scored):
    ids = {r["photo"] for r in read(TRAIN)}
    values = defaultdict(list)
    matched = set()
    with (ROOT/"data/raw/nutrition5k/metadata/dish_metadata_cafe1.csv").open(newline="") as stream:
        for row in csv.reader(stream):
            if row[0] not in ids:
                continue
            matched.add(row[0])
            items = defaultdict(float)
            for i in range(6,len(row),7):
                if float(row[i+2])>0:
                    items[row[i+1].strip().casefold()] += float(row[i+2])
            for name,g in items.items():
                values[name].append(g)
    assert matched == ids
    for r in scored:
        assert median(values[r["target"]])==r["median"] and len(values[r["target"]])==r["training_median_n"]


def check_native(scored, photos):
    spec = read(TRAINED/"model.json")
    export = read(ROOT/"models/ingredient-photo-portion/config.json")
    assert digest(TRAINED/"model.json") == export["training_manifest_sha256"]
    assert spec["best"] == export["model"] and spec["names"] == export["names"]
    weights = TRAINED/"rgb_geometry.safetensors"
    assert digest(weights) == export["original_weights_sha256"]
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = GeometryPortions(np.ones(len(spec["names"]),np.float32)).eval()
        model.load_state_dict(load_file(str(weights)))
        encoder = AutoModel.from_pretrained(ROOT/"models/dinov2-small",local_files_only=True).eval()
        audit = []
        for row in scored:
            photo = photos[row["photo"]]
            path = ROOT/photo["path"]
            assert digest(path) == row["image_sha256"]
            with Image.open(path) as raw:
                pixels = letterbox_tensor(ImageOps.exif_transpose(raw).convert("RGB"))[None]
            native = encoder(pixel_values=pixels).last_hidden_state.cpu().numpy()
            # Rebuild the 8x8 lattice by explicitly averaging four contiguous native patches.
            lattice = native[:,1:,:].reshape(1,8,2,8,2,384).mean(axis=(2,4)).reshape(1,64,384)
            mixed = np.concatenate([native[:,:1],lattice],axis=1)
            normalized = mixed / np.linalg.norm(mixed,axis=-1,keepdims=True)
            features = torch.from_numpy(normalized.astype(np.float16).astype(np.float32))
            prediction = float(model(features)[0][0,spec["names"].index(row["target"])])
            diff = abs(prediction-row["web_raw"])
            assert diff < .04 and round(prediction,1) == row["web"]
            audit.append({"image_sha256":row["image_sha256"],"raw_replay_g":prediction,"delta_from_actual_http_g":diff})
    return audit


def check_scores(scored):
    metrics = read(OUT/"results.json")["per_target"]
    groups = {}
    for name in sorted({r["target"] for r in scored}):
        rows = [r for r in scored if r["target"]==name]
        strata = {"product_and_cafe1_on_all_weighed":rows,
                  "common_three":[r for r in rows if r["fpb"] is not None],
                  "common_three_with_complete_box_matching":[r for r in rows if r["fpb"] is not None and r["fpb_evidence"]["complete_box_matching"]]}
        for key,part in strata.items():
            report = metrics[name][key]
            assert len(part) == report["n"]
            for model in report["methods"]:
                err = mean(abs(r["truth_g"]-r[model]) for r in part)
                assert abs(report["methods"][model]["mae_g"]-err)<1e-8
        levels = sorted({r["truth_g"] for r in rows})
        groups[name] = {"distinct_scale_levels_g":{str(g):sum(r["truth_g"]==g for r in rows) for g in levels}}
        for k,part in strata.items():
            available = sorted({r["truth_g"] for r in part})
            groups[name][k+"_equal_scale_level_mae_g"] = {
                model:mean(mean(abs(r[model]-g) for r in part if r["truth_g"]==g) for g in available)
                for model in metrics[name][k]["methods"]}
    return groups


def verify():
    photos = {r["photo"]:r for r in read(OUT/"image_inputs.json")}
    scored = read(OUT/"scored.json")
    names,_ = author_classes()
    table = check_original_tables(scored,photos,names)
    check_cafe1_priors(scored)
    estimates = check_native(scored,photos)
    levels = check_scores(scored)
    receipt = {"source_photos_with_exact_matching_authors_transfer_table":len(table),
               "source_scale_boxes_crosschecked":sum(map(len,table.values())),
               "source_positive_targets_rebuilt":len(scored),"cafe1_raw_source_positives_checked":True,
               "original_geometry_safetensors_and_numpy_raw_patch_pooling":estimates,
               "max_difference_from_web_g":max(r["delta_from_actual_http_g"] for r in estimates),
               "displayed_one_decimal_grams_match_count":len(estimates),"all_reported_maes_recomputed":True,
               "posthoc_equal_weight_per_distinct_measured_amount":levels,
               "equal_levels_scope":"Sensitivity to repeated measured quantities only; identical grams do not prove that different photos show the identical physical portion.",
               "source_results":digest(OUT/"results.json")}
    write(OUT/"verification.json",receipt)
    print("Checked",len(table),"photos and",len(scored),"served raw-image values; max |delta|",receipt["max_difference_from_web_g"])


if __name__ == "__main__":
    verify()
