"""Refit and check the fixed Café1 retrieval recipe directly on the 14 FPB photographs."""
import ast
from statistics import mean

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoModel

from append_fpb_ingredient_retrieval import OUT, ROOT, STUDY, digest, read, write
from foodcal.dino_patch_features import encode_single_rgb_batch
from foodcal.ingredient_retrieval_portion import IngredientRetrievalPortion
from study_confirmed_ingredient_retrieval import NAMES, estimate, features, setup


def verify():
    plan = read(OUT/"protocol.json")
    current = ROOT/"foodcal/ingredient_retrieval_portion.py"
    archived = OUT/"source_archive/ingredient_retrieval_portion.py"
    for k,v in plan["hashes"].items():
        assert digest(archived if ROOT/k==current else ROOT/k)==v
    def computation(path):
        tree = ast.parse(path.read_text())
        return {node.name:ast.dump(node,include_attributes=False) for node in ast.walk(tree)
                if isinstance(node,ast.FunctionDef) and node.name in ("describe","normalized","predicted_grams","_describe_photo","predict")}
    assert len(computation(archived))==5 and computation(archived)==computation(current)
    jobs = read(OUT/"queries.json")
    scored = read(OUT/"scored.json")
    report = read(OUT/"results.json")
    selected = read(STUDY/"selection.json")["best"]
    assert selected == "ridge_and_neighbors"
    train,train_features,truth,sessions = setup()
    torch.set_num_threads(2)
    encoder = AutoModel.from_pretrained(ROOT/"models/dinov2-small",local_files_only=True).eval()
    installed = IngredientRetrievalPortion()
    tokens = []
    current_values = []
    mask = np.zeros((len(jobs),len(NAMES)),dtype=bool)
    with torch.inference_mode():
        for i,job in enumerate(jobs):
            path = ROOT/job["path"]
            assert digest(path)==job["image_sha256"]
            with Image.open(path) as raw:
                pixels = ImageOps.exif_transpose(raw).convert("RGB")
                tokens.append(encode_single_rgb_batch([pixels],encoder,"cpu",validate=True)[0])
                current_values.append(installed.predict(pixels,job["class_name"])["estimated_g"])
            mask[i,NAMES.index(job["target"])] = True
    native = estimate(train_features,truth,sessions,np.arange(len(train)),features(np.array(tokens)),mask)
    values = []
    for i,(q,r) in enumerate(zip(jobs,scored,strict=True)):
        assert (q["image_sha256"],q["class_name"]) == (r["image_sha256"],r["class_name"])
        arms = native[i,q["target"]]
        diff = abs(arms[selected]-r["retrieval_raw"])
        installed_gap = abs(current_values[i]-r["retrieval_raw"])
        assert max(diff,installed_gap)<.02 and round(arms[selected],1)==round(current_values[i],1)==r["retrieval"]
        values.append({"image_sha256":q["image_sha256"],"target":q["target"],
                       "original_ridge_g":arms["log_ridge"],"original_nearest9_g":arms["near9"],
                       "original_selected_g":arms[selected],"delta_http_g":diff,"installed_adapter_delta_http_g":installed_gap})
    for name,row in report["per_name"].items():
        matched = [r for r in scored if r["target"]==name]
        assert len(matched)==row["n_source"]
        subsets = {"all_weighed":matched,"common_fpb":[r for r in matched if r["fpb"] is not None],
                   "common_fpb_localized":[r for r in matched if r["fpb"] is not None and r["localized"]]}
        for key,subset in subsets.items():
            assert len(subset)==row["scopes"][key]["n"]
            for model,mae in row["scopes"][key]["mae_g"].items():
                assert abs(mae-mean(abs(r[model]-r["truth_g"]) for r in subset))<1e-8
    receipt = {"trained_using_only_cafe1_photos":len(train),"native_selection":selected,
               "separately_rebuilt_ridge_and_nearest_session_models":True,"verified_sources_and_raw_images":len(values),
               "recomputed_gram_values":values,"max_delta_from_http_g":max(v["delta_http_g"] for v in values),
               "all_adopted_decimals_identical":True,"per_subset_maes_recomputed":True,"results_sha256":digest(OUT/"results.json")}
    receipt["adapter_source"] = {"original_sha256":digest(archived),"current_sha256":digest(current),
        "explanation":"The estimator source received a readiness/dependency-loading update after the original HTTP lock. Original bytes are archived and match the pre-inference protocol. Both adapters use unchanged feature and prediction arithmetic; all 14 current local raw outputs were checked against the original HTTP.",
        "unchanged_arithmetic_functions":sorted(computation(archived))}
    write(OUT/"verification.json",receipt)
    print("Checked",len(values),"actual raw frames; maximum |delta| to live HTTP",receipt["max_delta_from_http_g"])


if __name__=="__main__":
    verify()
