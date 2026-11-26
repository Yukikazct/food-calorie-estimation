"""Audit all paired responses and trace the largest JPEG retrieval difference to its two components."""
from collections import defaultdict
import io
import json
from statistics import median

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoModel

from check_ingredient_image_encoding import OUT, ROOT, SOURCE, digest, read, transform, write
from foodcal.dino_patch_features import encode_single_rgb_batch
from study_confirmed_ingredient_retrieval import NAMES, estimate, features, setup


def verify():
    first = {r["query_id"]:r["grams"] for line in (SOURCE/"web.jsonl").read_text().splitlines() if (r:=json.loads(line))}
    past = read(ROOT/"runs/confirmed_ingredient_retrieval_v1/retrospective.json")
    retrieval = {r["query_id"]:r["grams"] for r in past}
    query = {r["query_id"]:r for r in read(OUT/"inputs.json")}
    logs = [json.loads(line) for line in (OUT/"http.jsonl").read_text().splitlines()]
    measurements = defaultdict(dict)
    for row in logs:
        key = (row["query_id"],row["arm"])
        assert row["variant"] not in measurements[key] and row["status"]==200
        if row["variant"]=="exif6_png":
            assert row["orientation"]==6 and row["original_size"]==row["stored_size"][::-1]
            assert row["source_rgb_sha256"]==row["display_rgb_sha256"]
        measurements[key][row["variant"]] = row["response"]["estimated_g"]
    assert len(measurements)==178 and len(logs)==534
    differences = defaultdict(list)
    historic = defaultdict(list)
    for (uid,arm),values in measurements.items():
        assert values["original"]==values["exif6_png"]
        historic[arm].append(abs(values["original"]-(first if arm=="first" else retrieval)[uid]))
        differences[arm].append((abs(values["original"]-values["jpeg512"]),uid))
    report = read(OUT/"results.json")
    for arm,entries in differences.items():
        s = report["arms"][arm]["all"]
        assert max(entries)[0]==s["jpeg_absolute_drift_max_g"] and median(v for v,_ in entries)==s["jpeg_absolute_drift_median_g"]
    _,uid = max(differences["retrieval"])
    job=query[uid]
    src=(ROOT/job["path"]).read_bytes()
    torch.set_num_threads(2)
    encoder=AutoModel.from_pretrained(ROOT/"models/dinov2-small",local_files_only=True).eval()
    tokens=[]
    variants=("original","jpeg512")
    with torch.inference_mode():
        for v in variants:
            raw,_=transform(src,v)
            with Image.open(io.BytesIO(raw)) as im:
                pixels=ImageOps.exif_transpose(im).convert("RGB")
                tokens.append(encode_single_rgb_batch([pixels],encoder,"cpu",validate=True)[0])
    rows,arrays,y,groups=setup()
    name=job["target_name"]
    mask=np.zeros((len(tokens),len(NAMES)),dtype=bool)
    mask[:,NAMES.index(name)]=True
    fit=estimate(arrays,y,groups,np.arange(len(rows)),features(np.array(tokens)),mask)
    components={}
    for i,v in enumerate(variants):
        pred=fit[i,name]
        assert abs(pred["ridge_and_neighbors"]-measurements[uid,"retrieval"][v])<.02
        components[v]={k:pred[k] for k in ("near9","log_ridge","ridge_and_neighbors")}
    value={"n_http_crosschecked":len(logs),"n_raw_equal_exif_comparisons":len(measurements),
           "max_abs_diff_from_earlier_uncorrupted_runs_g":{arm:max(g) for arm,g in historic.items()},
           "worst_retrieval_jpeg_difference":{"query_id":uid,"name":name,"components_rebuilt_from_original_cafe1_training":components},
           "original_result_sha256":digest(OUT/"results.json")}
    write(OUT/"verification.json",value)
    print(value)


if __name__=="__main__":
    verify()
