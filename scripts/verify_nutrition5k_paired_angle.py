"""Independently decode the source camera-A videos and verify both recorded images and question targets."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from prepare_named_rgb_mass import digest, read, write_new
from study_nutrition5k_paired_angle import CAFE, OUT, ROOT
from verify_nutrition5k_external_inputs import sessions


def check_images(decoder):
    binary=read(OUT / "independent_decoder_receipt.json")
    if digest(decoder)!=binary["binary_sha256"]:
        raise ValueError("Decoder executable differs from the verified upstream binary")
    inputs=read(OUT / "input_lock.json")
    for f,h in (("queries.json","queries_sha256"),("photos.json","photos_sha256"),("video_receipts.json","video_receipts_sha256")):
        if digest(OUT/f)!=inputs[h]:raise ValueError("Previously locked camera-A input changed")
    objects=read(OUT / "source_objects.json")
    receipts=read(OUT / "video_receipts.json")
    photos=read(OUT / "photos.json")
    overhead={r["photo"]:r for r in read(CAFE/"photos.json")}
    saved=read(OUT/"queries.json")
    original={r["query_id"]:r for r in read(CAFE/"queries.json")}
    ids={r["photo"] for r in photos}
    groups=sessions((ROOT/"data/raw/nutrition5k/dish_ids/dish_ids_all.txt").read_text().split())
    if len(ids)!=len(photos) or len({groups[i] for i in ids})!=len(photos):
        raise ValueError("Duplicate physical scan or capture session")
    if set(objects)!=set(receipts) or set(objects)!=ids|set(inputs["excluded"]):raise ValueError("Missing candidate disposition")
    if {k for k,q in original.items() if q["photo"] in ids}!={q["query_id"] for q in saved} or len(saved)!=3*len(photos):
        raise ValueError("Overhead and side names differ")
    preps={}
    for q in saved:
        match=original[q["query_id"]]
        if any(match[k]!=q[k] for k in ("photo","group","target_name","prompt","system")):
            raise ValueError("Paired camera received different prompt")
        preps[q["photo"]]=q["image_sha256"]
    detail=[]
    for item in photos:
        ident=item["photo"]
        obj, rec=objects[ident],receipts[ident]
        if obj["name"]!=f"nutrition5k_dataset/imagery/side_angles/{ident}/camera_A.h264" or item["group"]!=groups[ident]:
            raise ValueError("Wrong camera or group")
        raw=ROOT/rec["video_path"]
        with raw.open('rb') as f:md5=base64.b64encode(hashlib.file_digest(f,'md5').digest()).decode()
        if digest(raw)!=rec["video_sha256"] or md5!=obj["md5Hash"] or raw.stat().st_size!=int(obj["size"]):
            raise ValueError("Published original video bytes changed")
        fp=ROOT/item["path"]
        if digest(fp)!=item["image_sha256"] or preps[ident]!=item["image_sha256"]:
            raise ValueError("Side image used for inference changed")
        original_path=ROOT/overhead[ident]["path"]
        if digest(original_path)!=overhead[ident]["image_sha256"]:raise ValueError("Original overhead pixels changed")
        with Image.open(fp) as image:
            rgb=np.asarray(image.convert("RGB"),dtype=np.int16)
        with Image.open(original_path) as image:
            old_size=image.size
        command=[str(decoder),"-v","error","-threads","1","-i",str(raw),"-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
        result=subprocess.run(command,check=True,capture_output=True).stdout
        decoded=np.frombuffer(result,dtype=np.uint8).reshape(rgb.shape)
        difference=np.abs(rgb-decoded)
        detail.append({"photo":ident,"camera":"A","side_width_height":[rgb.shape[1],rgb.shape[0]],"overhead_width_height":list(old_size),
                       "rgb_mean_abs_channel_value_difference":float(difference.mean()),"rgb_max_channel_value_difference":int(difference.max()),
                       "same_byte_fraction":float((difference==0).mean()),"google_video_md5":md5})
    write_new(OUT/"independent_decode.json",{"decoder_sha256":digest(decoder),"input_sha256":digest(OUT/"input_lock.json"),
        "source_checked_pair_count":len(detail),"same_frozen_name_and_text_prompts":len(saved),
        "max_of_frame_mean_absolute_rgb_differences":max(r["rgb_mean_abs_channel_value_difference"] for r in detail),
        "whole_frame_identical_count":sum(r["rgb_max_channel_value_difference"]==0 for r in detail),"rows":detail})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("decoder",type=Path)
    check_images(cli.parse_args().decoder.resolve())
