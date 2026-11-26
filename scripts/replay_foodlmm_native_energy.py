"""Recover FoodLMM's published energy and total-mass heads on freely generated answers."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
from PIL import Image,ImageOps
from safetensors.torch import save_file

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_named_rgb_mass import digest,read,write_new
from benchmark_commercial_meal_photos import OUT as MARKET,SOURCE
from compare_cafe2_automatic_portions import OUT as CAFE
from evaluate_foodlmm_mass import (LANGUAGE_FILES,VISION_FILES,OUT as RELEASE,image_patches,reference_image,load_vision)
from replay_foodlmm_automatic_q2 import MAX_TOKENS,author_prompt
from verify_foodlmm_readout import SOURCE as CODE,SOURCE_COMMIT,author_fn,upstream_conversation

OUT=ROOT/"runs/foodlmm_native_energy_v1"
HEADS=("mass_head","calorie_head","total_mass_head","total_calorie_head")


def freeze():
    import subprocess
    if subprocess.check_output(["git","-C",str(CODE),"rev-parse","HEAD"],text=True).strip()!=SOURCE_COMMIT:
        raise ValueError("Original FoodLMM checkout changed")
    subprocess.run(["git","-C",str(CODE),"diff","--exit-code","HEAD","--","utils","model","online_demo.py"],check=True)
    OUT.mkdir(exist_ok=False)
    rows=[{"photo":r["photo"],"path":r["path"],"sha256":r["sha256"],"cohort":"commercial"} for r in read(SOURCE)]
    rows += [{"photo":r["photo"],"path":r["path"],"sha256":r["image_sha256"],"cohort":"cafe2"} for r in read(CAFE/"foodlmm_inputs.json")]
    if len({r["photo"] for r in rows})!=70:raise ValueError("Unexpected cohorts")
    write_new(OUT/"inputs.json",rows)
    shards=RELEASE/"weights"
    mapping=read(shards/"pytorch_model.bin.index.json")["weight_map"]
    tensors={}
    for path in sorted({mapping[h+"."+attr] for h in HEADS for attr in ("weight","bias")}):
        if digest(shards/path)!=LANGUAGE_FILES[path]:raise ValueError("Learned heads' source shard changed")
        state=torch.load(shards/path,mmap=True,weights_only=True,map_location="cpu")
        for k,v in state.items():
            if k.split(".")[0] in HEADS:
                tensors[k]=v.contiguous()
        del state
    if set(tensors)!={h+"."+a for h in HEADS for a in ("weight","bias")}:
        raise ValueError("Incomplete nutrition heads")
    save_file(tensors,str(OUT/"nutrition_heads.safetensors"))
    sources=(Path(__file__),OUT/"inputs.json",OUT/"nutrition_heads.safetensors",SOURCE,MARKET/"protocol.json",CAFE/"protocol.json",
             CAFE/"foodlmm_weight_receipt.json",CAFE/"foodlmm_clip_receipt.json",CAFE/"foodlmm_receipt.json",CODE/"model/LISA.py",CODE/"utils/utils.py")
    write_new(OUT/"protocol.json",{"objective":"Read the original released FoodLMM-Chat calories and mass per-item/whole-plate heads. On Cafe2 this is a supplementary audit of the same fixed previous Q2 response, opened after prior gram-only results. On the 22 commercial panels it is an extra prespecified published comparator, distinct from FoodCal the product. Author's greedy Q2 template, same initial image patches, 512 generated tokens, original saved raw tensor precision. Do not give names, crop, measured mass, total or recognition hints. Positive [CAL_TOTAL] and [MASS_TOTAL] used separately and only when that token occurs once in the freely generated response. Repeated, absent, non-positive or nonfinite totals remain null for whole-meal comparison; always publish coverage/ambiguous totals. Per-item heads indexed by original numbered tokens, record them separately. Never treat a partial summation of ingredient outputs as the model's own total. Reconstruct all 48 original Cafe2 transcripts and their 151 indexed mass outputs exactly, reporting any discrepancy. Do not train or decide from any consumer app value or image label.",
              "paper_comparison":"Common photo only for numeric comparisons. No claim that this model was run in the surveyed applications. Direct calorie head is a research comparator and never overrides the user's confirmed nutritional calculation.",
              "hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources}})
    

def inputs():
    config=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in config["hashes"].items()):raise ValueError("Native-energy experiment changed")
    return read(OUT/"inputs.json")


def patches():
    rows=[r for r in inputs() if r["cohort"]=="commercial"]
    folder=OUT/"clip";folder.mkdir(exist_ok=True)
    model,proc=load_vision()
    for r in rows:
        path=ROOT/r["path"]
        if digest(path)!=r["sha256"]:raise ValueError("Commercial panel file changed")
        with Image.open(path) as raw:
            image=reference_image(ImageOps.exif_transpose(raw).convert("RGB"),"original",None)
            np.save(folder/(r["photo"]+".npy"),image_patches(image,model,proc))
    write_new(OUT/"commercial_clip_lock.json",{"files":{p.name:digest(p) for p in folder.glob("*.npy")},"vision":VISION_FILES})


def generate():
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from transformers import LlamaTokenizer
    rows=inputs();out=OUT/"predictions.jsonl"
    previous=[json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    if [r["photo"] for r in rows[:len(previous)]]!=[r["photo"] for r in previous]:
        raise ValueError("Journal differs from the frozen order")
    receipt=read(CAFE/"foodlmm_weight_receipt.json")
    if any(digest(CAFE/p)!=h for p,h in receipt["outputs_sha256"].items()):raise ValueError("FoodLMM checkpoint changed")
    tok=LlamaTokenizer.from_pretrained(RELEASE/"weights",local_files_only=True,legacy=True)
    lm,_=load_model(CAFE/"foodlmm_unquantized",lazy=True)
    weights=mx.load(str(CAFE/"foodlmm_mass_head.safetensors"))|mx.load(str(OUT/"nutrition_heads.safetensors"))
    conv=upstream_conversation();conv.append_message(conv.roles[0],"<image>\n"+author_prompt());conv.append_message(conv.roles[1],None)
    tokenizer=author_fn("model/llava/mm_utils.py","tokenizer_image_token",{"IMAGE_TOKEN_INDEX":-200,"torch":torch})
    prompt=tokenizer(conv.get_prompt(),tok);idx=prompt.index(-200)
    start=lm.model.embed_tokens(mx.array([prompt[:idx]]));end=lm.model.embed_tokens(mx.array([prompt[idx+1:]]))
    labels={"[MASS_TOTAL]":"total_mass_head","[CAL_TOTAL]":"total_calorie_head"}
    labels.update({f"[{prefix}{i}]":head for prefix,head in (("CAL","calorie_head"),("MASS","mass_head")) for i in range(1,21)})
    ids={tok.convert_tokens_to_ids(tag):(tag,head) for tag,head in labels.items()}
    def linear(x,stem):
        w,b=weights[stem+".weight"],weights[stem+".bias"]
        return x.astype(w.dtype)@w.T+b
    clip=read(CAFE/"foodlmm_clip_receipt.json")["patch_sha256"]
    panel=read(OUT/"commercial_clip_lock.json")["files"]
    prior_path=CAFE/"foodlmm_predictions.jsonl"
    if digest(prior_path)!=read(CAFE/"foodlmm_receipt.json")["sha256"]:raise ValueError("Prior Cafe2 native generation changed")
    earlier={r["photo"]:r for line in prior_path.read_text().splitlines() if (r:=json.loads(line))}
    with out.open("a") as stream:
        for i,row in enumerate(rows[len(previous):],len(previous)+1):
            name=row["photo"]+".npy"
            old=row["cohort"]=="cafe2"
            path=(CAFE/"foodlmm_clip_patches" if old else OUT/"clip")/name
            if digest(path)!=(clip if old else panel)[name]:raise ValueError("Image patch changed")
            feed=mx.concatenate((start,linear(mx.array(np.load(path,allow_pickle=False)),"model.mm_projector"),end),axis=1)
            cache=lm.make_cache()
            h=lm.model(None,cache=cache,input_embeddings=feed)[:,-1]
            tokens=[]; marks=[]
            for pos in range(MAX_TOKENS):
                code=int(mx.argmax(lm.lm_head(h),axis=-1).item());tokens.append(code)
                if code in ids:
                    tag,head=ids[code]
                    z=linear(mx.maximum(linear(h,"model.text_hidden_fcs.0.0"),0),"model.text_hidden_fcs.0.2")
                    val=float(linear(z,head).item())
                    marks.append({"marker":tag,"token":pos,"value":val if math.isfinite(val) else None})
                if code==tok.eos_token_id or pos==MAX_TOKENS-1:break
                h=lm.model(mx.array([[code]]),cache=cache)[:,-1]
            transcript=tok.decode(tokens,skip_special_tokens=False)
            answer={"photo":row["photo"],"cohort":row["cohort"],"sha256":row["sha256"],"raw_text":transcript,"tokens":len(tokens),"markers":marks,"ended":tokens[-1]==tok.eos_token_id}
            for k,tag in (("meal_kcal","[CAL_TOTAL]"),("meal_g","[MASS_TOTAL]")):
                vs=[r["value"] for r in marks if r["marker"]==tag]
                answer[k]=vs[0] if len(vs)==1 and vs[0] is not None and vs[0]>0 else None
            if old:
                before=earlier[row["photo"]]
                compare=[{"marker":r["marker"],"token":r["token"],"grams":r["value"]} for r in marks if re.fullmatch(r"\[MASS\d+\]",r["marker"])]
                answer["same_original_transcript_and_portions"]=(transcript==before["raw_text"] and len(tokens)==before["tokens"] and compare==before["markers"])
            stream.write(json.dumps(answer,allow_nan=False)+"\n");stream.flush()
            if i in (1,22,len(rows)) or i%10==0: print(i, "/",len(rows),flush=True)
    write_new(OUT/"prediction_lock.json",{"sha256":digest(out),"protocol":digest(OUT/"protocol.json"),"photos":len(rows)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("phase",choices=("freeze","patches","generate"))
    {"freeze":freeze,"patches":patches,"generate":generate}[cli.parse_args().phase]()
