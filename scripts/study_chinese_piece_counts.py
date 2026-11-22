"""Evaluate prompted piece counts on reviewed photos of Chinese food and absent-dish controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.ops import nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from prepare_dishseg_pilot import ROOT, digest_file, write_json

OUT = ROOT / "runs/chinese_portion_study_v1/visible_pieces"
LABELS = ROOT / "data/processed/chinese_visible_pieces_v1/labels.json"
OWL = ROOT / "runs/chinese_portion_sources_v1/owlv2"
PROMPTS = {"虾饺":"shrimp dumpling", "烧卖":"shumai dumpling", "叉烧包":"steamed bun",
           "小笼包":"soup dumpling", "蛋挞":"egg tart", "春卷":"spring roll",
           "生煎包":"pan fried bun", "锅贴":"potsticker dumpling", "buns":"bread bun"}
WITH_MASS = {"虾饺","烧卖","叉烧包","小笼包"}


def read(path):
    return json.loads(path.read_text())


class Counter:
    def __init__(self, name, device):
        self.name = name
        folder = OWL if name == "owl" else ROOT/"models/grounding-dino-tiny"
        if name == "owl" and digest_file(folder/"model.safetensors") != "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7":
            raise ValueError("OWLv2 weights differ from the pinned LFS object")
        self.processor = AutoProcessor.from_pretrained(folder,local_files_only=True,use_fast=False)
        extra = {"disable_custom_kernels":True} if name == "dino" else {}
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(folder,local_files_only=True,
            use_safetensors=True,**extra).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def boxes(self,image,dish):
        phrase = PROMPTS[dish]
        query = [[f"a photo of a {phrase}"]] if self.name == "owl" else phrase + "."
        inputs = self.processor(images=image,text=query,return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        sizes = [(image.height,image.width)]
        if self.name == "owl":
            detected = self.processor.image_processor.post_process_object_detection(outputs,threshold=.10,target_sizes=sizes)[0]
        else:
            detected = self.processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=.25,
                text_threshold=.2,target_sizes=sizes)[0]
        boxes, scores = detected["boxes"].cpu(), detected["scores"].cpu()
        boxes[:,::2].clamp_(0,image.width)
        boxes[:,1::2].clamp_(0,image.height)
        valid = (boxes[:,2]>boxes[:,0]) & (boxes[:,3]>boxes[:,1])
        boxes,scores = boxes[valid],scores[valid]
        keep = nms(boxes,scores,.45)
        return [{"score":s,"box":b} for s,b in zip(scores[keep].tolist(),boxes[keep].tolist(),strict=True)]


def infer(role,rows,device):
    output = {str(r["page"]):{} for r in rows}
    for model in ("dino","owl"):
        counter = Counter(model,device)
        for i,row in enumerate(rows):
            if digest_file(ROOT/row["path"])!=row["sha256"]:
                raise ValueError("Counting photo changed")
            with Image.open(ROOT/row["path"]) as im:
                rgb=ImageOps.exif_transpose(im).convert("RGB")
            output[str(row["page"])][model] = counter.boxes(rgb,row["dish"])
            if (i+1)%20==0:
                print(role,model,i+1,"/",len(rows),flush=True)
        del counter
        if device == "mps":
            torch.mps.empty_cache()
    write_json(OUT/(role+"_boxes.json"),output)
    return output


def evaluate(rows,boxes,arm):
    known=shown=hit=zeros=false_positives=positive_shown=positive=dish_shown=dish_hit=0
    unresolved_shown=0
    for row in rows:
        box=boxes[str(row["page"])]
        counts = [sum(b["score"]>=cut for b in box[name]) for name,cut in arm if cut is not None]
        offered = len(set(counts))==1 and 1<=counts[0]<=12
        actual=row["count"]
        if actual is None:
            unresolved_shown += offered
            continue
        known+=1
        positive+=actual>0
        zeros+=actual==0
        shown+=offered
        positive_shown+=offered and actual>0
        false_positives+=offered and actual==0
        hit+=offered and counts[0]==actual
        if row["dish"] in WITH_MASS and offered:
            dish_shown+=1
            dish_hit+=counts[0]==actual
    precision=hit/max(1,shown)
    coverage=positive_shown/max(1,positive)
    false_rate=false_positives/max(1,zeros)
    passed=(positive>=8 and zeros>=8 and precision>=.8 and coverage>=.4 and false_rate<=.15
            and dish_shown>0 and dish_hit/dish_shown>=.7)
    return {"known":known,"positive":positive,"zeros":zeros,"offered":shown,"exact":hit,
            "false":false_positives,"precision":precision,"positive_coverage":coverage,"false_rate":false_rate,
            "piece_reference_exact":dish_hit,"piece_reference_offered":dish_shown,
            "unresolved_offered":unresolved_shown,"passed":passed}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("development","held_out","external"))
    parser.add_argument("--device",default="mps",choices=("mps","cpu"))
    args=parser.parse_args()
    plan=read(OUT/"protocol.json")
    if plan["labels_sha256"]!=digest_file(LABELS):
        raise ValueError("Reviewed unit counts changed")
    labels=read(LABELS)
    if {r["artist"].casefold() for r in labels if r["split"]=="development"} & {r["artist"].casefold() for r in labels if r["split"]=="held_out"}:
        raise ValueError("Photographer crosses splits")
    if args.role == "external":
        rows=read(OUT/"fsc_manifest.json")
    else:
        rows=[r for r in labels if r["split"]==args.role]
    lock=OUT/"locked.json"
    if args.role!="development" and (not lock.exists() or read(lock)["implementation"]!=digest_file(Path(__file__))):
        raise ValueError("Lock the development choice before evaluating")
    boxes=infer(args.role,rows,args.device)
    if args.role=="development":
        arms=[]
        for dino in [None,*plan["dino_thresholds"]]:
            for owl in [None,*plan["owl_thresholds"]]:
                if dino is None and owl is None:
                    continue
                arm=[("dino",dino),("owl",owl)]
                arms.append({"arm":arm,"metrics":evaluate(rows,boxes,arm)})
        ranked=sorted(arms,key=lambda a:(a["metrics"]["passed"],a["metrics"]["exact"],a["metrics"]["precision"],
                                         -(sum(t is not None for _,t in a["arm"]))),reverse=True)
        write_json(OUT/"development.json",ranked)
        write_json(lock,{**ranked[0],"implementation":digest_file(Path(__file__)),"protocol":digest_file(OUT/"protocol.json")})
        print(ranked[0])
    else:
        choice=read(lock)
        metrics=evaluate(rows,boxes,choice["arm"])
        write_json(OUT/(args.role+".json"),{"arm":choice["arm"],"metrics":metrics,
                   "release":bool(args.role=="held_out" and choice["metrics"]["passed"] and metrics["passed"])})
        print(metrics)


if __name__=="__main__":
    torch.set_num_threads(4)
    main()
