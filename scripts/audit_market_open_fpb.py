"""Rebuild rejected open-region/FPB associations from a separate CPU detector run on the same unlabelled photos."""
from collections import Counter
import unicodedata

from PIL import Image,ImageOps
import torch
from foodcal.fpb import FPBFoodWeightEstimator
from foodcal.instance_mass import ALIASES, MIN_MATCH_IOU, associate_masses, box_iou
from replay_market_open_web import OUT, ROOT, digest, read, write


def main():
    torch.set_num_threads(2)
    receipt=read(OUT/"lock.json")
    manifest=read(OUT/"blind_inputs.json")["photos"]
    by_name={n:c for c,aliases in ALIASES.items() for n in aliases}
    assert len(by_name)==sum(map(len,ALIASES.values()))
    model=FPBFoodWeightEstimator(device="cpu")
    counts=Counter(); reasons=Counter(); missed=Counter(); cases=[]
    for item in manifest:
        path=OUT/"cases"/(item["case_id"]+".json")
        assert digest(path)==receipt["case_sha256"][item["case_id"]]
        record=read(path)
        photo=ROOT/item["path"]; assert digest(photo)==item["sha256"]
        with Image.open(photo) as raw:
            prediction=model.predict(ImageOps.exif_transpose(raw).convert("RGB"))
        fpb=prediction["regions"]
        opened=[z["detection"] for z in record["regions"]]
        pairs=associate_masses([{"name_zh":r["detected_name"],"bbox":r["bbox"]} for r in opened],prediction)
        counts.update(photos=1,fpb_boxes=len(fpb),photos_without_fpb_boxes=not fpb,open_regions=len(opened),
                      fpb_truncated=prediction["selection"]["truncated"])
        breakdown=[]
        for region,res in zip(opened,pairs,strict=True):
            stored=region["mass_estimate"]
            assert (res is None)==(stored is None)
            name=unicodedata.normalize("NFKC",region["detected_name"]).strip()
            target=by_name.get(name)
            same=[b for b in fpb if b["source_class"]==target]
            overlaps=[box_iou(region["bbox"],b["bbox"]) for b in same]
            if res:
                reason="matched"
            elif target is None:
                reason="open_name_has_no_reviewed_fpb_alias"
                missed[name]+=1
            elif not fpb:
                reason="recognized_alias_but_fpb_returns_no_boxes"
            elif not same:
                reason="recognized_alias_but_no_same_fpb_class"
            elif max(overlaps,default=0)<MIN_MATCH_IOU:
                reason="same_name_fpb_box_below_location_threshold"
            else:
                reason="ambiguous_or_no_mass"
            reasons[reason]+=1
            breakdown.append({"display_name":name,"registered_fpb_name":target,"same_class_fpb_boxes":len(same),
                              "maximum_same_class_iou":max(overlaps,default=None),"first_failed_gate":reason})
        cases.append({"case_id":item["case_id"],"image_sha256":item["sha256"],"fpb_raw":fpb,"association":breakdown})
    result={"locked_http_cases_sha256":digest(OUT/"lock.json"),"detector":model.metadata,"coverage":dict(counts),
            "first_failed_gate":dict(reasons),"unmapped_open_names":dict(missed),"photos":cases}
    write(OUT/"independent_fpb_replay.json",result)
    print(dict(counts),dict(reasons),dict(missed))


if __name__=="__main__":
    main()
