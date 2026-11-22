"""Frozen single-photo check of closear's MIT-licensed per-dish Nutrition5k model."""
from pathlib import Path
import json
import math
from PIL import Image
import torch
from torchvision import models, transforms

from evaluate_dpf_food_mass import BASE, ROOT, assess, digest, inputs, read

CHECKPOINT = BASE/"closear--foodnutritionperdish/convnext_tiny_nutrition5k_bestperdish.pt"
WEIGHT_SHA256 = "a792825711edd33ed81b0ecb97dbd7d202e939b99952c86329b0f90f76bd7fb2"


def run():
    if digest(CHECKPOINT)!=WEIGHT_SHA256:
        raise ValueError("Invalid pretrained weight digest")
    output = BASE / "closear_evaluation"
    output.mkdir(exist_ok=True)
    photos = inputs()
    protocol = {"source":"https://huggingface.co/closear/foodnutritionperdish/tree/d22babadeef7877dfdd632ecf893c38b2bcd3ee4",
        "revision":"d22babadeef7877dfdd632ecf893c38b2bcd3ee4", "weight_sha256":WEIGHT_SHA256, "license":"MIT",
        "input":"Single whole RGB photo. Use the checkpoint's image_size=320 for an exact square resize, its normalization and target order. It records 8 views per dish for evaluation; this is a separate single-view test and the original evaluation preprocessing was not published in the model card. No test-time crops, no averaging over separate dishes, no output floor or learned correction.",
        "math":"Raw torchvision ConvNeXt-Tiny output vector z; grams is (z*target_std+target_mean)[index of mass]. All tensor keys strictly loaded.",
        "population":"Same 482 DFood-TJ development and 108 FPB external photos as the DPF test. Do not select settings or refit on these outcomes.",
        "photos":photos}
    path = output/"protocol.json"
    if path.exists() and read(path)!=protocol:
        raise ValueError("Locked protocol differs")
    path.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+"\n")
    checkpoint = torch.load(CHECKPOINT,weights_only=True,map_location="cpu",mmap=True)
    targets = checkpoint["target_cols"]
    if checkpoint["backbone"]!="convnext_tiny" or targets!=["calories","mass","fat","carb","protein"]:
        raise ValueError("Unrecognized official backbone or targets")
    net = models.convnext_tiny(weights=None,num_classes=len(targets))
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net.eval().to(device)
    size=checkpoint["image_size"]
    source=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                               transforms.Normalize(checkpoint["imagenet_mean"],checkpoint["imagenet_std"])])
    journal=output/"rows.jsonl"
    done=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if len(done)>len(photos) or any(any(r[k]!=v for k,v in item.items()) for r,item in zip(done,photos)):
        raise ValueError("Mismatched journal")
    mass=targets.index("mass")
    with torch.inference_mode(),journal.open("a") as stream:
        for start in range(len(done),len(photos),8):
            batch=photos[start:start+8]
            tensors=[]
            for row in batch:
                with Image.open(ROOT/row["path"]) as image:
                    tensors.append(source(image.convert("RGB")))
            z=net(torch.stack(tensors).to(device)).cpu()
            grams=(z*checkpoint["target_std"]+checkpoint["target_mean"])[:,mass].tolist()
            for row,predicted in zip(batch,grams,strict=True):
                if not math.isfinite(predicted):
                    raise ValueError("Non-finite model prediction")
                record={**row,"closear":predicted}
                stream.write(json.dumps(record)+"\n");done.append(record)
            stream.flush()
    result={"metrics":assess(done,"closear"),"model_state_dict_keys":len(checkpoint["model_state_dict"]),
            "expected_views":checkpoint["images_per_dish_eval"],"actual_views":1,
            "predictions_sha256":digest(journal),"protocol_sha256":digest(path)}
    (output/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
