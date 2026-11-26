"""Predict total grams and energy from RGB, with an additive ingredient-mass alternative."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageOps
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import DINO,read,digest,write_new
from study_nutrition5k_single_rgb_mass import SRC,OUT as TOKENS,load_inputs
from benchmark_commercial_meal_photos import OUT as MARKET,SOURCE as MARKET_IMAGES
OUT=ROOT/"runs/cafe1_sourced_meal_energy_v1"
CAFE=ROOT/"runs/nutrition5k_cafe2_external_v1"
DICTIONARY=ROOT/"data/raw/nutrition5k/metadata/ingredients_metadata.csv"
OFFICIAL=ROOT/"data/raw/nutrition5k/metadata/dish_metadata_cafe1.csv"
EPOCHS=(6,15,30)
ARMS=("direct","ingredient_sum")
SEED=20261126


def freeze():
    OUT.mkdir(exist_ok=False)
    sources=(Path(__file__),SRC/"train.json",SRC/"protocol.json",TOKENS/"features.json",DICTIONARY,OFFICIAL,
             MARKET/"protocol.json",MARKET_IMAGES,CAFE/"photos.json",ROOT/"foodcal/dino_patch_features.py",DINO/"model.safetensors")
    write_new(OUT/"protocol.json",{"scope":"First fit and select only using the frozen 1873 Cafe1 training RGBs/four physical-session-near-copy folds and their source grams and kcal. The published commercial reference and per-app entries were withheld from this analyst. No names, region prompts, totals, reference object, camera metadata or dietary log enter inference.",
        "models":"Compare a direct whole-meal two-output regressor and an additive portion regressor. Both predict total mass; the additive model partitions that predicted mass among the 190 training ingredient types with softmax, then sums grams times the official ingredient cal/g. This is an expected mixture over the dictionary, not automatic confirmation that each ingredient is present. No results will be auto-posted to the drinking/eating diary. Shared visual architecture uses global and conditional pooled local tokens, shared seed and optimizer. Include the constant training-median energy and mass as baseline.",
        "selection":"Use the least .5*micro kcal MAE + .5*session-equal kcal MAE on four training folds, then group-equal mass MAE, then method name. Keep per-arm ablations. One selection across every external row. Training epochs 6/15/30; no weights or rescaling from external sources. Score whole photo kcal and grams separately in the 22 commercial panels and 48 Cafe2 images, with all photos and any comparator-covered subsets. The latter environment has also been used for prior separate ingredient experiments.",
        "evidence":"Official Nutrition5k release provides total kilocalories/grams and ingredient-specific energy density. Energy values reflect the source preparation. On another menu they are approximate.",
        "links":["https://github.com/google-research-datasets/Nutrition5k","https://openaccess.thecvf.com/content/CVPR2021/html/Thames_Nutrition5k_Towards_Automatic_Nutritional_Understanding_of_Generic_Food_CVPR_2021_paper.html"],
        "hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources}})


class MealEnergy(nn.Module):
    def __init__(self,arm,kg,cal,typical):
        super().__init__();self.arm=arm
        self.register_buffer("anchors",torch.tensor(kg,dtype=torch.float32))
        self.register_buffer("density",torch.tensor(cal,dtype=torch.float32))
        self.register_buffer("typical",torch.as_tensor(typical,dtype=torch.float32))
        self.project=nn.Sequential(nn.Linear(384,64),nn.LayerNorm(64),nn.GELU())
        self.attention=nn.Linear(64,1)
        self.readout=nn.Linear(128,2 if arm=="direct" else 1+len(cal))
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def forward(self,tokens):
        feat=self.project(tokens*14.)
        attn=self.attention(feat[:,1:]).softmax(1)
        context=torch.cat((feat[:,0],(attn*feat[:,1:]).sum(1)),dim=1)
        out=self.readout(context)
        grams=self.anchors[0]*torch.exp(2.7*torch.tanh(out[:,0]/2.7))
        if self.arm=="direct":
            return grams,self.anchors[1]*torch.exp(2.7*torch.tanh(out[:,1]/2.7)),None
        fractions=(self.typical+out[:,1:]).softmax(1)
        pieces=grams[:,None]*fractions
        return grams,pieces@self.density,pieces


def labels(train,names):
    with DICTIONARY.open(newline="") as stream:
        dictionary={r["ingr"]:float(r["cal/g"]) for r in csv.DictReader(stream)}
    selected={r["photo"] for r in train}
    with OFFICIAL.open(newline="") as stream:
        totals={r[0]:[float(r[2]),float(r[1])] for r in csv.reader(stream) if r[0] in selected}
    if set(totals)!=selected or min(dictionary[k] for k in names)<0:
        raise ValueError("Missing Cafe1 ingredients or meals")
    return torch.tensor([totals[r["photo"]] for r in train],dtype=torch.float32),np.asarray([dictionary[k] for k in names],np.float32)


def learn(arm,epochs,x,y,full,groups,density,fit,held):
    torch.manual_seed(SEED)
    anchors=np.median(full[fit].numpy(),axis=0)
    fractions=(y[fit]+.004)/(y[fit].sum(1,keepdim=True)+.004*y.shape[1])
    typical=fractions.mean(0).log()
    net=MealEnergy(arm,anchors,density,typical)
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.035)
    freq=Counter(groups[fit]);pr=np.array([1/np.sqrt(freq[g]) for g in groups[fit]]);pr/=pr.sum()
    rng=np.random.default_rng(SEED)
    preds={}
    for ep in range(1,max(epochs)+1):
        net.train()
        for n in range(0,len(fit),48):
            ix=rng.choice(fit,size=min(48,len(fit)-n),p=pr,replace=True)
            g,k,p=net(x[ix])
            loss=F.smooth_l1_loss(g/150.,full[ix,0]/150.,beta=.07)+F.smooth_l1_loss(k/240.,full[ix,1]/240.,beta=.07)
            if p is not None:
                share=y[ix]/y[ix].sum(1,keepdim=True).clamp_min(.01)
                loss=loss+.24*(-share*(p/g[:,None]).clamp_min(1e-8).log()).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if len(held) and ep in epochs:
            net.eval()
            with torch.inference_mode():
                pred=[torch.stack(net(x[part])[:2],dim=1).numpy() for part in np.array_split(held,(len(held)+47)//48)]
            preds[f"{arm}_{ep}"]=np.vstack(pred)
    return net,preds


def fit():
    tr,names,_,_,tokens,grams,groups=load_inputs();full,density=labels(tr,names)
    x,y=torch.from_numpy(tokens),torch.from_numpy(grams)
    torch.set_num_threads(2)
    records=[]
    for k,exclude in enumerate(read(SRC/"protocol.json")["folds"]):
        held=np.array([i for i,r in enumerate(tr) if r["validation_group"] in exclude])
        rest=np.array([i for i,r in enumerate(tr) if r["validation_group"] not in exclude])
        if set(groups[held]) & set(groups[rest]):raise ValueError("Session overlap")
        values={"median":np.tile(np.median(full[rest].numpy(),axis=0),(len(held),1))}
        for arm in ARMS:
            _,outputs=learn(arm,EPOCHS,x,y,full,groups,density,rest,held);values.update(outputs)
        for j,i in enumerate(held):
            records.append({"photo":tr[i]["photo"],"group":str(groups[i]),"grams_kcal":full[i].tolist(),"methods":{m:z[j].tolist() for m,z in values.items()}})
        print("Training fold",k,flush=True)
    write_new(OUT/"train_oof.json",records)
    error={}
    for method in records[0]["methods"]:
        res=np.array([np.abs(np.array(r["methods"][method])-r["grams_kcal"]) for r in records])
        g=np.array([r["group"] for r in records]);b=np.array([res[g==k].mean(0) for k in sorted(set(g))]).mean(0)
        error[method]={"mass_mae":float(res[:,0].mean()),"kcal_mae":float(res[:,1].mean()),"session_mass":float(b[0]),"session_kcal":float(b[1]),
                       "criterion":.5*(float(b[1])+float(res[:,1].mean()))}
    sort=lambda k:(error[k]["criterion"],error[k]["session_mass"],k)
    per_arm={a:min((k for k in error if k.startswith(a+"_")),key=sort) for a in ARMS}
    best=min(error,key=sort)
    write_new(OUT/"selection.json",{"chosen":best,"per_arm":per_arm,"oof":error,"oof_hash":digest(OUT/"train_oof.json")})
    for arm,choice in per_arm.items():
        net,_=learn(arm,[int(choice.rsplit("_",1)[1])],x,y,full,groups,density,np.arange(len(tr)),np.array([],int))
        save_file(net.eval().state_dict(),str(OUT/(arm+".safetensors")))
    write_new(OUT/"model.json",{"best":best,"per_arm":per_arm,"selection":digest(OUT/"selection.json"),"names":names,
              "training_median":np.median(full.numpy(),axis=0).tolist(),"weights":{a:digest(OUT/(a+".safetensors")) for a in ARMS}})
    print("Selected on training",best,flush=True)


def predict():
    from transformers import AutoModel
    spec=read(OUT/"model.json")
    if digest(OUT/"selection.json")!=spec["selection"]:raise ValueError("Training selection changed")
    models={}
    for arm in ARMS:
        path=OUT/(arm+".safetensors"); state=load_file(str(path))
        if digest(path)!=spec["weights"][arm]:raise ValueError("Weights changed")
        net=MealEnergy(arm,state["anchors"].numpy(),state["density"].numpy(),state["typical"])
        net.load_state_dict(state);models[arm]=net.eval()
    encoder=AutoModel.from_pretrained(DINO,local_files_only=True).eval()
    torch.set_num_threads(2)
    for role,manifest,sha_key in (("commercial",MARKET_IMAGES,"sha256"),("cafe2",CAFE/"photos.json","image_sha256")):
        rows=[]
        for r in read(manifest):
            path=ROOT/r["path"]
            if digest(path)!=r[sha_key]:raise ValueError("Image changed")
            with Image.open(path) as raw, torch.inference_mode():
                rgb=ImageOps.exif_transpose(raw).convert("RGB")
                x=torch.tensor(encode_single_rgb_batch([rgb],encoder,"cpu",validate=True),dtype=torch.float32)
                results={"median":{"grams":spec["training_median"][0],"kcal":spec["training_median"][1]}}
                for arm,net in models.items():
                    mass,cal,parts=net(x)
                    results[spec["per_arm"][arm]]={"grams":mass.item(),"kcal":cal.item()}
                    if parts is not None:
                        if abs(parts.sum().item()-mass.item())>.01 or abs((parts@net.density).item()-cal.item())>.01:
                            raise ValueError("Ingredient mass/energy accounting differs")
                        results[spec["per_arm"][arm]]["expected_grams_by_name"]=dict(zip(spec["names"],parts[0].tolist()))
            rows.append({"photo":r["photo"],"sha256":r[sha_key],"selected":spec["best"],"results":results})
        p=OUT/(role+".json");write_new(p,rows)
        write_new(OUT/(role+"_lock.json"),{"sha256":digest(p),"inputs":digest(manifest),"model":digest(OUT/"model.json"),"rows":len(rows)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("phase",choices=("freeze","fit","predict"))
    cmd=cli.parse_args().phase
    if cmd=="freeze":freeze()
    else:
        if any(digest(ROOT/p)!=h for p,h in read(OUT/"protocol.json")["hashes"].items()):raise ValueError("Energy protocol changed")
        (fit if cmd=="fit" else predict)()
