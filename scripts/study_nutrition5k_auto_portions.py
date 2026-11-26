"""Train an RGB-only ingredient detector and portion head with all weighed ingredients included."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import DINO, digest,read,write_new
from study_nutrition5k_single_rgb_mass import OUT as TOKENS, SRC,load_inputs
from study_named_rgb_mass import priors

OUT=ROOT/"runs/nutrition5k_automatic_ingredients_v1"
SEED=20261126
ARMS=("whole_bce","patch_bce","patch_asymmetric")
EPOCHS=(8,18,36)
THRESHOLDS=(.15,.25,.35,.45,.55,.65,.75,.85)


def freeze():
    paths=(Path(__file__),SRC/"train.json",SRC/"protocol.json",TOKENS/"features.json",DINO/"model.safetensors",
           ROOT/"foodcal/dino_patch_features.py")
    OUT.mkdir(exist_ok=False)
    write_new(OUT/"protocol.json",{"input":"One RGB photograph. No target names, native dish count, weights, totals, masks or reference objects. "
              "Use all positive official ingredient grams across each of 1873 Cafe1 training photos in the four frozen source/near-copy-separated folds. "
              "Train a 190-way presence model sharing an image representation with a conditional positive mass regressor for each name. "
              "Control uses the global token alone. Local variants use a learned 8x8 soft spatial attention per name. "
              "Compare ordinary BCE and the Ridnik et al. asymmetric multilabel loss (positive gamma 0, negative gamma 4, margin .05). "
              "Select model, epoch and global decision threshold by sum absolute per-name grams over all measured ingredients, including missed and extra ingredients; "
              "tie-break by micro F1. Use training only for all fitting and selection. Always report the empty-list gram error and each train-selected ablation. "
              "Report all automatically suggested ingredients with positive grams, including condiments and ingredients lacking a visible surface. "
              "The frozen model can then be assessed from raw input on Cafe2 outside the Cafe1 training environment. "
              "An unfindable name outside training vocabulary always counts as missed in evaluation.",
              "sources":["https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html",
                         "https://github.com/google-research-datasets/Nutrition5k"],
              "arms":ARMS,"epochs":EPOCHS,"thresholds":THRESHOLDS,"seed":SEED,
              "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in paths}})


class IngredientPortions(nn.Module):
    def __init__(self, typical, with_patches):
        super().__init__()
        count=len(typical)
        self.register_buffer("typical",torch.as_tensor(typical,dtype=torch.float32))
        self.with_patches=with_patches
        self.global_features=nn.Sequential(nn.Linear(384,96),nn.LayerNorm(96),nn.GELU())
        self.detection=nn.Linear(96,count)
        self.mass=nn.Linear(96,count)
        nn.init.zeros_(self.mass.weight)
        nn.init.zeros_(self.mass.bias)
        if with_patches:
            self.local_features=nn.Linear(384,48)
            self.attention=nn.Linear(48,count)
            self.local_presence=nn.Parameter(torch.zeros(count,48))
            self.local_mass=nn.Parameter(torch.zeros(count,48))

    def forward(self,x):
        full=self.global_features(x[:,0]*14.)
        logits=self.detection(full)
        log_delta=self.mass(full)
        if self.with_patches:
            values=self.local_features(x[:,1:]*14.).tanh()
            attention=self.attention(values).softmax(dim=1)
            local=torch.bmm(attention.transpose(1,2),values)
            logits=logits+(local*self.local_presence).sum(-1)
            log_delta=log_delta+(local*self.local_mass).sum(-1)
        return logits,self.typical*(2.5*(log_delta/2.5).tanh()).exp()


def train_model(arm,epochs,fit,check,tokens,grams,groups):
    torch.manual_seed(SEED)
    base=priors(grams.numpy(),fit)
    model=IngredientPortions(base,arm!="whole_bce")
    y=grams[fit]
    with torch.no_grad():
        model.detection.bias.copy_(torch.logit(((y>0).sum(0)+.5)/(len(y)+1)))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    rng=np.random.default_rng(SEED)
    n_per=Counter(groups[i] for i in fit)
    weights=np.array([1/np.sqrt(n_per[groups[i]]) for i in fit])
    weights/=weights.sum()
    unseen=~(y>0).any(0)
    predictions={}
    for epoch in range(1,max(epochs)+1):
        model.train()
        for start in range(0,len(fit),48):
            batch=rng.choice(fit,size=min(48,len(fit)-start),replace=True,p=weights)
            actual=grams[batch]
            positive=actual>0
            logits,mass=model(tokens[batch])
            if arm=="patch_asymmetric":
                pp=logits.sigmoid()
                pn=(1.-pp+.05).clamp(max=1.)
                loss=torch.where(positive,-torch.log(pp.clamp_min(1.e-7)),-(1.-pn).detach().pow(4)*pn.clamp_min(1.e-7).log()).mean()
            else:
                loss=F.binary_cross_entropy_with_logits(logits,positive.float())
            # The common denominator keeps absolute errors in grams meaningful across ingredients.
            absolute=F.smooth_l1_loss(mass[positive]/40.,actual[positive]/40.,beta=.25)
            loss=loss + .07*absolute
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if epoch in epochs and len(check):
            with torch.inference_mode():
                blocks=[model.eval()(tokens[idx]) for idx in np.array_split(check,max(1,(len(check)+31)//32))]
                scores=torch.cat([z[0].sigmoid() for z in blocks]);scores[:,unseen]=0
                predictions[epoch]=(scores.numpy(),torch.cat([z[1] for z in blocks]).numpy())
    return model.eval(),predictions


def train():
    spec=read(OUT/"protocol.json")
    if any(digest(ROOT/p)!=h for p,h in spec["source_sha256"].items()):
        raise ValueError("Training recipe changed")
    torch.set_num_threads(2)
    rows,names,_,_,vectors,g,groups=load_inputs()
    x=torch.from_numpy(vectors);y=torch.from_numpy(g)
    agg=defaultdict(lambda:np.zeros(4));empty=0.;den=0
    folds=read(SRC/"protocol.json")["folds"]
    for fold,held in enumerate(folds):
        fit=np.array([i for i,r in enumerate(rows) if r["validation_group"] not in held])
        check=np.array([i for i,r in enumerate(rows) if r["validation_group"] in held])
        if set(groups[fit]) & set(groups[check]):
            raise ValueError("Capture sessions overlap")
        actual=g[check];present=actual>0
        for arm in ARMS:
            _,result=train_model(arm,EPOCHS,fit,check,x,y,groups)
            for epoch,(scores,mass) in result.items():
                for threshold in THRESHOLDS:
                    selected=scores>=threshold
                    agg[(arm,epoch,threshold)] += [np.abs(selected*mass-actual).sum(),present.sum(),
                                                   (selected & present).sum(),selected.sum()]
            print("Training fold",fold,"completed",arm,flush=True)
        empty+=float(actual.sum());den+=np.count_nonzero(actual)
    def order(k):
        err,n,hit,p=agg[k]
        return err/n,-2*hit/(n+p),k
    per_arm={arm:min((k for k in agg if k[0]==arm),key=order) for arm in ARMS}
    best=min(agg,key=order)
    write_new(OUT/"selection.json",{"best":list(best),"best_by_arm":per_arm,"training_empty_g":empty/den,"training_portions":int(den),
                                    "grid":[{"setting":list(k),"inclusive_error_g":order(k)[0],"micro_f1":-order(k)[1]} for k in agg]})
    for arm,(_,epoch,t) in per_arm.items():
        model,_=train_model(arm,[epoch],np.arange(len(rows)),np.array([],int),x,y,groups)
        save_file(model.state_dict(),str(OUT/(arm+".safetensors")))
    write_new(OUT/"model.json",{"names":names,"chosen":list(best),"settings":per_arm,"source_sha256":digest(OUT/"protocol.json"),
              "selection_sha256":digest(OUT/"selection.json"),"weights":{arm:digest(OUT/(arm+".safetensors")) for arm in ARMS}})
    print("Frozen automatic ingredient estimator",best,"training",order(best)[:2],flush=True)


def load_models(all_arms=False):
    meta=read(OUT/"model.json")
    if digest(OUT/"selection.json")!=meta["selection_sha256"] or digest(OUT/"protocol.json")!=meta["source_sha256"]:
        raise ValueError("Model selection changed")
    models={}
    names=meta["names"]
    for arm in (ARMS if all_arms else (meta["chosen"][0],)):
        path=OUT/(arm+".safetensors")
        if digest(path)!=meta["weights"][arm]:
            raise ValueError("Model checkpoint changed")
        model=IngredientPortions(np.ones(len(names)),arm!="whole_bce")
        model.load_state_dict(load_file(str(path)),strict=True)
        models[arm]=(model.eval(),meta["settings"][arm][2])
    encoder=AutoModel.from_pretrained(DINO,local_files_only=True).eval()
    return names,models,encoder


@torch.inference_mode()
def infer(image,names,models,encoder):
    x=torch.tensor(encode_single_rgb_batch([image],encoder,"cpu",validate=True),dtype=torch.float32)
    out={}
    for arm,(model,t) in models.items():
        logits,mass=model(x)
        scores=logits[0].sigmoid().numpy(); values=mass[0].numpy()
        out[arm]=[{"name":names[j],"estimated_g":float(values[j]),"score":float(scores[j])} for j in np.argsort(-scores,kind="stable") if scores[j]>=t]
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train","predict"));parser.add_argument("image",type=Path,nargs="?")
    args=parser.parse_args()
    if args.phase=="freeze": freeze()
    elif args.phase=="train": train()
    else:
        import json
        if not args.image: parser.error("predict requires a local RGB image")
        torch.set_num_threads(2)
        names,models,encoder=load_models()
        with Image.open(args.image) as raw: predictions=infer(ImageOps.exif_transpose(raw).convert("RGB"),names,models,encoder)
        print(json.dumps({"suggestions":next(iter(predictions.values())),"confirmation_required":True},ensure_ascii=False,indent=2))
