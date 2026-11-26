"""Train guided and unguided RGB-only named-ingredient portion heads on Cafe1."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import save_file, load_file
import torch
from torch import nn
from torch.nn import functional as F

from prepare_named_rgb_mass import ROOT, digest, read, write_new
from prepare_nutrition5k_privileged_depth import OUT, TRAIN
from study_named_rgb_mass import additions
from study_nutrition5k_named_mass_share import SEED, PortionModel, masks, typical, rankings
from study_nutrition5k_single_rgb_mass import OUT as BASE, SRC, choose, load_inputs

EPOCHS = (10, 25)
ARMS = {"rgb_geometry":0., "depth_guided":.13}


class GeometryPortions(PortionModel):
    def __init__(self, base):
        super().__init__(base, np.full_like(base,.12), 197., False)
        self.height = nn.Sequential(nn.Linear(384,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,1))
        self.scale = nn.Parameter(torch.zeros(len(base)))
        y,x = torch.meshgrid(torch.linspace(-1,1,8),torch.linspace(-1,1,8),indexing="ij")
        self.register_buffer("view_mask", ((x*x+y*y)<1).flatten().float())

    def forward(self, x):
        point,_,_,loc = super().forward(x)
        height = F.softplus(self.height(x[:,1:]*14.).squeeze(-1)) * 2.
        # Within a name's attention map, average predicted relief above the fixed camera plane.
        area = (loc-1.).sigmoid()*self.view_mask[None,:,None]
        relative = (area*height[:,:,None]).sum(1) / area.sum(1).clamp_min(.01)
        result = point * ((relative+.5)/2.).log().clamp(-2,2).mul(self.scale.tanh()).exp()
        return result, loc, height


def freeze():
    sources = (Path(__file__), TRAIN, SRC/"protocol.json", BASE/"features.json", BASE/"selection.json",
               OUT/"depth_protocol.json", ROOT/"scripts/study_nutrition5k_named_mass_share.py", ROOT/"scripts/study_named_rgb_mass.py")
    write_new(OUT/"study_protocol.json", {"purpose":"Predict grams per user-specified ingredient from a single RGB and its name. Camera depth is privileged training information only. Preserve 1873 admitted Cafe1 training images and the four fixed capture/near-duplicate folds. No final-role identifiers, weights, list of co-ingredients, total, crop, masks, rank or measured depth may enter RGB inference.",
        "reference":"RGB feature hallucination through paired depth supervision, adapted from Hoffman et al., Learning with Side Information through Modality Hallucination, CVPR 2016; the reference plane and PNG units are the Nutrition5k acquisition rig's approximations.",
        "links":["https://openaccess.thecvf.com/content_cvpr_2016/html/Hoffman_Learning_With_Side_CVPR_2016_paper.html","https://github.com/google-research-datasets/Nutrition5k"],
        "arms":ARMS, "epochs":EPOCHS, "controls":"Frozen independently corrected direct_10 and the exact same new height architecture with auxiliary depth loss zero. The latter and guided model have identical initialization, training images, order, ordinary patch/increment losses and number of updates.",
        "selection":"Use the prior predeclared training objective .5 heaviest-ingredient session-equal MAE + .5 session-equal MAE over all three. Include direct_10 in selection; retain best experimental head for a descriptive fixed-ablation comparison even if not selected. Open-source Food-R1 and historical 90 cannot select an epoch, model or threshold. Report conditional MAE in grams and same-source weight-induced kcal.",
        "evaluation":"After locking training choices and weights, compare all three frozen arms on historical 30 single RGBs and three names each. No new Cafe2 or side role performance will select these methods. Cross-source transfer, if undertaken, needs a separate preregistered input cohort and no evaluation-driven parameter changes.",
        "hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources}})
    

def train_one(arm, epochs, tr, names, x, y, groups, heights, valid, fit, held):
    torch.manual_seed(SEED)
    prior, _ = typical(y[fit],groups[fit])
    model = GeometryPortions(prior)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.04)
    truth, tokens = torch.from_numpy(y), torch.from_numpy(x)
    present, top3, heavy = (torch.from_numpy(v) for v in masks(y))
    count = Counter(groups[fit])
    weights = np.array([1/np.sqrt(count[g]) for g in groups[fit]])
    guides = additions(fit,tr,x,{k:i for i,k in enumerate(names)})
    rng = np.random.default_rng(SEED)
    predictions = {}
    for epoch in range(1,max(epochs)+1):
        model.train()
        for n in range(0,len(fit),48):
            ix = rng.choice(fit,size=min(48,len(fit)-n),replace=True,p=weights/weights.sum())
            pred,attn,height = model(tokens[ix])
            actual = truth[ix]
            err = F.smooth_l1_loss(pred,actual,beta=8,reduction="none")/70.
            p,t,h = present[ix],top3[ix],heavy[ix]
            available = h.any(1)
            loss = .2*((err*p).sum(1)/p.sum(1).clamp_min(1)).mean()
            if available.any():
                loss = loss+.4*(err*t)[available].sum(1).mean()/3+.4*(err*h)[available].sum(1).mean()
            guided = [b for b,i in enumerate(ix) if i in guides]
            if guided:
                class_ids = [guides[ix[b]][0] for b in guided]
                target = torch.from_numpy(np.stack([guides[ix[b]][1] for b in guided]))
                loss = loss + .045*(-target*attn[guided,:,class_ids].log_softmax(-1)).sum(1).mean()
            if ARMS[arm] and valid[ix].any():
                pixels = valid[ix]
                loss = loss + ARMS[arm]*F.smooth_l1_loss(height[pixels],heights[ix][pixels],beta=.7)/3.
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
        if len(held) and epoch in epochs:
            model.eval()
            with torch.inference_mode():
                blocks = [model(tokens[ids])[0].numpy() for ids in np.array_split(held,(len(held)+47)//48)]
            result = np.vstack(blocks)
            missing = ~(y[fit] > 0).any(axis=0)
            result[:,missing] = prior[missing]
            predictions[f"{arm}_{epoch}"] = result
    return model.eval(), predictions


def fit():
    protocol = read(OUT/"study_protocol.json")
    if any(digest(ROOT/p)!=h for p,h in protocol["hashes"].items()):
        raise ValueError("Training recipe changed")
    if digest(OUT/"height_targets.npz")!=read(OUT/"depth_receipt.json")["targets"]:
        raise ValueError("Training depth targets changed")
    train,names,ids,_,x,y,groups = load_inputs()
    with np.load(OUT/"height_targets.npz",allow_pickle=False) as depth:
        height, valid = torch.from_numpy(depth["height_cm"]),torch.from_numpy(depth["valid"])
    if height.shape != (len(train),64) or valid.shape != height.shape:
        raise ValueError("Depth and RGB training grid mismatch")
    torch.set_num_threads(3)
    paths = []
    for k,exclude in enumerate(read(SRC/"protocol.json")["folds"]):
        path = OUT/f"fold_{k}.json"
        paths.append(path)
        if path.exists():
            continue
        held = np.array([i for i,r in enumerate(train) if r["validation_group"] in exclude])
        fit_ids = np.array([i for i,r in enumerate(train) if r["validation_group"] not in exclude])
        if set(groups[fit_ids]) & set(groups[held]):
            raise ValueError("A capture session crosses the training fold")
        methods = {}
        for arm in ARMS:
            _, pred = train_one(arm,EPOCHS,train,names,x,y,groups,height,valid,fit_ids,held)
            methods.update(pred)
        old = {(r["idx"],r["name"]):r["values"]["direct_10"] for r in read(BASE/f"fold_{k}.json")["records"]}
        which = {v:i for i,v in enumerate(held)}
        records = [{"idx":i,"group":str(groups[i]),"name":name,"rank":rank,"grams":train[i]["grams"][name],
                    "values":{"direct_10":old[i,name], **{m:float(z[which[i],ids[name]]) for m,z in methods.items()}}}
                   for i,name,rank in rankings(train,held)]
        write_new(path, {"records":records,"fitting":len(fit_ids),"held":len(held)})
        print("Training fold", k, "complete",flush=True)
    best,stats = choose([r for p in paths for r in read(p)["records"]])
    selected = {arm:min((k for k in stats if k.startswith(arm+"_")), key=lambda k:(stats[k]["criterion"],stats[k]["rank"]["0"]["mae"],k)) for arm in ARMS}
    write_new(OUT/"selection.json",{"best":best,"per_arm":selected,"oof":stats,"source_sha256":[digest(p) for p in paths]})
    for arm,key in selected.items():
        model,_ = train_one(arm,[int(key.rsplit("_",1)[1])],train,names,x,y,groups,height,valid,np.arange(len(train)),np.array([],int))
        save_file(model.state_dict(),str(OUT/(arm+".safetensors")))
    write_new(OUT/"model.json",{"best":best,"names":names,"per_arm":selected,"selection_sha256":digest(OUT/"selection.json"),
              "weights":{a:digest(OUT/(a+".safetensors")) for a in ARMS}})
    print("Selected",best,selected,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","fit"))
    (freeze if parser.parse_args().phase=="freeze" else fit)()
