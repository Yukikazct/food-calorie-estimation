"""Predict unordered dish labels with one-to-one matches to image regions and learned queries."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_dfood_region_bags_calibration import OUT as CAL
from infer_dfood_region_bags import OUT as INCUMBENT
from prepare_named_rgb_mass import digest, read, write_new
from replay_dfood_augmented_menu import cached_views, masses_for, proposals, score as score_calibration
from score_dfood_photo_menus import main as score_development
from study_dfood_region_bags import OUT as PREVIOUS, SEED, RegionBags, data, run_fold
from study_dfood_singleton_supervision import OUT as AUXILIARY, SINGLE, single_data
from study_named_rgb_mass import priors, retrieval


OUTPUT = ROOT / "runs/dfood_set_prediction_v1"
CONFIGS = {
    "two_hidden_native": (2, False),
    "two_hidden_exemplars": (2, True),
    "four_hidden_exemplars": (4, True),
}
EPOCHS = (16, 32, 56, 80)
THRESHOLDS = (.25, .35, .45, .5, .55, .60, .65, .70)
SET_SHARES = (.5, .75, 1.)


def utc():
    return datetime.now(timezone.utc).isoformat()


def freeze(out):
    deps = [Path(__file__), Path(__file__).with_name("score_dfood_photo_menus.py"),
            Path(__file__).with_name("replay_dfood_augmented_menu.py"), PREVIOUS / "selection.json",
            PREVIOUS / "prediction_receipt.json", SINGLE / "crop_receipt.json", AUXILIARY / "train_pairs.json",
            INCUMBENT / "model.json", CAL / "freeze.json"]
    out.mkdir(parents=True, exist_ok=False)
    write_new(out/"protocol.json", {
        "created_at": utc(), "source": "https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php",
        "protocol": "Adapt DETR's unordered set loss to existing DINOv2 automatic region features. Each visible food proposal gives one label slot. "
                    "Two or four additional learned queries attend to the original image and its visible regions and may explain a dish missed by the mask detector. "
                    "A Hungarian match assigns each train dish to a unique slot; unmatched valid slots receive the no-object label with 0.25 weight. "
                    "Train from measured mixed-plate name sets, with an auxiliary native region category loss. Additional-exemplar variants include single-dish "
                    "photos and previously frozen cross-view region pairs from fitting people. All fitting choices, including any average of class probabilities "
                    "with the fixed WSDDN, depend only on four established training-group folds. Rank settings by inclusive dish gram absolute error per measured "
                    "portion, then F1, then smaller epoch/config/threshold. Use the original nine-person mass lookup on the model's predicted names. "
                    "Select exactly one challenger before reading the development and calibration sources. Seal both cohorts' predicted names and grams before "
                    "scoring either cohort. Historical development and calibration are reused. No final dishes, names, portions, or labels enter training or selection.",
        "configs":CONFIGS,"epochs":EPOCHS,"thresholds":THRESHOLDS,"weights_on_set_outputs":SET_SHARES,"seed":SEED,
        "frozen_baseline":[36,.55],"hashes":{str(p.relative_to(ROOT)):digest(p) for p in deps}})


class SetDishHead(nn.Module):
    """Each slot can claim one dish or no dish; visible and missed regions share the scene."""
    def __init__(self, labels, num_hidden):
        super().__init__()
        self.category = nn.Linear(384, labels+1)
        self.context = nn.Linear(384, labels+1)
        self.hidden_queries = nn.Parameter(torch.randn(num_hidden,384) * .02)
        self.hidden_bias = nn.Parameter(torch.randn(num_hidden,labels+1) * .10)
        self.hidden_projection = nn.Linear(384, labels+1)
        self.attention_gate = nn.Parameter(torch.zeros(num_hidden,1))
        self.context_gate = nn.Parameter(torch.zeros(labels+1))

    def forward(self, regions, mask, whole):
        scene = self.context(whole * 18)
        local = self.category(regions * 15) + self.context_gate.sigmoid() * scene[:,None]
        # A whole-image key keeps the hidden-query attention valid with no visible regions.
        keys = torch.cat((regions, whole[:,None]), dim=1)
        keymask = F.pad(mask, (0,1), value=True)
        attention = (keys @ F.normalize(self.hidden_queries,dim=-1).T * 14).masked_fill(~keymask[:,:,None], -1.e4)
        view = attention.softmax(1).transpose(1,2) @ keys
        hidden = scene[:,None] + self.hidden_bias + self.attention_gate.sigmoid() * self.hidden_projection(view * 15)
        return torch.cat((local,hidden),dim=1), F.pad(mask,(0,len(self.hidden_queries)),value=True)

    def probabilities(self, regions, mask, whole):
        values, valid = self(regions,mask,whole)
        prob = values.softmax(-1)[:,:,:-1] * valid[:,:,None]
        # Marginal dish presence from all label slots, stable when one slot dominates.
        return -torch.expm1(torch.log1p(-prob.clamp(max=1.-1.e-7)).sum(1))


def set_loss(logits, valid, targets):
    n,d,c=logits.shape
    null=c-1
    assignments=np.full((n,d), null, dtype=np.int64)
    probs=logits.log_softmax(-1)
    # For an assigned slot, replace its weighted background CE with a class CE.
    gains=(probs[:,:,:-1] - .25*probs[:,:,null,None]).detach().numpy()
    valid_idx=valid.numpy()
    for i, labels in enumerate(targets):
        slots=np.flatnonzero(valid_idx[i])
        if len(slots)<len(labels):
            raise ValueError("Insufficient proposal and latent slots for the measured training menu")
        rows,columns=linear_sum_assignment(gains[i][np.ix_(slots,labels)], maximize=True)
        assignments[i, slots[rows]]=labels[columns]
    y=torch.from_numpy(assignments)
    chosen=probs.gather(-1,y[:,:,None]).squeeze(-1)
    w=valid * torch.where(y==null,.25,1.)
    return -(chosen*w).sum()/w.sum()


def exemplars(cfg, train_rows, fit, tensors, native, extra):
    tr_people={train_rows[i]["group"] for i in fit}
    vec,groups,classes=native
    use=np.isin(groups,list(tr_people))
    source=[(vec[use],classes[use])]
    if CONFIGS[cfg][1]:
        rows, vectors, ids, pairs=extra
        use=[i for i,r in enumerate(rows) if r["group"] in tr_people and ids[i]>=0]
        fit_rows=set(fit.tolist())
        matches=[r for r in pairs if r["train_idx"] in fit_rows]
        paired_vec=torch.stack([tensors[0][p["train_idx"],p["region_pos"]] for p in matches])
        paired_y=ids[[p["single_idx"] for p in matches]]
        source.append((torch.cat([vectors[use],paired_vec]),torch.cat([ids[use],paired_y])))
    return source


def train_head(cfg, train_rows, fit, evaluate, tensors, native, extra, epochs):
    regions,mask,whole,y=tensors
    by_row=[np.flatnonzero(r) for r in y.numpy()]
    people=Counter(train_rows[i]["group"] for i in fit)
    proportions=np.asarray([1./people[train_rows[i]["group"]] for i in fit]); proportions/=proportions.sum()
    sources=exemplars(cfg,train_rows,fit,tensors,native,extra)
    rng=np.random.default_rng(SEED)
    aux_rng=np.random.default_rng(SEED+10)
    torch.manual_seed(SEED)
    model=SetDishHead(y.shape[1], CONFIGS[cfg][0])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.025)
    def sample_aux():
        inputs,labels=[],[]
        for vec, target in sources:
            ix=aux_rng.choice(len(vec),size=64//len(sources))
            inputs.append(vec[ix]);labels.append(target[ix])
        return F.cross_entropy(model.category(torch.cat(inputs)*15),torch.cat(labels))
    # Initialize the visible-slot classifier with actually named fitting dish regions.
    for _ in range(32):
        loss=sample_aux()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    supported=y[fit].any(dim=0).numpy().astype(bool)
    output={}
    for epoch in range(1,max(epochs)+1):
        for start in range(0,len(fit),40):
            batch=rng.choice(fit,size=min(40,len(fit)-start),replace=True,p=proportions)
            logits,valid=model(regions[batch],mask[batch],whole[batch])
            loss=set_loss(logits,valid,[by_row[i] for i in batch])+.30*sample_aux()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if epoch in epochs:
            with torch.inference_mode():
                prob=model.probabilities(regions[evaluate],mask[evaluate],whole[evaluate]).numpy()
                prob[:,~supported]=0.
                output[epoch]=prob
    return output,model.eval()


def quality(total):
    err,den,hits,reported=total
    return (float(err/den),float(-2*hits/(den+reported)))


def training(out):
    manifest=read(out/"protocol.json")
    if any(digest(ROOT/p)!=v for p,v in manifest["hashes"].items()):
        raise ValueError("Study inputs changed")
    torch.set_num_threads(2)
    tr,dev,codes,grams,whole,folds,tensors,native=data()
    extra=(*single_data(codes),read(AUXILIARY/"train_pairs.json"))
    scores=defaultdict(lambda:np.zeros(4))
    control_total=np.zeros(4)
    def sums(present,estimated,truth):
        return np.array([np.abs(present*estimated-truth).sum(),(truth>0).sum(),np.count_nonzero(present&(truth>0)),present.sum()])
    for fold,held in enumerate(folds):
        fit=np.asarray([i for i,r in enumerate(tr) if r["validation_group"] not in held])
        check=np.asarray([i for i,r in enumerate(tr) if r["validation_group"] in held])
        truth=grams[check]
        if {tr[i]["group"] for i in fit}&{tr[i]["group"] for i in check}:
            raise ValueError("A fitting person's images cross the held group")
        weights=retrieval(whole[:,None],grams,tr+dev,fit,check,priors(grams,fit))["nearest_9"]
        base=run_fold(tr,fit,check,tensors,native,True,[36])[36]
        control_total+=sums(base>=.55,weights,truth)
        for cfg in CONFIGS:
            estimates,_=train_head(cfg,tr,fit,check,tensors,native,extra,EPOCHS)
            for epoch,prob in estimates.items():
                for share in SET_SHARES:
                    joint = share*prob+(1-share)*base
                    for threshold in THRESHOLDS:
                        key=(cfg,epoch,share,threshold)
                        scores[key]+=sums(joint>=threshold,weights,truth)
        print("finished",fold+1,"training folds",flush=True)
    baseline=read(PREVIOUS/"selection.json")["train_fold_error_g_per_true_portion"]
    if abs(quality(control_total)[0]-baseline)>1.e-5:
        raise ValueError("Training baseline did not reproduce")
    def rank(k):
        return (*quality(scores[k]),k[1],k[0],k[2],k[3])
    chosen=min(scores,key=rank)
    by_config={a:min([k for k in scores if k[0]==a],key=rank) for a in CONFIGS}
    selection={"utc":utc(),"selected":chosen,"selected_training_error_g_and_negative_f1":quality(scores[chosen]),
               "config":by_config,"incumbent_training_error_g":baseline,
               "folds":folds,"grid":[{"parameters":k,"gram_per_true_portion":quality(v)[0],"f1":-quality(v)[1],"counts":v.tolist()} for k,v in scores.items()]}
    write_new(out/"selection.json",selection)
    fit=np.arange(len(tr));check=np.arange(len(tr),len(tr)+len(dev))
    _,model=train_head(chosen[0],tr,fit,check,tensors,native,extra,[chosen[1]])
    save_file(model.state_dict(),str(out/"head.safetensors"))
    write_new(out/"model.json",{"utc":utc(),"head_sha256":digest(out/"head.safetensors"),"protocol_sha256":digest(out/"protocol.json"),
              "selection_sha256":digest(out/"selection.json"),"codes":codes,"settings":chosen,"fitting_meals":len(tr),
              "fitting_people":len({r["group"] for r in tr}),"input":"square-padded automatic regions and whole-image DINOv2, same-dish person-balanced retrieval",
              "base_sha256":digest(INCUMBENT/"head.safetensors"),"gallery_sha256":digest(INCUMBENT/"references.npz")})
    print("selected",chosen,"training",quality(scores[chosen]),"baseline",baseline,flush=True)


def load_models(out):
    spec=read(out/"model.json")
    assets={out/"head.safetensors":spec["head_sha256"],INCUMBENT/"head.safetensors":spec["base_sha256"],
            INCUMBENT/"references.npz":spec["gallery_sha256"],out/"selection.json":spec["selection_sha256"]}
    if any(digest(p)!=v for p,v in assets.items()):
        raise ValueError("Frozen inference assets changed")
    cfg,_,mix,threshold=spec["settings"]
    net=SetDishHead(len(spec["codes"]),CONFIGS[cfg][0]); net.load_state_dict(load_file(str(out/"head.safetensors")))
    base=RegionBags(len(spec["codes"]));base.load_state_dict(load_file(str(INCUMBENT/"head.safetensors")))
    return spec,net.eval(),base.eval(),mix,threshold


@torch.inference_mode()
def estimate(out,regions,mask,whole):
    spec,net,base,share,threshold=load_models(out)
    base_prob=base(regions,mask,whole).sigmoid().numpy()
    set_prob=net.probabilities(regions,mask,whole).numpy()
    codes, grams=masses_for(whole)
    if list(codes)!=spec["codes"]:
        raise ValueError("Dish label order changed")
    return codes,grams,base_prob,share*set_prob+(1-share)*base_prob,threshold


def predict(out):
    tr,dev,_,_,_,_,tensors,_=data()
    cal,cr,cm,cw=cached_views()
    for label,rows,features,reference in (
        ("development",dev,tuple(x[len(tr):] for x in tensors[:3]),PREVIOUS),
        ("calibration",cal,(cr,cm,cw),CAL)):
        directory=out/label
        directory.mkdir()
        codes,grams,base,net,threshold=estimate(out,*features)
        old={r["photo"]:r["suggestions"]["region_bags"] for r in read(reference/"predictions.json")}
        records=[]
        for i,row in enumerate(rows):
            active=row.get("plate_bbox",True) is not None
            incumbent=proposals(codes,grams[i],base[i],.55) if active else []
            previous=old[row["photo"]]
            if [(r["food_id"],r["estimated_g"]) for r in incumbent]!=[(r["food_id"],r["estimated_g"]) for r in previous]:
                raise ValueError("Frozen control did not reproduce")
            records.append({"person":row["group"],"meal":row["meal"],"photo":row["photo"],
                            "suggestions":{"incumbent":previous,"set_prediction":proposals(codes,grams[i],net[i],threshold) if active else []}})
        write_new(directory/"predictions.json",records)
        write_new(directory/"prediction_receipt.json",{"sha256":digest(directory/"predictions.json"),"model":digest(out/"model.json")})
    write_new(out/"both_locked.json",{s:digest(out/s/"predictions.json") for s in ("development","calibration")})


def score(out):
    both=read(out/"both_locked.json")
    if any(digest(out/s/"predictions.json")!=v for s,v in both.items()):
        raise ValueError("A prediction changed before scoring")
    score_development(out/"development")
    score_calibration(out/"calibration")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("freeze","train","predict","score"))
    cli.add_argument("--output",type=Path,default=OUTPUT)
    args=cli.parse_args()
    {"freeze":freeze,"train":training,"predict":predict,"score":score}[args.step](args.output)
