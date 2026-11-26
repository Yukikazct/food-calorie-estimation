"""Estimate known ingredient grams with train-only total supervision and mass-conserving ingredient shares."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.linalg import solve
import torch
from torch import nn
from torch.nn import functional as F

from prepare_named_rgb_mass import DINO, OUT as NAMED, QUERY, ROOT, digest, read, write_new
from study_named_rgb_mass import additions,load_data

SRC=NAMED/'nutrition5k'; OUT=ROOT/'runs/nutrition5k_named_mass_share_v1'
OFFICIAL=ROOT/'runs/food_r1_official_mlx_bf16_v1'; SEED=261127; CHECKS=(10,30); BATCH=48


def stamp(): return datetime.now(timezone.utc).isoformat()


def freeze():
    proto=read(SRC/'protocol.json')
    assert proto['train_photos']==1873 and proto['query_photos']==30
    paths=[Path(__file__),SRC/'train.json',SRC/'query.json',SRC/'protocol.json',SRC/'feature_receipt.json',SRC/'fitting/protocol.json',SRC/'fitting/selection.json',
           SRC/'fitting/predictions.json',SRC/'fitting/prediction_receipt.json',DINO/'model.safetensors',OFFICIAL/'protocol.json',OFFICIAL/'predictions.jsonl',
           ROOT/'scripts/study_named_rgb_mass.py',ROOT/'scripts/prepare_named_rgb_mass.py',*[SRC/f'fitting/fold_{i}.json' for i in range(4)]]
    OUT.mkdir(exist_ok=False)
    write_new(OUT/'protocol.json',{'utc':stamp(),'goal':'Reduce error on the most massive ingredient identified only by name, while preserving accuracy across the three heaviest in each dish. No rank, other names, camera metadata, known total, depth, secondary images or true masks supplied at inference.',
        'split':'Use all 1873 verified official train photos, 120 capture sessions, 59 linked session/near-image groups. Preserve the four established grouped folds including the very large transitive near-image block. Known 30-photo/90-query benchmark was previously reported. Never use its labels for candidate selection. The historical fixed query selection is weight-ranked; its rank is available only during scoring.',
        'objective':'Preselect one method using .5 * training out-of-fold participant/session-equal MAE on rank 1 + .5 * session-equal MAE on ranks 1-3. Report all positions including potential tradeoffs. Ties by all-rank micro MAE, then method. All losses in grams use actual numeric weights during training. No model chosen from the reported historical benchmark.',
        'geometric_idea':'Soft ingredient-specific attention over a single 8x8 DINOv2 patch grid learns a spatial descriptor and occupied area. The share model predicts whole mass from image CLS, then a separate positive fraction conditional on each queried name. Training additionally penalizes the sum of fractions on the true training menu away from one. During inference each name is processed without giving the system a menu or a rank.',
        'training_auxiliary':'Use precise source-prefix/unchanged-grams single-addition pairs only inside the current training fold to guide within-image patch attention; never use the earlier frame at inference. Compare with otherwise identical direct grams architecture, a name-only weighted median and same-name image kernel regression, and the existing trained pool_24.',
        'kernel':'Same-name entries among top three in multi-ingredient training dishes; per-session normalization, weighted median prior and nonlinear RBF on frozen CLS cosine distances (width=training median pair distance), two fixed ridge values .05 and .5. Report range-clipped predictions 1–1000 g.',
        'neural':'Two variants direct grams relative to target typical grams, or image total x target share. One seed, 48 photos per batch, one draw per train photo/epoch, equal session sampling by inverse square root of session count, fixed 10 and 30 epochs. Loss balances heavy rank 1, other rank 1-3, and all known names; absolute grams, shared training scale and patch-increment loss. Unknown train names use train-only generic prior.',
        'evaluation':'One paired error per name. Report conditional per-rank MAE, across 90, kcal due to grams, and 95% paired bootstrap by 30 capture sessions at 10000 draws seed 261127. Frozen previous Food-R1 BF16, pool_24 and ordinary name medians as comparators. No final-set model selection or product integration.',
        'leakage':'Only local frozen DINOv2-S descriptors pretrained on LVD-142M are used. No upstream Nutrition5k-supervised DPF or other mass checkpoints; unlisted web pretraining overlap cannot be excluded. Food-R1 third-party training data are not independently auditable for this benchmark.',
        'inputs_sha256':{str(p.relative_to(ROOT)):digest(p) for p in paths}})


def masks(y):
    pos=y>0; multi=pos.sum(1)>=3; order=np.argsort(-y,axis=1,kind='stable'); t=np.zeros(y.shape,dtype=bool);h=t.copy()
    ix=np.flatnonzero(multi); t[ix[:,None],order[ix,:3]]=True; h[ix,order[ix,0]]=True
    return pos,t,h


def median_weighted(values,weights):
    order=np.argsort(values,kind='stable'); cum=weights[order].cumsum();return float(values[order[np.searchsorted(cum,.5*cum[-1])]])


def typical(y,groups):
    pos,top,heavy=masks(y); freq=Counter(groups);weights=np.asarray([1/math.sqrt(freq[g]) for g in groups]); tot=y.sum(1)
    base=np.zeros(y.shape[1]); frac=base.copy()
    for j in range(y.shape[1]):
        take=pos[:,j]; w=weights*(.10*pos[:,j]+top[:,j]+2*heavy[:,j])
        if take.any():
            base[j]=median_weighted(y[take,j],w[take]);frac[j]=median_weighted(y[take,j]/tot[take],w[take]);
        else:base[j]=np.median(y[y>0]);frac[j]=.12
    return base.astype('float32'),np.clip(frac,.002,.95).astype('float32')


def kernel_predictions(whole,grams,fit,test,people,prior):
    y=grams[fit];_,top,heavy=masks(y);n=len(test)
    out={f'named_kernel_{a}':np.tile(prior,(n,1)) for a in (.05,.5)}
    for col in range(y.shape[1]):
        eligible=np.flatnonzero(top[:,col]);
        if len(eligible)<4:continue
        i=fit[eligible];train=whole[i].astype('float64'); dist=np.maximum(0.,1-train@train.T);width=max(.025,float(np.median(dist)))
        k=np.exp(-dist/width);query=np.exp(-np.maximum(0.,1-whole[test].astype('float64')@train.T)/width)
        freq=Counter(people[i]);w=np.asarray([(1+2*he)/math.sqrt(freq[g]) for g,he in zip(people[i],heavy[eligible,col])]);w/=w.mean()
        offset=prior[col];values=y[eligible,col]-offset
        for a in (.05,.5):
            coef=solve(k+np.diag(a/w),values,assume_a='sym')
            out[f'named_kernel_{a}'][:,col]=np.clip(offset+query@coef,1,1000)
    return out


class PortionModel(nn.Module):
    def __init__(self,base,fractions,total,use_total):
        super().__init__();n=len(base);self.use_total=use_total
        self.local=nn.Linear(384,32);self.embedding=nn.Parameter(torch.randn(n,32)*.15)
        self.value=nn.Linear(384,24);self.readout=nn.Parameter(torch.zeros(n,24))
        self.context=nn.Sequential(nn.Linear(384,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,n))
        self.mass=nn.Sequential(nn.Linear(384,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
        nn.init.zeros_(self.mass[-1].weight);nn.init.zeros_(self.mass[-1].bias)
        self.register_buffer('base',torch.tensor(base));self.register_buffer('frac',torch.logit(torch.tensor(fractions)));self.total_anchor=float(total)
        self.strength=nn.Parameter(torch.tensor(.3))

    def forward(self,x):
        patch=x[:,1:]*14;cls=x[:,0]*14
        score=5*(F.normalize(self.local(patch),dim=-1) @ F.normalize(self.embedding,dim=-1).T)
        area=(score-1).sigmoid().mean(1)
        region=score.softmax(1).transpose(1,2) @ self.value(patch).tanh()
        signal=self.context(cls)+(region*self.readout).sum(-1)+self.strength*(area/.28).clamp_min(.01).log()
        total=self.total_anchor*torch.exp(2.8*torch.tanh(self.mass(cls)/2.8))
        shares=torch.sigmoid(self.frac+signal)
        estimate=total*shares if self.use_total else self.base*torch.exp(3.5*torch.tanh(signal/3.5))
        return estimate,total[:,0],shares,score


def train_net(tokens,grams,train_rows,fit,test,people,base,frac,use_total,names,device,epochs):
    torch.manual_seed(SEED);net=PortionModel(base,frac,np.median(grams[fit].sum(1)),use_total).to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.04)
    pos,top,heavy=masks(grams); known=np.any(grams[fit]>0,axis=0)
    g=torch.tensor(grams,device=device);masks_t=[torch.tensor(a,device=device) for a in (pos,top,heavy)]
    tok=torch.from_numpy(tokens).to(device);rng=np.random.default_rng(SEED);freq=Counter(people[fit]);w=np.array([1/math.sqrt(freq[k]) for k in people[fit]]);w/=w.sum()
    guides=additions(fit,train_rows,tokens,{name:j for j,name in enumerate(names)})
    out={}
    for epoch in range(1,max(epochs)+1):
        net.train()
        for k in range(0,len(fit),BATCH):
            ix=rng.choice(fit,size=min(BATCH,len(fit)-k),replace=True,p=w); pred,total,share,loc=net(tok[ix]); gt=g[ix];mask,top3,h=[t[ix] for t in masks_t]
            err=F.smooth_l1_loss(pred,gt,beta=8.,reduction='none')/70.
            valid=h.any(1);loss=.2*((err*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
            if valid.any():loss=loss+.4*(err*top3)[valid].sum(1).mean()/3+.4*(err*h)[valid].sum(1).mean()
            if use_total:
                loss=loss+.25*F.smooth_l1_loss(total,gt.sum(1),beta=12.)/140.+.25*F.smooth_l1_loss((share*mask).sum(1),torch.ones_like(total),beta=.1)
            rows=[j for j,i in enumerate(ix) if i in guides]
            if rows:
                cols=[guides[ix[j]][0] for j in rows]; guide=torch.from_numpy(np.stack([guides[ix[j]][1] for j in rows])).to(device)
                loss=loss+.045*(-guide*loc[rows,:,cols].log_softmax(-1)).sum(1).mean()
            optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);optim.step()
        if epoch in epochs:
            net.eval();blocks=[]
            with torch.inference_mode():
                for a in range(0,len(test),BATCH):blocks.append(net(tok[test[a:a+BATCH]])[0].cpu().numpy())
            value=np.vstack(blocks); value[:,~known]=base[~known];out[('share' if use_total else 'direct')+f'_{epoch}']=value
    return out,len(guides)


def rankings(train,ix):
    for i in ix:
        grams=train[i]['grams']; names=sorted(grams,key=lambda n:(-grams[n],n))
        if len(names)>=3:
            for rank,n in enumerate(names[:3],1):yield int(i),n,rank


def run(selection=False,device='mps'):
    s=read(OUT/'protocol.json');assert all(digest(ROOT/p)==v for p,v in s['inputs_sha256'].items())
    spec,tr,q,photos,tok,grams,names=load_data(SRC);n=len(tr); people=np.asarray([p['group'] for p in photos]); ids={v:i for i,v in enumerate(names)}
    assert len(set(people[:n])&set(people[n:]))==0 and set(r['image_sha256'] for r in tr).isdisjoint(p['image_sha256'] for p in photos[n:])
    if selection:
        folds=[(np.array([i for i in range(n) if tr[i]['validation_group'] not in v]),np.array([i for i in range(n) if tr[i]['validation_group'] in v])) for v in spec['folds']]
    else:
        chosen=read(OUT/'selection.json')['best'];folds=[(np.arange(n),np.arange(n,len(photos)))]
    for k,(fit,test) in enumerate(folds):
        path=OUT/f'fold_{k}.json'
        if selection and path.exists():continue
        assert set(people[fit]).isdisjoint(people[test]); base,frac=typical(grams[fit],people[fit]);arms={'top3_name_only':np.tile(base,(len(test),1))}
        if selection or chosen.startswith('named_kernel'): arms.update(kernel_predictions(tok[:,0],grams,fit,test,people,base))
        num=0
        for weighted in (False,True):
            pref='share' if weighted else 'direct'
            if selection or chosen.startswith(pref):
                vals,num=train_net(tok,grams,tr,fit,test,people,base,frac,weighted,names,device,CHECKS if selection else (int(chosen.split('_')[1]),));arms.update(vals)
        pos={idx:j for j,idx in enumerate(test)}; result=[]
        if selection:
            old=read(SRC/f'fitting/fold_{k}.json');historical={(r['idx'],r['name']):r['values']['pool_24'] for r in old['rows']}
            for i,name,rank in rankings(tr,test):
                values={m:float(a[pos[i],ids[name]]) for m,a in arms.items()};values['pool_24']=historical[i,name]
                result.append({'idx':i,'group':tr[i]['group'],'name':name,'rank':rank,'grams':tr[i]['grams'][name],'values':values})
            write_new(path,{'records':result,'fit_n':len(fit),'held_n':len(test),'training_increment_pairs':num,'fit_sessions':sorted(set(people[fit])),'held_sessions':sorted(set(people[test]))})
            print('Completed training-only fold',k,len(result),'ranked targets',num,'training additions',flush=True)
        else:
            old={r['query_id']:r for r in read(SRC/'fitting/predictions.json')}; lookup={p['photo']:i for i,p in enumerate(photos)}
            for job in q['queries']:
                i=lookup[job['photo']];name=job['target_name'].casefold(); key=job['query_id']; v={m:float(a[pos[i],ids[name]]) for m,a in arms.items()};v['pool_24']=old[key]['values']['pool_24']
                result.append({'query_id':key,'photo':job['photo'],'name':name,'group':people[i],'grams_prediction':v[chosen],'weighted_name_prior':v['top3_name_only'],'previous_pool_24':v['pool_24']})
            write_new(OUT/'predictions.json',result);write_new(OUT/'prediction_lock.json',{'time_utc':stamp(),'predictions_sha256':digest(OUT/'predictions.json'),'selection_sha256':digest(OUT/'selection.json'),'model':chosen,'device':device,'read_benchmark_answers':False});print('Locked',len(result),'previously used benchmark queries',flush=True)
    if selection:
        rows=[r for k in range(4) for r in read(OUT/f'fold_{k}.json')['records']];stats={}
        for a in rows[0]['values']:
            per_rank={}
            for rank in (0,1,2,3):
                by=defaultdict(list)
                for r in rows:
                    if rank==0 or r['rank']==rank:by[r['group']].append(abs(r['values'][a]-r['grams']))
                per_rank[str(rank)]={'session_mae':mean(mean(v) for v in by.values()),'mae':mean(e for v in by.values() for e in v)}
            stats[a]={'rank':per_rank,'criterion':.5*(per_rank['0']['session_mae']+per_rank['1']['session_mae'])}
        best=min(stats,key=lambda a:(stats[a]['criterion'],stats[a]['rank']['0']['mae'],a));write_new(OUT/'selection.json',{'time_utc':stamp(),'best':best,'fold_sha256':[digest(OUT/f'fold_{k}.json') for k in range(4)],'training_oof':stats});print('Training choice',best,stats[best],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('phase',choices=('freeze','select','predict'));cli.add_argument('--device',choices=('mps','cpu'),default='mps');arg=cli.parse_args();torch.set_num_threads(2)
    if arg.phase=='freeze':freeze()
    else:run(selection=arg.phase=='select',device=arg.device)
