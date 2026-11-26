"""Compare named-ingredient medians, image retrieval, and supervised patch pooling."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare_named_rgb_mass import CURRENT_OUT, FEATURE_VERSION, MENU, QUERY, ROOT, digest, read, write_new

CHECKPOINTS=(8,24)
BATCH=24
SEED=261126


def load_data(out):
    protocol=read(out/'protocol.json')
    lock=read(out/'feature_receipt.json')
    if digest(out/'protocol.json')!=lock['protocol_sha256'] or digest(out/'train.json')!=protocol['train_sha256'] or digest(out/'query.json')!=protocol['query_sha256']:
        raise ValueError('Input plan or features changed')
    train=read(out/'train.json')
    query=read(out/'query.json')
    photos=train+query['photos']
    arrays=[]
    for p in photos:
        path=out/'tokens'/f"{p['photo']}.npz"
        if digest(path)!=lock['sha256'][p['photo']]:
            raise ValueError('A frozen RGB descriptor changed')
        with np.load(path,allow_pickle=False) as data:
            arrays.append(data['tokens'])
    names=sorted({k for r in train for k in r['grams']})
    codes={k:i for i,k in enumerate(names)}
    grams=np.zeros((len(photos),len(names)),np.float32)
    for i,r in enumerate(train):
        for name,value in r['grams'].items():
            grams[i,codes[name]]=value
    return protocol,train,query,photos,np.stack(arrays).astype(np.float32),grams,names


def targets(dataset,rows,indices):
    result=[]
    for i in indices:
        r=rows[i]
        mass=r['grams']
        names=sorted(mass,key=lambda k:(-mass[k],k))
        if dataset=='nutrition5k':
            if len(names)<3:
                continue
            names=names[:3]
        result.extend({'idx':int(i),'name':n,'group':r['group'],'grams':mass[n]} for n in names)
    return result


def priors(grams,train):
    batch=grams[train]
    global_prior=np.median(batch[batch>0])
    return np.array([np.median(col[col>0]) if (col>0).any() else global_prior for col in batch.T],dtype=np.float32)


def retrieval(tokens,grams,photos,train,test,prior):
    # Match on the single image. A training capture session contributes one neighbor per ingredient.
    sim=tokens[test,0] @ tokens[train,0].T
    rank=np.argsort(-sim,axis=1,kind='stable')
    matrices={k:np.tile(prior,(len(test),1)) for k in (3,9)}
    train=np.asarray(train)
    by_group=np.asarray([p['group'] for p in photos])
    for col in range(grams.shape[1]):
        valid=grams[train,col]>0
        if not valid.any():
            continue
        for i,order in enumerate(rank):
            items=train[order[valid[order]]]
            _,idx=np.unique(by_group[items],return_index=True)
            neighbors=items[np.sort(idx)[:9]]
            for k in matrices:
                vals=grams[neighbors[:k],col]
                matrices[k][i,col]=np.median(vals)
    return {'nearest_'+str(k):v for k,v in matrices.items()}


class NamedPool(nn.Module):
    def __init__(self,count):
        super().__init__()
        self.region=nn.Linear(384,48)
        self.query=nn.Parameter(torch.randn(count,48)*.02)
        self.value=nn.Linear(384,48)
        self.readout=nn.Parameter(torch.zeros(count,48))
        self.context=nn.Linear(384,32)
        self.name_context=nn.Parameter(torch.zeros(count,32))
        self.offset=nn.Parameter(torch.zeros(count))
        self.area_strength=nn.Parameter(torch.tensor(-1.))

    def forward(self,x):
        patches=x[:,1:]
        keys=F.normalize(self.region(patches*10.),dim=-1)
        queries=F.normalize(self.query,dim=-1)
        logits=4.*(keys @ queries.T)-1.7
        gate=logits.sigmoid()
        area=gate.mean(dim=1)
        values=self.value(patches*10.).tanh()
        local=(gate.transpose(1,2) @ values)/gate.sum(dim=1).unsqueeze(-1).clamp_min(1e-4)
        local_signal=(local*self.readout).sum(dim=-1)
        context=self.context(x[:,0]*10.).tanh() @ self.name_context.T
        delta=F.softplus(self.area_strength)*(area/.16).log()+local_signal+context+self.offset
        return 1.8*(delta/1.8).tanh(),logits


def additions(train,rows,tokens,name_ids):
    seen=defaultdict(list)
    for i in train:
        seen[rows[i]['group']].append(i)
    output={}
    for group in seen.values():
        sequence=sorted(group,key=lambda i:rows[i]['photo'])
        for a,b in zip(sequence,sequence[1:]):
            prev,cur=rows[a],rows[b]
            before,after=(r['components_in_order'] for r in (prev,cur))
            name=cur['last_added_name']
            seconds=int(cur['photo'].split('_')[1])-int(prev['photo'].split('_')[1])
            if 0<seconds<=120 and len(after)==len(before)+1 and after[:-1]==before and name not in prev['grams']:
                change=np.clip(1.-(tokens[a,1:]*tokens[b,1:]).sum(1),0.,2.)
                relative=np.maximum(0., change - np.median(change))
                if relative.sum()>1e-6:
                    output[b]=(name_ids[name],relative/relative.sum())
    return output


def learned(tokens,grams,rows,train,test,prior,extra,codes,device):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    names=list(codes)
    net=NamedPool(len(names)).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    baseline=torch.tensor(prior,device=device)
    x=torch.from_numpy(tokens)
    g=torch.from_numpy(grams)
    # Every physical session / participant has the same total sampling probability.
    count=Counter(rows[i]['group'] for i in train)
    weights=np.asarray([1/count[rows[i]['group']] for i in train])
    probs=weights/weights.sum()
    known=(grams[train]>0).any(axis=0)
    guides=additions(train,rows,tokens,codes) if extra else {}
    scores={}
    for epoch in range(1,max(CHECKPOINTS)+1):
        net.train()
        for start in range(0,len(train),BATCH):
            sampled=rng.choice(train,min(BATCH,len(train)-start),replace=True,p=probs)
            truth=g[sampled].to(device)
            delta,logits=net(x[sampled].to(device))
            keep=truth>0
            expected=torch.log(truth.clamp_min(.01)/baseline[None])
            err=F.smooth_l1_loss(delta,expected,reduction='none',beta=.25)
            # Scale by the square root of a training-derived median to retain sensitivity to big servings.
            weighted=err*(baseline/60.).clamp(.15,5.).sqrt()
            loss=((weighted*keep).sum(1)/keep.sum(1).clamp_min(1)).mean()
            if guides:
                places=[j for j,i in enumerate(sampled) if i in guides]
                if places:
                    classes=[guides[sampled[j]][0] for j in places]
                    soft=torch.from_numpy(np.stack([guides[sampled[j]][1] for j in places])).to(device)
                    local=logits[places,:,classes].log_softmax(dim=-1)
                    loss=loss+.12*(-soft*local).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
        if epoch in CHECKPOINTS:
            net.eval()
            outputs=[]
            with torch.inference_mode():
                for start in range(0,len(test),BATCH):
                    idx=test[start:start+BATCH]
                    delta,_=net(x[idx].to(device))
                    outputs.append((baseline*delta.exp()).cpu().numpy())
            res=np.concatenate(outputs)
            res[:,~known]=prior[~known]
            scores[('increment_' if extra else 'pool_')+str(epoch)]=res
    return scores,len(guides)


def pack(jobs,indices,models,codes,fallback):
    positions={int(k):i for i,k in enumerate(indices)}
    result=[]
    for item in jobs:
        i=positions[item['idx']]
        c=codes.get(item['name'])
        values={a:float(v[i,c]) if c is not None else float(fallback) for a,v in models.items()}
        result.append(item | {'values':values})
    return result


def metrics(rows):
    stats={}
    for arm in rows[0]['values']:
        by=defaultdict(list)
        for r in rows:
            by[r['group']].append(abs(r['grams']-r['values'][arm]))
        all_errors=[x for e in by.values() for x in e]
        stats[arm]={'mae_g':float(np.mean(all_errors)),'group_mae_g':float(np.mean([np.mean(x) for x in by.values()])),
                    'p90_g':float(np.percentile(all_errors,90)),'targets':len(rows),'groups':len(by)}
    return stats


def compare(dataset,device):
    out=CURRENT_OUT/dataset
    if read(out/'feature_receipt.json').get('feature_version') != FEATURE_VERSION:
        raise ValueError('Expected corrected, independently checked RGB patch features')
    spec,train,query,photos,tokens,grams,names=load_data(out)
    codes={n:i for i,n in enumerate(names)}
    torch.set_num_threads(4)
    run=out/'fitting'
    run.mkdir(exist_ok=True)
    policy={'source_sha256':digest(Path(__file__)),'features_sha256':digest(out/'feature_receipt.json'),
            'selection':'Four fixed source-group folds within training. Primary group-equal MAE then portion MAE. '
                        'Targets are top three positive names for training Nutrition5k scans with at least three; all names for DFood. '
                        'Keep the name-only median and select one photo challenger. Lock choice before generating the scored query table. '
                        'Prediction receives no other names, order by grams, segmentation, reference, or total. Published reference numbers are external.',
            'arms':'Name median, nearest one exemplar per capture group then median of three or nine groups, learned name-conditioned DINO patch pooling '
                   'at two fixed epochs. Nutrition5k separately tries a weak spatial target derived from cosine change across adjacent frozen training '
                   'scans that add exactly one previously absent ingredient and retain every old ingredient weight, max 120 seconds. '
                   'Companion frames exist only during training.', 'epochs':list(CHECKPOINTS),'batch':BATCH,'seed':SEED,'device':device}
    protocol=run/'protocol.json'
    if protocol.exists():
        if read(protocol)!=policy:
            raise ValueError('Study policy changed during fitting')
    else:
        write_new(protocol,policy)
    validation=[]
    for fold,held in enumerate(spec['folds']):
        target=run/f'fold_{fold}.json'
        if not target.exists():
            fit=np.asarray([i for i,r in enumerate(train) if r['validation_group'] not in held])
            val=np.asarray([i for i,r in enumerate(train) if r['validation_group'] in held])
            prior=priors(grams,fit)
            models={'name_median':np.tile(prior,(len(val),1))}
            models.update(retrieval(tokens,grams,photos,fit,val,prior))
            for aux in ([False,True] if dataset=='nutrition5k' else [False]):
                results,n=learned(tokens,grams,train,fit,val,prior,aux,codes,device)
                models.update(results)
            scored=pack(targets(dataset,train,val),val,models,codes,np.median(prior))
            write_new(target,{'rows':scored,'train_photos':len(fit),'check_photos':len(val),'aux_pairs':n})
        checked=read(target)['rows']
        print('fold',fold,{k:round(v['group_mae_g'],2) for k,v in metrics(checked).items()},flush=True)
        validation.extend(checked)
    measured=metrics(validation)
    visual=min((a for a in measured if a!='name_median'),key=lambda a:(measured[a]['group_mae_g'],measured[a]['mae_g'],a))
    selection={'visual':visual,'metrics':measured,'source_sha256':digest(protocol),'fold_sha256':[digest(run/f'fold_{i}.json') for i in range(len(spec['folds']))]}
    if not (run/'selection.json').exists():
        write_new(run/'selection.json',selection)
    elif read(run/'selection.json')!=selection:
        raise ValueError('Training selection changed')
    train_ids=np.arange(len(train))
    test_ids=np.arange(len(train),len(photos))
    prior=priors(grams,train_ids)
    predictions={'name_median':np.tile(prior,(len(test_ids),1))}
    if visual.startswith('nearest'):
        preds=retrieval(tokens,grams,photos,train_ids,test_ids,prior)
    else:
        preds,_=learned(tokens,grams,train,train_ids,test_ids,prior,visual.startswith('increment'),codes,device)
    predictions[visual]=preds[visual]
    by_photo={p['photo']:i for i,p in enumerate(photos)}
    jobs=[{'query_id':q['query_id'],'idx':by_photo[q['photo']],'name':q['target_name'].casefold(),'group':photos[by_photo[q['photo']]]['group']} for q in query['queries']]
    output=pack(jobs,test_ids,predictions,codes,np.median(prior))
    write_new(run/'predictions.json',output)
    write_new(run/'prediction_receipt.json',{'predictions_sha256':digest(run/'predictions.json'),'selection_sha256':digest(run/'selection.json'),
        'query_sha256':spec['query_sha256'],'unseen_queries':sum(j['name'] not in codes for j in jobs),'read_query_grams':False})
    print('selected',visual,'generated',len(output),flush=True)


def score(dataset):
    out=CURRENT_OUT/dataset/'fitting'
    lock=read(out/'prediction_receipt.json')
    if lock['predictions_sha256']!=digest(out/'predictions.json') or lock['selection_sha256']!=digest(out/'selection.json'):
        raise ValueError('Changed frozen predictions or model selection')
    rows=read(out/'predictions.json')
    key=QUERY/f'{dataset}_answers.json'
    if digest(key)!=read(QUERY/'protocol.json')['outputs_sha256'][key.name]:
        raise ValueError('Benchmark answer key changed')
    gold=read(key)
    if {r['query_id'] for r in rows}!=gold.keys():
        raise ValueError('Query/answer mismatch')
    qwen=ROOT/'runs/food_r1_prompt_qwen2b_v1'
    lines=qwen/'predictions.jsonl'
    if digest(lines)!=read(qwen/'result.json')['predictions_sha256']:
        raise ValueError('Qwen 2B comparison output changed')
    ref={r['query_id']:r for line in lines.read_text().splitlines() if (r:=json.loads(line))['query_id'] in gold}
    rates={r['id']:r['kcal_per_100g'] for r in read(MENU)}
    for r in rows:
        item=gold[r['query_id']]
        if item['name'].casefold()!=r['name']:
            raise ValueError('Name mismatch between model and scale')
        r['values']['qwen_2b']=ref[r['query_id']]['grams']
        r.update(grams=item['grams'],rank=item.get('truth_mass_rank'),kcal_per_100g=rates[item['food_id']] if dataset=='dfood' else 100*item['kcal']/item['grams'])
    by_rank={str(rank):metrics([r for r in rows if r['rank']==rank]) for rank in (1,2,3)} if dataset=='nutrition5k' else {}
    summary=metrics(rows)
    for a,v in summary.items():
        v['grams_induced_mae_kcal']=float(np.mean([abs(r['grams']-r['values'][a])*r['kcal_per_100g']/100 for r in rows]))
    write_new(out/'scored.json',rows)
    write_new(out/'result.json',{'metrics':summary,'by_true_ingredient_rank':by_rank,'truth_sha256':digest(key),'scored_sha256':digest(out/'scored.json'),
        'scope':'Frozen known-name response on historical Food-R1 replay queries. The VLM comparison here is the previously run 2B model. '
        'Energy error is induced by mass at the same source energy density. Cases are reused, and prior public DINO pretraining membership is unknown.'})
    print(summary,flush=True)


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('phase',choices=('fit','score'))
    cmd.add_argument('dataset',choices=('nutrition5k','dfood'))
    cmd.add_argument('--device',choices=('cpu','mps'),default='mps')
    args=cmd.parse_args()
    if args.phase=='fit':
        compare(args.dataset,args.device)
    else:
        score(args.dataset)
