"""Learn photo-only dish presence with independently annotated training region examples."""

import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from extract_dfood_region_identity_features import OUT as FEATURE,ROOT,digest,read,write_new
from replay_dfood_photo_to_meal import OUT as PRIOR,counts,f1,read_inputs
from study_named_rgb_mass import priors,retrieval

OUT=ROOT/'runs/dfood_region_menu_fusion_v1'
EXP=ROOT/'runs/dfood_expanded_training_blind_v1/reconciliation'
DOUBLE=ROOT/'runs/dfood_train_reviewed_bindings_v1'
OLD=ROOT/'runs/dfood_verified_region_mass_binding_v1'
ARMS={'whole':0.,'local_only':None,'whole_local':1.,'whole_local_emphasis':4.}
THRESHOLDS=(.15,.25,.35,.45,.55,.65)


def geometry(phase,photos):
    lock=read(FEATURE/(phase+'_receipt.json'))
    data={}
    for p in set(photos):
        path=FEATURE/phase/f'{p}.npz'
        if digest(path)!=lock['sha256'][p]:
            raise ValueError('Frozen region RGB descriptor changed')
        with np.load(path,allow_pickle=False) as arr:
            data[p]={k:arr[k].copy() for k in ('ids','vectors','confidence','area_frac')}
    return data


def review_records():
    records=[]
    for src in (DOUBLE,EXP):
        file=src/'confirmed_name_region_only.json'
        if digest(file)!=read(src/'receipt.json')['confirmed_sha256']:
            raise ValueError('Frozen dual review changed')
        for r in read(file):
            if r['role']!='train':
                raise ValueError('A semantic reference lies outside training')
            records.append((r['photo'],r['participant'],r['food_id'],r['source_native_mask_index']))
    file=OLD/'verified_bindings.json'
    if digest(file)!=read(OLD/'receipt.json')['manifest_sha256']:
        raise ValueError('Older native review changed')
    for r in read(file):
        if r['role']=='train' and r['strict_same_role_component']:
            records.append((r['nutr'],r['group'],r['food_id'],r['candidate_mask_index']))
    if len({(p,f) for p,_,f,_ in records})!=len(records):
        raise ValueError('Repeated target name within a training photo')
    return records


def freeze():
    OUT.mkdir(exist_ok=False)
    prior=read(PRIOR/'selection.json')['best']
    if prior!=['logistic_0.1',.45]:
        raise ValueError('Previous whole-image classifier changed')
    write_new(OUT/'protocol.json',{'scope':'Reused DFood development, input is one image. Build the automatic-proposal dictionary from independent '
        'visual reviews of training-native instances. Train four fixed classifiers: whole-image logistic incumbent, per-name regional features, '
        'and global features plus regional features at two fixed scales. Each training or validation image is matched only to native exemplars from '
        'other people. For each outer train fold, all native examples from held people are removed from both fit and validation inputs. '
        'Choose one visual challenger and its threshold by micro-F1 then equal-person F1 within the original four training folds. '
        'Keep existing .45 threshold whole-image incumbent for comparison. Freeze all predicted names and grams before opening development weights. '
        'Automatic instance proposer had previously seen a subset of original training people without name labels. The visual review is from Codex readers.',
        'arms':ARMS,'thresholds':list(THRESHOLDS),'logistic_C':.1,'sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in
            (Path(__file__),FEATURE/'native_receipt.json',FEATURE/'automatic_receipt.json',DOUBLE/'receipt.json',EXP/'receipt.json',OLD/'receipt.json',PRIOR/'selection.json')}})


def supervision(records,codes,photos):
    index={f:i for i,f in enumerate(codes)}
    native=geometry('native',[r[0] for r in records])
    regions=geometry('automatic',[r['photo'] for r in photos])
    labeled=[]
    for p,g,f,region in records:
        d=native[p]
        ix=np.where(d['ids']==region)[0]
        if len(ix) and f in index:
            labeled.append((p,g,index[f],d['vectors'][ix[0]].astype(np.float32)))
    examples=np.stack([r[3] for r in labeled])
    # Each proposal is compared to the same training dictionary; fold-specific filtering follows.
    sims=[regions[r['photo']]['vectors'].astype(np.float32) @ examples.T for r in photos]
    return labeled,sims,regions


def signals(photos,codes,labeled,sims,regions,held):
    n=len(codes)
    ref_people=np.array([r[1] for r in labeled]);ref_codes=np.array([r[2] for r in labeled])
    out=np.zeros((len(photos),n,5),dtype=np.float32)
    ranks=np.full((len(photos),n),-1,dtype=int)
    allowed=~np.isin(ref_people,list(held))
    for i,r in enumerate(photos):
        s=sims[i]
        d=regions[r['photo']]
        if not len(s):
            continue
        ref=allowed & (ref_people!=r['group'])
        cosine=np.full((len(s),n),-1.,np.float32)
        presence=np.zeros(n,bool)
        for c in np.unique(ref_codes[ref]):
            selected=np.where(ref & (ref_codes==c))[0]
            cosine[:,c]=s[:,selected].max(axis=1)
            presence[c]=True
        # Relative advantage over the closest different known food, retained per source region.
        ordering=np.argsort(-cosine,axis=1,kind='stable')
        strongest=cosine[np.arange(len(s)),ordering[:,0]]
        second=cosine[np.arange(len(s)),ordering[:,1]]
        margin=cosine-strongest[:,None]
        margin[np.arange(len(s)),ordering[:,0]]=strongest-second
        combined=cosine+.5*margin
        for c in np.where(presence)[0]:
            j=int(np.argmax(combined[:,c]))
            out[i,c]=(float(cosine[:,c].max()),float(margin[:,c].max()),float(combined[j,c]),
                float(d['confidence'][j]),float(np.log1p(20*d['area_frac'][j])))
            ranks[i,c]=int(d['ids'][j])
    return out,ranks


def standardize(x,idx):
    center=x[idx].mean(axis=0)
    scale=np.maximum(x[idx].std(axis=0),1e-7)
    return (x-center)/scale


def fit_head(x,fit,check,y,weights):
    labels=y[fit]
    if labels.min()==labels.max():
        return np.full(len(check),labels[0])
    a=np.column_stack((x[fit],np.ones(len(fit))))
    b=np.column_stack((x[check],np.ones(len(check))))
    def fun(beta):
        z=a@beta
        return (float(weights@(np.logaddexp(0.,z)-labels*z)+5*(beta@beta)),a.T@(weights*(expit(z)-labels))+10*beta)
    fitted=minimize(fun,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
    if not fitted.success:
        raise ValueError(str(fitted.message))
    return expit(b@fitted.x)


def models(fit,check,global_rgb,local,labels,photos,arms):
    x=standardize(global_rgb,fit)
    features=standardize(local,fit)
    count=Counter(photos[i]['group'] for i in fit)
    weights=np.array([1/count[photos[i]['group']] for i in fit]); weights*=len(fit)/weights.sum()
    output={key:np.empty((len(check),labels.shape[1])) for key in arms}
    for j in range(labels.shape[1]):
        for key in arms:
            strength=ARMS[key]
            if strength is None:
                xx=features[:,j,:]
            elif strength==0.:
                xx=x
            else:
                xx=np.column_stack((x,features[:,j,:]*strength))
            output[key][:,j]=fit_head(xx,fit,check,labels[:,j],weights)
    return output


def predict():
    spec=read(OUT/'protocol.json')
    if any(digest(ROOT/k)!=h for k,h in spec['sources_sha256'].items()):
        raise ValueError('Region presence study source changed')
    train,dev,codes,g,vecs,folds=read_inputs()
    photos=train+dev; labels=(g>0).astype(float)
    records=review_records();native,sims,regions=supervision(records,codes,photos)
    if {r[1] for r in records}&{r['group'] for r in dev}:
        raise ValueError('A review belongs to a development person')
    metrics=defaultdict(list); order=[]
    for k,held in enumerate(folds):
        staged=OUT/f'fold_{k}.npz'
        fit=np.array([i for i,r in enumerate(train) if r['validation_group'] not in held])
        check=np.array([i for i,r in enumerate(train) if r['validation_group'] in held])
        held_people={train[i]['group'] for i in check}
        if not staged.exists():
            local,_=signals(train,codes,native,sims,regions,held_people)
            prob=models(fit,check,vecs[:len(train)],local,labels[:len(train)],photos,ARMS)
            with staged.open('xb') as f:
                np.savez_compressed(f,**prob,idx=check,protocol_sha256=digest(OUT/'protocol.json'))
        with np.load(staged,allow_pickle=False) as f:
            if not np.array_equal(f['idx'],check) or str(f['protocol_sha256'])!=digest(OUT/'protocol.json'):
                raise ValueError('Previous training fold does not match this protocol')
            for a in ARMS:
                for t in THRESHOLDS:
                    metrics[a,t].append(counts(f[a]>=t,labels[check]>0))
        order.extend(check)
        print('training fold',k,flush=True)
    group=np.array([train[i]['group'] for i in order])
    cv={}
    for key,v in metrics.items():
        c=np.vstack(v)
        cv[key]={'f1':f1(c),'person_f1':float(np.mean([f1(c[group==p]) for p in set(group)]))}
    best=min((k for k in cv if k[0]!='whole'),key=lambda k:(-cv[k]['f1'],-cv[k]['person_f1'],k))
    prev=read(PRIOR/'selection.json')['cv']['logistic_0.1@0.45']['f1']
    if abs(cv['whole',.45]['f1']-prev)>1e-5:
        raise ValueError('Existing whole-image classifier did not reproduce on its train folds')
    write_new(OUT/'selection.json',{'selected':list(best),'cv':{f'{a}@{t}':v for (a,t),v in cv.items()},'approved_reviews':len(records),
        'usable_region_descriptors':len(native),'usable_named_foods':len({r[2] for r in native}),'people':len({r[1] for r in native}),
        'within_training_incumbent_f1':prev})
    train_idx=np.arange(len(train));test=np.arange(len(train),len(photos))
    local,region=signals(photos,codes,native,sims,regions,set())
    prob=models(train_idx,test,vecs,local,labels,photos,('whole',best[0]))
    masses=retrieval(vecs[:,None,:],g,photos,train_idx,test,priors(g,train_idx))['nearest_9']
    rows=[]
    for k,r in enumerate(dev):
        names={}
        for name,threshold in (('whole',.45),best):
            names[name]=[{'food_id':codes[j],'estimated_g':float(masses[k,j]),'presence_score':float(prob[name][k,j]),
                 'retrieved_candidate_id':int(region[test[k],j]) if region[test[k],j]>=0 else None}
                 for j in np.argsort(-prob[name][k],kind='stable') if prob[name][k,j]>=threshold]
        rows.append({'photo':r['photo'],'person':r['group'],'meal':r['meal'],'suggestions':names})
    write_new(OUT/'predictions.json',rows)
    write_new(OUT/'prediction_receipt.json',{'sha256':digest(OUT/'predictions.json'),'selection_sha256':digest(OUT/'selection.json'),'used_dev_menu':False})
    print(best,len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','predict'))
    (freeze if cli.parse_args().phase=='freeze' else predict)()
