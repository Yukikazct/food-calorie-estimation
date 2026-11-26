"""Evaluate whole-photo dish proposals, portion estimates, and source energy on the same meals."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.optimize import minimize
import torch

from foodcal.chinese_plate import ChinesePlateEstimator
from prepare_named_rgb_mass import BROAD,HISTORY,MENU,NUTR,OUT as STUDY,ROOT,digest,read,write_new
from study_named_rgb_mass import priors,retrieval

OUT=ROOT/'runs/dfood_photo_to_meal_v1'
FEATURES=ROOT/'runs/dfood_local_reference_neighbors_v1'
WEIGHTS=ROOT/'models/chinese-plate'
CAL=STUDY/'dfood'


def freeze():
    p=[{k:r[k] for k in ('photo','group','meal','component','image_sha256')} for r in read(BROAD)
       if r['role']=='development' and r['status']=='planned']
    for r in p:
        r['path']=str((NUTR.parent/'dfood_tj_v3/portion_food_v1/photos'/f"{r['photo']}.png").relative_to(ROOT))
        if digest(ROOT/r['path'])!=r['image_sha256']:
            raise ValueError('Deployment input differs from original weighed photo')
    write_new(OUT/'images_only.json',p)
    deps=(Path(__file__),WEIGHTS/'config.json',WEIGHTS/'presence.safetensors',CAL/'protocol.json',CAL/'fitting/selection.json',
          FEATURES/'protocol.json',MENU,ROOT/'foodcal/chinese_plate.py',ROOT/'foodcal/menu_model.py')
    write_new(OUT/'protocol.json',{'scope':'Frozen ordinary RGB of 89 reused mixed-meal development photos; no menu or dish count supplied at inference. '
        'Run the current ChinesePlateEstimator on original RGB and report its unmodified top-five suggestions. Separately fit one image-only menu '
        'recognizer on the earlier 418 training meals using either cross-participant nearest-photo label votes or independent logistic heads. '
        'Use fixed training folds; choose the recognizer and threshold by category micro-F1 then macro-by-participant F1. '
        'The portion stage reuses the previously selected nine-person DINO reference recipe, looked up only after an image-only name is proposed. '
        'Names absent from the training gallery abstain on weight. Store all proposals before reading scale answers. For matched names record gram MAE; '
        'also sum false-positive grams, false-negative grams and matched absolute errors over all dishes, then divide by actual portions. '
        'Report absolute meal-calorie difference separately because under- and overestimates can cancel. No automatic confirmation or product update.',
        'vote_k':[3,9],'logistic_C':[.1,1.,10.],'thresholds':[.15,.25,.35,.45,.55,.65],
        'input_sha256':digest(OUT/'images_only.json'),'sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in deps}})


def verify_spec():
    s=read(OUT/'protocol.json')
    if digest(OUT/'images_only.json')!=s['input_sha256'] or any(digest(ROOT/p)!=h for p,h in s['sources_sha256'].items()):
        raise ValueError('Photo-to-meal protocol changed')
    return s


def actual():
    verify_spec()
    torch.set_num_threads(3)
    model=ChinesePlateEstimator(device='mps')
    imgs=read(OUT/'images_only.json')
    path=OUT/'runtime_names.jsonl'
    previous=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r['photo'] for r in previous]!=[r['photo'] for r in imgs[:len(previous)]]:
        raise ValueError('Runtime journal is out of order')
    with path.open('a',encoding='utf8') as stream:
        for i,r in enumerate(imgs[len(previous):],len(previous)+1):
            if digest(ROOT/r['path'])!=r['image_sha256']:
                raise ValueError('Runtime image changed')
            with Image.open(ROOT/r['path']) as im:
                out=model.predict(im.convert('RGB'))
            codes=[int(n.split('_')[1]) for n in out['suggestions']]
            if len(codes)!=len(set(codes)):
                raise ValueError('Duplicate ranked suggestion')
            stream.write(json.dumps({'photo':r['photo'],'image_sha256':r['image_sha256'],'located':out['located'],'names':codes})+'\n')
            stream.flush()
            if i%10==0 or i==len(imgs):
                print('replayed app suggestions',i,'/',len(imgs),flush=True)
    write_new(OUT/'runtime_receipt.json',{'sha256':digest(path),'photos':len(imgs),'used_known_names':False})


def read_inputs():
    source=read(CAL/'protocol.json')
    if digest(CAL/'train.json')!=source['train_sha256'] or digest(FEATURES/'global_features.npz')!=read(FEATURES/'protocol.json')['global_sha256']:
        raise ValueError('Weighed training or frozen visual features changed')
    train=read(CAL/'train.json')
    dev=read(OUT/'images_only.json')
    names={r['name']:r['id'] for r in read(MENU)}
    codes=sorted({names[n] for r in train for n in r['grams']})
    col={f:i for i,f in enumerate(codes)}
    grams=np.zeros((len(train)+len(dev),len(codes)),np.float32)
    for i,r in enumerate(train):
        for name,value in r['grams'].items():
            grams[i,col[names[name]]]=value
    lock=read(CAL/'feature_receipt.json')['sha256']
    vectors=[]
    for r in train:
        path=CAL/'tokens'/f"{r['photo']}.npz"
        if digest(path)!=lock[r['photo']]:
            raise ValueError('Image descriptor changed')
        with np.load(path,allow_pickle=False) as d:
            vectors.append(d['tokens'][0].astype(np.float32))
    with np.load(FEATURES/'global_features.npz',allow_pickle=False) as d:
        vectors.extend(d[r['photo']].astype(np.float32) for r in dev)
    return train,dev,codes,grams,np.stack(vectors),source['folds']


def probabilities(train,valid,vectors,grams,groups,spec):
    labels=(grams[train]>0).astype(float)
    sim=vectors[valid] @ vectors[train].T
    ranked=np.argsort(-sim,kind='stable')
    out={}
    for k in spec['vote_k']:
        scores=[]
        for row in ranked:
            _,ix=np.unique(groups[train[row]],return_index=True)
            neighbors=row[np.sort(ix)[:k]]
            scores.append(labels[neighbors].mean(0))
        out[f'vote_{k}']=np.stack(scores)
    center=vectors[train].mean(0)
    scale=np.maximum(vectors[train].std(0),1e-7)
    x=np.column_stack(((vectors[train]-center)/scale,np.ones(len(train))))
    v=np.column_stack(((vectors[valid]-center)/scale,np.ones(len(valid))))
    group_count=Counter(groups[train])
    weights=np.array([1/group_count[p] for p in groups[train]])
    weights*=len(weights)/weights.sum()
    for c in spec['logistic_C']:
        scores=np.zeros((len(valid),labels.shape[1]))
        for i,y in enumerate(labels.T):
            if y.max()==y.min():
                scores[:,i]=y[0]
            else:
                def objective(beta):
                    logits=x @ beta
                    loss=weights @ (np.logaddexp(0.,logits)-y*logits)+.5*(beta @ beta)/c
                    gradient=x.T @ (weights*(expit(logits)-y))+beta/c
                    return loss,gradient
                model=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
                if not model.success:
                    raise ValueError('Logistic optimization failed: '+str(model.message))
                scores[:,i]=expit(v @ model.x)
        out[f'logistic_{c}']=scores
    return out


def counts(guess,truth):
    return np.column_stack(((guess&truth).sum(1),(guess&~truth).sum(1),(~guess&truth).sum(1)))


def f1(v):
    t,p,n=v.sum(0)
    return float(2*t/max(1,2*t+p+n))


def infer():
    spec=verify_spec()
    train,dev,codes,grams,vectors,folds=read_inputs()
    groups=np.array([r['group'] for r in train+dev])
    cv=defaultdict(list)
    order=[]
    for held in folds:
        fit=np.array([i for i,r in enumerate(train) if r['validation_group'] not in held])
        test=np.array([i for i,r in enumerate(train) if r['validation_group'] in held])
        trial=probabilities(fit,test,vectors,grams,groups,spec)
        for arm,scores in trial.items():
            for t in spec['thresholds']:
                cv[arm,t].append(counts(scores>=t,grams[test]>0))
        order.extend(test)
    person=groups[order]
    measures={}
    for arm,blocks in cv.items():
        v=np.vstack(blocks)
        measures[arm]={'f1':f1(v),'person_f1':float(np.mean([f1(v[person==p]) for p in sorted(set(person))]))}
    best=min(measures,key=lambda k:(-measures[k]['f1'],-measures[k]['person_f1'],k))
    write_new(OUT/'selection.json',{'best':list(best),'cv':{f'{k[0]}@{k[1]}':v for k,v in measures.items()},'train_photos':len(train)})
    fit=np.arange(len(train));test=np.arange(len(train),len(train)+len(dev))
    runtime=OUT/'runtime_names.jsonl'
    if digest(runtime)!=read(OUT/'runtime_receipt.json')['sha256']:
        raise ValueError('Shipped recognizer journal changed')
    shipped={r['photo']:r['names'] for l in runtime.read_text().splitlines() if (r:=json.loads(l))}
    prob=probabilities(fit,test,vectors,grams,groups,spec)[best[0]]
    prior=priors(grams,fit)
    estimated=retrieval(vectors[:,None,:],grams,train+dev,fit,test,prior)['nearest_9']
    ix={f:j for j,f in enumerate(codes)}
    output=[]
    for i,r in enumerate(dev):
        proposed=[codes[j] for j in np.argsort(-prob[i],kind='stable') if prob[i,j]>=best[1]]
        arms={}
        for arm,ids in [('shipped_top5',shipped[r['photo']]),('train_selected',proposed)]:
            arms[arm]=[{'food_id':f,'estimated_g':float(estimated[i,ix[f]]) if f in ix else None,
                        'median_g':float(prior[ix[f]]) if f in ix else None} for f in ids]
        output.append({'photo':r['photo'],'person':r['group'],'meal':r['meal'],'suggestions':arms})
    write_new(OUT/'predictions.json',output)
    write_new(OUT/'prediction_receipt.json',{'sha256':digest(OUT/'predictions.json'),'selection_sha256':digest(OUT/'selection.json'),'used_development_menus_or_grams':False})
    print('selected',best,measures[best],flush=True)


def score():
    path=OUT/'predictions.json'
    if digest(path)!=read(OUT/'prediction_receipt.json')['sha256']:
        raise ValueError('Unsealed predictions')
    rows=read(path)
    source=HISTORY/'cohort_development.jsonl'
    if digest(source)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][source.name]:
        raise ValueError('Changed source weight')
    truth=defaultdict(dict)
    for line in source.read_text().splitlines():
        r=json.loads(line)
        if r['food_id'] in truth[r['id']]:
            raise ValueError('Ambiguous source food id')
        truth[r['id']][r['food_id']]=r['grams']
    accepted={p for p,g in truth.items() if 3<=len(g)<=5}
    if accepted!={r['photo'] for r in rows}:
        raise ValueError('Missing mixed-meal development photo')
    densities={r['id']:r['kcal_per_100g']/100 for r in read(MENU)}
    report={}
    for arm in ('shipped_top5','train_selected'):
        records=[]
        for row in rows:
            actual=truth[row['photo']]
            predictions=row['suggestions'][arm]
            named={r['food_id'] for r in predictions}
            values={r['food_id']:r['estimated_g'] for r in predictions if r['estimated_g'] is not None}
            medians={r['food_id']:r['median_g'] for r in predictions if r['median_g'] is not None}
            common=values.keys()&actual.keys()
            union=values.keys()|actual.keys()
            errors=[abs(values.get(f,0.)-actual.get(f,0.)) for f in union]
            records.append({'photo':row['photo'],'person':row['person'],'measured_count':len(actual),'proposed_names':len(named),
                'correct_names':len(named & actual.keys()),'exact_menu':named==actual.keys(),'with_weight':len(values),'matched_weight':len(common),
                'missed_grams':sum(actual[f] for f in actual.keys()-values.keys()),'spurious_grams':sum(values[f] for f in values.keys()-actual.keys()),
                'matched_gram_errors':[abs(values[f]-actual[f]) for f in common],
                'matched_baseline_errors':[abs(medians[f]-actual[f]) for f in common],'union_g':sum(errors),
                'union_kcal':sum(abs(values.get(f,0.)-actual.get(f,0.))*densities[f] for f in union),
                'meal_kcal_error':abs(sum(values.get(f,0.)*densities[f] for f in union)-sum(actual.get(f,0.)*densities[f] for f in union))})
        def total(k):return sum(r[k] for r in records)
        n=total('measured_count'); proposed=total('proposed_names'); hit=total('correct_names'); matched=total('matched_weight')
        report[arm]={'meals':len(records),'people':len({r['person'] for r in records}),'measured_portions':n,'proposed_names':proposed,'correct_names':hit,
             'name_precision':hit/proposed,'name_recall':hit/n,'name_f1':2*hit/(proposed+n),'exact_menus':total('exact_menu'),
             'weight_outputs':total('with_weight'),'matched_weighed_names':matched,'matched_only_mae_g':sum(sum(r['matched_gram_errors']) for r in records)/matched,
             'matched_only_median_control_mae_g':sum(sum(r['matched_baseline_errors']) for r in records)/matched,'missed_grams_per_meal':total('missed_grams')/len(records),
             'spurious_grams_per_meal':total('spurious_grams')/len(records),'all_foods_absolute_grams_per_true_portion':total('union_g')/n,
             'all_foods_absolute_kcal_per_true_portion':total('union_kcal')/n,'meal_total_kcal_mae':total('meal_kcal_error')/len(records),'records':records}
    write_new(OUT/'result.json',{'metrics':report,'truth_sha256':digest(source),'prediction_sha256':digest(path)})
    print({k:{j:v for j,v in m.items() if j!='records'} for k,m in report.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','actual','infer','score'))
    {'freeze':freeze,'actual':actual,'infer':infer,'score':score}[parser.parse_args().phase]()
