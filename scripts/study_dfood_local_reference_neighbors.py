"""Use segmented same-dish references to replay an image-based portion comparison."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn.functional import normalize
from transformers import AutoModel

from foodcal.context_mass import letterbox_tensor
from prepare_named_rgb_mass import DINO, OUT as NAMED, rgb
from study_dfood_nonrice_mask_portions import (
    HISTORY,MENU_LOCK,ROOT,candidate_rows,digest,features,fit_menu,grouped_meals,metric,paired_interval,read,write_new,
)

CAL=ROOT/'runs/dfood_adapted_mask_portions_v1'
TEXTURE=ROOT/'runs/dfood_region_height_texture_v1'
OUT=ROOT/'runs/dfood_local_reference_neighbors_v1'
NUTR=ROOT/'data/processed/chinese_portions_v2/menu.json'
BASE='whole_9'


def geometries():
    source=read(CAL/'adapted/protocol.json')
    path=CAL/'adapted_candidates.jsonl'
    if digest(path)!=read(CAL/'adapted/result.json')['candidate_receipt_sha256']:
        raise ValueError('Source proposal journal changed')
    area=features(candidate_rows(path,source),source)
    path=TEXTURE/'features.jsonl'
    if digest(path)!=read(TEXTURE/'result.json')['features_sha256']:
        raise ValueError('Source RGB texture journal changed')
    texture={r['photo']:r for line in path.read_text().splitlines() if (r:=json.loads(line))}
    return area,texture


def extract():
    OUT.mkdir(exist_ok=False)
    originals=read(TEXTURE/'photos.json')
    digests=read(NAMED/'dfood/feature_receipt.json')['sha256']
    known={}
    missing=[]
    for row in originals:
        p=row['photo']
        if p in digests:
            path=NAMED/'dfood/tokens'/f'{p}.npz'
            if digest(path)!=digests[p]:
                raise ValueError('Global image features changed')
            with np.load(path,allow_pickle=False) as cache:
                known[p]=cache['tokens'][0].copy()
        else:
            missing.append(row | {'path':f'data/raw/dfood_tj_v3/portion_food_v1/photos/{p}.png'})
    if missing:
        model=AutoModel.from_pretrained(DINO,local_files_only=True).to('mps').eval()
        with torch.inference_mode():
            for i in range(0,len(missing),8):
                batch=missing[i:i+8]
                inputs=torch.stack([letterbox_tensor(rgb(r,'dfood')) for r in batch]).to('mps')
                vectors=normalize(model(pixel_values=inputs).last_hidden_state[:,0],dim=-1).cpu().numpy().astype(np.float16)
                known.update({r['photo']:v for r,v in zip(batch,vectors,strict=True)})
    output=OUT/'global_features.npz'
    with output.open('xb') as stream:
        np.savez_compressed(stream,**known)
    write_new(OUT/'protocol.json',{'question':'Given a verified whole menu, do references from similar automatic target regions improve held-participant non-rice gram estimates?',
        'scope':'Original 40 gram-fitting training participants exclude the 15 participants in native locator training. Prior development role reused. '
        'Keep exact prior menus, native duplicate exclusions, one-to-one assignment, cached DINOv2 local descriptors, and original scale-screen mitigation. '
        'For each target, at most one training reference per person. The eligible reference set contains only the same known food. '
        'Compare image-wide and local cosine rank, exact co-menu Jaccard rank, their mean ranks, and optional bounded area ratio. '
        'If local texture is absent for a pair its ordering uses the full image rank. No approved name reference uses the pooled training median. '
        'Select one visual candidate by equal-person then portion MAE, from four groups strictly within the training role, ahead of development prediction.',
        'references':[3,9],'area_exponents':[0,.35],'comparison_baselines':['name_median','person_balanced','menu_prior','menu_neighbors_9',BASE],
        'global_sha256':digest(output),'sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),TEXTURE/'photos.json',TEXTURE/'result.json',
            CAL/'adapted/result.json',NAMED/'dfood/protocol.json',NAMED/'dfood/feature_receipt.json',MENU_LOCK,NUTR)}})


def prepare():
    spec=read(OUT/'protocol.json')
    if any(digest(ROOT/p)!=v for p,v in spec['sources_sha256'].items()) or digest(OUT/'global_features.npz')!=spec['global_sha256']:
        raise ValueError('Local-reference protocol or frozen features changed')
    meta=read(TEXTURE/'photos.json')
    pool={p['photo']:p for p in meta}
    if len(pool)!=len(meta):
        raise ValueError('Duplicated photo in source journal')
    for k in ('photo','group','component','meal','image_sha256'):
        if {p[k] for p in meta if p['role']=='train'}&{p[k] for p in meta if p['role']=='development'}:
            raise ValueError('Cross-role source overlap: '+k)
    area,texture=geometries()
    train=[r for line in (HISTORY/'cohort_train.jsonl').read_text().splitlines() if (r:=json.loads(line))['id'] in pool and pool[r['id']]['role']=='train']
    values={(r['id'],r['food_id']):r['grams'] for r in train}
    tuples=[]
    with np.load(OUT/'global_features.npz',allow_pickle=False) as global_vec:
        for p in meta:
            photo=p['photo']
            for food in sorted(set(p['menu_ids'])-{0,15}):
                key=str(food)
                local=texture[photo]['values'].get(key,{})
                candidate=area[photo]['assigned_ids'].get(key)
                if local and candidate!=local['candidate_id']:
                    raise ValueError('Local texture and area use different automatic ROIs')
                logarea=area[photo]['assigned'].get(key)
                tuples.append({'photo':photo,'person':p['group'],'meal':p['meal'],'food_id':food,'role':p['role'],
                    'names':frozenset(p['menu_ids']),'global':global_vec[photo].astype(np.float32),
                    'local':np.asarray(local['texture'],dtype=np.float32) if local.get('texture') is not None else None,
                    'logarea':logarea[0] if logarea is not None else None,'grams':values.get((photo,food))})
    return tuples,grouped_meals(train)


def scoring(train,checks,meals,arms):
    approved={r['person'] for r in train}
    if approved & {r['person'] for r in checks}:
        raise ValueError('Lookup contains a check participant')
    refs=defaultdict(list)
    for r in train:
        refs[r['food_id']].append(r)
    menu=fit_menu([r for r in meals if r['person'] in approved],read(MENU_LOCK)['selected'])['foods']
    pooled=float(np.median([r['grams'] for r in train]))
    results=[]
    for q in checks:
        f=q['food_id']
        known=refs[f]
        row={k:q[k] for k in ('photo','meal','person','food_id','grams')}
        if not known:
            results.append(row | dict.fromkeys(arms,pooled) | {'name_median':pooled,'person_balanced':pooled,'menu_prior':pooled,'menu_neighbors_9':pooled,
                'train_people':0,'has_local':q['local'] is not None})
            continue
        grams=np.array([r['grams'] for r in known])
        people=np.array([r['person'] for r in known])
        typical=float(np.median(grams))
        balanced=float(np.median([np.median(grams[people==p]) for p in set(people)]))
        base=menu.get(f'dfood_{f:03d}')
        context=typical if not base else float(np.clip(base['intercept']+sum(base['coefficients'].get(f'dfood_{c:03d}',0.) for c in q['names'] if c!=f),.4*base['median'],2.5*base['median']))
        sim=np.array([r['global'] @ q['global'] for r in known])
        whole=rankdata(-sim,method='average')/len(known)
        local=whole.copy()
        ok=[j for j,r in enumerate(known) if r['local'] is not None and q['local'] is not None]
        if ok:
            local[ok]=rankdata([-float(known[j]['local'] @ q['local']) for j in ok],method='average')/len(ok)
        names=q['names']-{f}
        jaccard=np.array([len(names & (r['names']-{f}))/max(1,len(names|(r['names']-{f}))) for r in known])
        co=rankdata(-jaccard)/len(known)
        ranks={'menu':co,'whole':whole,'local':local,'both':.5*(whole+local),'menu_both':(co+whole+local)/3}
        ratio=np.array([np.clip(q['logarea']-r['logarea'],-np.log(1.6)/.35,np.log(1.6)/.35) if q['logarea'] is not None and r['logarea'] is not None else 0. for r in known])
        orders={}
        photo_ids=np.array([r['photo'] for r in known])
        for mode,v in ranks.items():
            # IDs decide ties using no labels or subject information.
            ix=np.lexsort((photo_ids,v))
            _,first=np.unique(people[ix],return_index=True)
            orders[mode]=ix[np.sort(first)]
        output={'name_median':typical,'person_balanced':balanced,'menu_prior':context,'menu_neighbors_9':float(np.median(grams[orders['menu'][:9]]))}
        for a,(mode,k,exponent) in arms.items():
            ix=orders[mode][:k]
            output[a]=float(np.median(grams[ix]*np.exp(exponent*ratio[ix])))
        results.append(row|output|{'train_people':len(set(people)),'has_local':q['local'] is not None})
    return results


def fit():
    rows,meals=prepare()
    train=[r for r in rows if r['role']=='train']
    dev=[r for r in rows if r['role']=='development']
    groups=sorted({r['person'] for r in train})
    choices={f'{m}_{k}_{e}':(m,k,e) for m in ('local','both','menu_both') for k in (3,9) for e in (0,.35)}
    all_arms=choices|{BASE:('whole',9,0)}
    validation=[]
    for i in range(4):
        held=set(groups[i::4])
        validation.extend(scoring([r for r in train if r['person'] not in held],[r for r in train if r['person'] in held],meals,all_arms))
    metrics={a:metric(validation,a) for a in ('name_median','person_balanced','menu_prior','menu_neighbors_9',*all_arms)}
    selected=min(choices,key=lambda a:(metrics[a]['person_mae'],metrics[a]['mae'],a))
    write_new(OUT/'selection.json',{'selected':selected,'train_cv':metrics,'training_people':len(groups),'training_portions':len(train)})
    predictions=scoring(train,dev,meals,{a:all_arms[a] for a in (BASE,selected)})
    if any(r.pop('grams') is not None for r in predictions):
        raise ValueError('Development grams in prediction stage')
    write_new(OUT/'predictions.json',predictions)
    write_new(OUT/'prediction_receipt.json',{'selection_sha256':digest(OUT/'selection.json'),'prediction_sha256':digest(OUT/'predictions.json')})
    print(selected,len(predictions),flush=True)


def score():
    lock=read(OUT/'prediction_receipt.json')
    if digest(OUT/'selection.json')!=lock['selection_sha256'] or digest(OUT/'predictions.json')!=lock['prediction_sha256']:
        raise ValueError('Training selection or frozen target prediction changed')
    path=HISTORY/'cohort_development.jsonl'
    if digest(path)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][path.name]:
        raise ValueError('Expected scale-weight journal')
    weights={(r['id'],r['food_id']):r for line in path.read_text().splitlines() if (r:=json.loads(line))}
    rows=read(OUT/'predictions.json')
    for r in rows:
        gold=weights[r['photo'],r['food_id']]
        if (gold['person'],gold['meal'])!=(r['person'],r['meal']):
            raise ValueError('Identity mismatch')
        r['grams']=gold['grams']
    chosen=read(OUT/'selection.json')['selected']
    rates={r['id']:r['kcal_per_100g'] for r in read(NUTR)}
    keys={(r['photo'],r['food_id']) for r in read(CAL/'adapted/predictions.json')}
    subsets={'all':rows,'prior_204':[r for r in rows if (r['photo'],r['food_id']) in keys],'identified_local':[r for r in rows if r['has_local']]}
    if len(subsets['prior_204'])!=len(keys):
        raise ValueError('The historical supported comparison changed')
    output={}
    for k,rr in subsets.items():
        output[k]={a:metric(rr,a)|{'kcal_mae_from_grams':float(np.mean([abs(x['grams']-x[a])*rates[x['food_id']]/100 for x in rr])),
                     'challenger_minus_control_95_g':paired_interval(rr,chosen,a)} for a in ('name_median','person_balanced','menu_prior','menu_neighbors_9',BASE,chosen)}
    write_new(OUT/'result.json',{'selected':chosen,'subsets':output,'no_exact_name':sum(r['train_people']==0 for r in rows),
             'local_crop_available':sum(r['has_local'] for r in rows),'truth_sha256':digest(path),'prediction_sha256':lock['prediction_sha256']})
    print({k:{a:round(m['mae'],3) for a,m in v.items()} for k,v in output.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('extract','fit','score'))
    {'extract':extract,'fit':fit,'score':score}[cli.parse_args().phase]()
