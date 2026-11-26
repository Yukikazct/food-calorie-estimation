"""Replay the training-selected reference-photo rule on all prior DFood development menus."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel
from torch.nn.functional import normalize

from foodcal.context_mass import letterbox_tensor
from prepare_named_rgb_mass import BROAD, DINO, HISTORY, MENU, NUTR, OUT, ROOT, digest, read, rgb, write_new
from study_dfood_nonrice_mask_portions import MENU_LOCK, fit_menu, grouped_meals
from study_named_rgb_mass import load_data, priors, retrieval

RUN=ROOT/'runs/dfood_named_neighbors_development_v1'
SOURCE=OUT/'dfood'
REPEATS=128


def generate():
    RUN.mkdir(exist_ok=False)
    spec,base,query,all_photos,tokens,grams,names=load_data(SOURCE)
    training_ids=np.arange(len(base))
    old=read(SOURCE/'fitting/selection.json')
    if old['visual']!='nearest_9':
        raise ValueError('Only replay the training-selected nine-person rule')
    known_photo={p['photo']:i for i,p in enumerate(all_photos)}
    old_queries={q['photo'] for q in query['queries']}
    dfood_menu={f['id']:f for f in read(MENU)}
    name_code={n:i for i,n in enumerate(names)}
    plan=[p for p in read(BROAD) if p['role']=='development' and p['status']=='planned' and p['plate_bbox']]
    if len({p['meal'] for p in plan})!=len(plan) or len({p['component'] for p in plan})!=len(plan):
        raise ValueError('Development meal or foreground component reused')
    for f in ('meal','component','group','image_sha256','photo'):
        if {p[f] for p in plan}&{p[f] for p in base}:
            raise ValueError(f'Train and development overlap on {f}')
    from prepare_dishseg_pilot import difference_hash
    dh={difference_hash(rgb(r,'dfood')) for r in base}
    available=[]
    for r in plan:
        row=r | {'path':str((NUTR.parent/'dfood_tj_v3/portion_food_v1/photos'/f"{r['photo']}.png").relative_to(ROOT))}
        bits=difference_hash(rgb(row,'dfood'))
        if all((bits^d).bit_count()>5 for d in dh):
            available.append(row)
    plan=available
    write_new(RUN/'protocol.json',{'scope':'Broader reused development. Keep the training-selected nearest-nine rule fixed, all known target names. '
        'One most similar whole-meal RGB image per training person containing the same named food, median over nine. '
        'No full menu provided to retrieval. For the separate menu control use the official other menu names. Include portions without exact '
        'train name support using a train-only pooled prior, and report their number. Output photographs, controls and random-photo substitutions '
        'before decoding the original development weights. Same image benchmark already inspected for 12 meals; tabulate the other meals separately.',
        'photo_ablation':f'For every query draw a development photo from a different participant uniformly among eligible photos, {REPEATS} fixed draws. '
        'Predict the original named food from the unrelated photograph. Average absolute errors, not predictions, over the draws.',
        'query_photos':len(plan),'blocked_near_photos':len(available)!=len([p for p in read(BROAD) if p['role']=='development' and p['status']=='planned' and p['plate_bbox']]),
        'sha256':{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),SOURCE/'fitting/selection.json',SOURCE/'feature_receipt.json',
            SOURCE/'protocol.json',BROAD,MENU_LOCK,MENU)}})
    model=AutoModel.from_pretrained(DINO,local_files_only=True).to('mps').eval()
    torch.set_num_threads(3)
    source_vectors=[]
    for i in range(0,len(plan),8):
        group=plan[i:i+8]
        arg=torch.stack([letterbox_tensor(rgb(r,'dfood')) for r in group]).to('mps')
        with torch.inference_mode():
            vec=normalize(model(pixel_values=arg).last_hidden_state[:,0],dim=-1).cpu().numpy().astype(np.float16).astype(np.float32)
        for j,r in enumerate(group):
            if r['photo'] in old_queries and not np.allclose(vec[j],tokens[known_photo[r['photo']],0],atol=.0003):
                raise ValueError('Cannot reproduce a prior query image feature')
            source_vectors.append(tokens[known_photo[r['photo']],0] if r['photo'] in old_queries else vec[j])
    prior=priors(grams,training_ids)
    n=len(base)
    # Retrieval uses only the class token, no patch or answer information is needed.
    vectors=np.concatenate([tokens[:n,0],np.stack(source_vectors)])[:,None,:]
    combined=base+plan
    neighbors=retrieval(vectors,grams,combined,training_ids,np.arange(n,len(combined)),prior)['nearest_9']
    personal=defaultdict(lambda:defaultdict(list))
    for r in base:
        for k,g in r['grams'].items(): personal[k][r['group']].append(g)
    balanced={k:float(np.median([np.median(v) for v in gs.values()])) for k,gs in personal.items()}
    fallback=float(np.median(grams[:n][grams[:n]>0]))
    trainfile=HISTORY/'cohort_train.jsonl'
    if digest(trainfile)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][trainfile.name]:
        raise ValueError('Training menu changed')
    base_photos={r['photo'] for r in base}
    menu=fit_menu(grouped_meals([t for line in trainfile.read_text().splitlines() if (t:=json.loads(line))['id'] in base_photos]),read(MENU_LOCK)['selected'])
    lookup={}
    for r in read(SOURCE/'fitting/predictions.json'):
        lookup[all_photos[r['idx']]['photo'],r['name']]=r['values']['nearest_9']
    rng=np.random.default_rng(261126)
    donors=[rng.choice([j for j,s in enumerate(plan) if s['group']!=r['group']],REPEATS).tolist() for r in plan]
    predictions=[]
    for i,r in enumerate(plan):
        menu_keys=[f'dfood_{f:03d}' for f in r['menu_ids']]
        for food in r['menu_ids']:
            name=dfood_menu[food]['name']
            col=name_code.get(name)
            typical=float(prior[col]) if col is not None else fallback
            near=float(neighbors[i,col]) if col is not None else fallback
            key=f'dfood_{food:03d}'
            ref=menu['foods'].get(key)
            menu_prior=typical
            if ref:
                g=ref['intercept']+sum(ref['coefficients'].get(k,0.) for k in menu_keys if k!=key)
                menu_prior=float(np.clip(g,.4*ref['median'],2.5*ref['median']))
            if (r['photo'],name) in lookup and lookup[r['photo'],name]!=near:
                raise ValueError('Prior nine-person estimate changed')
            predictions.append({'photo':r['photo'],'person':r['group'],'meal':r['meal'],'food_id':food,'name':name,'rice':food in (0,15),
                'previous_query':r['photo'] in old_queries,'source_people':len(personal.get(name,{})),'strong_menu':bool(ref),
                'kcal_per_100g':dfood_menu[food]['kcal_per_100g'],'name_median':typical,'person_balanced':balanced.get(name,fallback),
                'menu_prior':menu_prior,'neighbors_9':near,'unrelated_photo_draws_g':neighbors[donors[i],col].tolist() if col is not None else [fallback]*REPEATS})
    write_new(RUN/'predictions.json',predictions)
    write_new(RUN/'prediction_receipt.json',{'sha256':digest(RUN/'predictions.json'),'protocol_sha256':digest(RUN/'protocol.json'),
        'replicated_previous_targets':len(lookup),'excluded_near_photos':sorted({p['photo'] for p in read(BROAD) if p['role']=='development' and p['status']=='planned'}-{p['photo'] for p in plan}),
        'read_development_grams':False})


def summarize(rows):
    methods=['name_median','person_balanced','menu_prior','neighbors_9','unrelated_photo']
    people=sorted({r['person'] for r in rows})
    errors={a:np.array([np.abs(np.asarray(r['unrelated_photo_draws_g'])-r['grams']).mean() if a=='unrelated_photo' else abs(r[a]-r['grams']) for r in rows]) for a in methods}
    rates=np.array([r['kcal_per_100g']/100 for r in rows])
    index=np.array([[r['person']==p for r in rows] for p in people]).astype(int)
    count=index.sum(1)
    pick=np.random.default_rng(261126).integers(0,len(count),size=(10000,len(count)))
    metrics={}
    for k,e in errors.items():
        sums=index @ e
        delta=index @ (errors['neighbors_9']-e)
        interval=np.quantile(delta[pick].sum(1)/count[pick].sum(1),[.025,.975]).tolist()
        metrics[k]={'mae_g':float(e.mean()),'person_mae_g':float((sums/count).mean()),'grams_induced_mae_kcal':float((e*rates).mean()),'neighbors_minus_control_95_g':interval}
    return {'portions':len(rows),'people':len(people),'meals':len({r['meal'] for r in rows}),'no_exact_train_name':sum(r['source_people']==0 for r in rows),'metrics':metrics}


def score():
    lock=read(RUN/'prediction_receipt.json')
    if digest(RUN/'predictions.json')!=lock['sha256'] or digest(RUN/'protocol.json')!=lock['protocol_sha256']:
        raise ValueError('Frozen inputs or predictions changed')
    rows=read(RUN/'predictions.json')
    file=HISTORY/'cohort_development.jsonl'
    if digest(file)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][file.name]:
        raise ValueError('Development source changed')
    query_photos={r['photo'] for r in rows}
    targets={(r['id'],r['food_id']):r for line in file.read_text().splitlines() if (r:=json.loads(line))['id'] in query_photos}
    if targets.keys()!={(r['photo'],r['food_id']) for r in rows} or len(targets)!=len(rows):
        raise ValueError('Changed scoring denominator')
    for r in rows:
        gt=targets[r['photo'],r['food_id']]
        if gt['meal']!=r['meal'] or gt['person']!=r['person']:
            raise ValueError('Different photo assignment')
        r['grams']=gt['grams']
    subsets={'all':rows,'new_to_named_query':[r for r in rows if not r['previous_query']], 'previous_query':[r for r in rows if r['previous_query']],
             'nonrice':[r for r in rows if not r['rice']], 'rice':[r for r in rows if r['rice']],
             'strong_menu':[r for r in rows if r['strong_menu']],'nine_or_more_train_people':[r for r in rows if r['source_people']>=9]}
    result={k:summarize(v) for k,v in subsets.items() if v}
    write_new(RUN/'result.json',{'subsets':result,'source_sha256':digest(file),'prediction_sha256':lock['sha256']})
    print({k:(v['portions'],{a:round(x['mae_g'],2) for a,x in v['metrics'].items()}) for k,v in result.items()})


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('phase',choices=('generate','score'))
    (generate if cmd.parse_args().phase=='generate' else score)()
