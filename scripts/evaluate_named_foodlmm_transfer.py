"""Evaluate a named-dish portion readout on verified DFood meals, split by participant."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from evaluate_foodlmm_mass import (ROOT, REVISION, QUESTION, ANSWER, Readout, digest, image_patches,
                                   load_vision, reference_image, store)

EXPERIMENT = ROOT/'runs/named_foodlmm_transfer_v1'
PLATES = ROOT/'runs/chinese_portion_study_v1/features'
DATA = ROOT/'data/processed/chinese_portions_v2/photos.json'
SPLITS = ROOT/'runs/chinese_portion_study_v1/menu/splits.json'
MEALS = ROOT/'data/processed/chinese_plate_meals_v1/meals.json'
MENU = ROOT/'data/chinese_portion_menu.json'
RAW = ROOT/'data/raw/dfood_tj_v3/portion_food_v1/photos'
PENALTIES = [1, 10, 100, 1000]


def read(path):
    return json.loads(path.read_text())


def group_rows(part, split, data, meals, menu):
    dishes = defaultdict(list)
    for image_id in split[part]:
        photo = data[image_id]
        if image_id not in meals:
            continue
        weights = defaultdict(float)
        for portion in photo['portions']:
            weights[portion['food_id']] += portion['grams']
        for food, grams in weights.items():
            if 0 < grams <= 5000 and food in menu:
                dishes[meals[image_id], food].append((image_id, grams))
    rows = []
    for (meal, food), options in sorted(dishes.items()):
        image_id, grams = min(options, key=lambda p:sha256(('foodlmm-transfer-v1/'+p[0]).encode()).hexdigest())
        with np.load(PLATES/(image_id+'.npz'), allow_pickle=False) as f:
            if f['plate'].size != 4:
                continue
            sha = str(f['source_sha'])
        rows.append({'id':image_id,'meal':meal,'group':data[image_id]['patient_group'],'food':food,
                     'name':menu[food]['name_en'].lower(),'name_zh':menu[food]['name'],'grams':grams,
                     'sha256':sha,'partition':part})
    return rows


def plan():
    data = {r['id']:r for r in read(DATA)}
    split, meals = read(SPLITS), read(MEALS)
    menu = {r['id']:r for r in read(MENU)['foods']}
    train = group_rows('train',split,data,meals,menu)
    counts, people = defaultdict(set), defaultdict(set)
    for r in train:
        counts[r['food']].add(r['meal'])
        people[r['food']].add(r['group'])
    foods = sorted(k for k in counts if len(counts[k])>=10 and len(people[k])>=5)
    dev = group_rows('development',split,data,meals,menu)
    train = [r for r in train if r['food'] in foods]
    dev = [r for r in dev if r['food'] in foods]
    for key in ('group','meal','sha256'):
        if {r[key] for r in train} & {r[key] for r in dev}:
            raise ValueError('Train/development overlap: '+key)
    protocol = {'revision':REVISION,'source_digests':{p.name:digest(p) for p in (DATA,SPLITS,MEALS,MENU)},
                'task':'One confirmed menu name. Fixed plate crop with peripheral scale removed. One representative per meal/dish chosen by a hash independent of grams.',
                'eligibility':'At least 10 training meals and 5 training participants. Existing training/development split, final test untouched.',
                'readout':'Frozen FoodLMM Q3 penultimate-position projected vector (256). Class median plus ridge on visual features centered within the training dish; scaling calculated on training only.',
                'model_selection':'Five participant folds within training. Choose ridge penalty minimizing mean participant MAE; one locked development comparison.',
                'acceptance':'Both sample and participant-balanced development MAE must improve at least 5% against the same-food training median; paired participant bootstrap upper 95% bound of change must be <0. No deployment or final-label access on failure.',
                'penalties':PENALTIES, 'eligible_foods':foods,'rows':train+dev}
    dst = EXPERIMENT/'protocol.json'
    if dst.exists() and read(dst)!=protocol:
        raise ValueError('Protocol differs from the frozen file')
    store(dst,protocol)
    print('Locked training and development meal/dish pairs',len(train),len(dev),'classes',len(foods),flush=True)
    return protocol['rows']


def extract(rows):
    import torch
    features = EXPERIMENT/'clip'
    features.mkdir(exist_ok=True)
    model, processor = load_vision()
    for r in {r['id']:r for r in rows}.values():
        dst = features/(r['id']+'.npy')
        if dst.exists():
            continue
        src = RAW/(r['id']+'.png')
        if digest(src)!=r['sha256']:
            raise ValueError('Source photo digest mismatch')
        with Image.open(src) as im:
            plate = reference_image(ImageOps.exif_transpose(im).convert('RGB'),'plate',r)
        tmp = dst.with_suffix('.tmp.npy')
        np.save(tmp,image_patches(plate,model,processor))
        tmp.replace(dst)
    del model, processor
    torch.mps.empty_cache()
    print('Plate images encoded',len(list(features.glob('*.npy'))),flush=True)
    reader = Readout()
    dest = EXPERIMENT/'readouts'
    dest.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        dst = dest/f"{r['id']}-{r['food']}.npy"
        if dst.exists():
            continue
        clip = np.load(features/(r['id']+'.npy'),allow_pickle=False)
        name = r['name']
        x = reader.inputs(clip,QUESTION.format(name=name),ANSWER.format(name=name))
        h = reader.lm.model(None,input_embeddings=x)[:,-1]
        z = reader.linear(reader.mx.maximum(reader.linear(h,'model.text_hidden_fcs.0.0'),0),'model.text_hidden_fcs.0.2')
        g = reader.linear(z,'mass_head')
        vec = np.append(np.array(z,dtype=np.float32).ravel(),g.item()).astype(np.float32)
        if vec.shape!=(257,) or not np.isfinite(vec).all():
            raise ValueError('Invalid named readout')
        tmp = dst.with_suffix('.tmp.npy')
        np.save(tmp,vec)
        tmp.replace(dst)
        if (i+1)%100==0:
            print('Readouts',i+1,'/',len(rows),flush=True)


def transform(train, evaluation, features, foods, grams, penalty):
    priors, centers = {}, {}
    for food in np.unique(foods[train]):
        t = train[foods[train]==food]
        priors[food] = np.median(grams[t])
        centers[food] = features[t].mean(0)
    global_center = features[train].mean(0)
    global_prior = np.median(grams[train])
    def centered(indices):
        x = features[indices]-np.stack([centers.get(f,global_center) for f in foods[indices]])
        prior = np.array([priors.get(f,global_prior) for f in foods[indices]])
        return x,prior
    x,y0 = centered(train)
    v,prior = centered(evaluation)
    scale = max(np.sqrt(np.mean(np.sum(x*x,axis=1))),1e-8)
    x, v = x/scale,v/scale
    beta = np.linalg.solve(x.T@x + penalty*np.eye(x.shape[1]), x.T@(grams[train]-y0))
    return np.clip(prior+v@beta,1,5000),prior


def scores(target, pred, groups):
    err = abs(target-pred)
    return {'mae':float(err.mean()),'participant_mae':float(np.mean([err[groups==g].mean() for g in set(groups)])),
            'p90':float(np.percentile(err,90)),'bias':float((pred-target).mean())}


def evaluate(rows):
    vec = np.stack([np.load(EXPERIMENT/'readouts'/f"{r['id']}-{r['food']}.npy",allow_pickle=False) for r in rows]).astype('float64')
    features,raw = vec[:,:-1],vec[:,-1]
    foods,groups = (np.array([r[k] for r in rows]) for k in ('food','group'))
    grams = np.array([r['grams'] for r in rows])
    split = np.array([r['partition'] for r in rows])
    train,dev = np.where(split=='train')[0],np.where(split=='development')[0]
    people = sorted(set(groups[train]),key=lambda g:sha256(('foodlmm-fold-v1/'+g).encode()).digest())
    cv = {}
    for penalty in PENALTIES:
        oof = np.full(len(rows),np.nan)
        for fold in range(5):
            hold = np.isin(groups[train],people[fold::5])
            oof[train[hold]],_ = transform(train[~hold],train[hold],features,foods,grams,penalty)
        cv[penalty] = scores(grams[train],oof[train],groups[train])
    penalty = min(PENALTIES,key=lambda v:cv[v]['participant_mae'])
    pred,prior = transform(train,dev,features,foods,grams,penalty)
    results = {name:scores(grams[dev],p,groups[dev]) for name,p in [('adapted',pred),('prior',prior),('upstream',raw[dev])]}
    delta = abs(pred-grams[dev])-abs(prior-grams[dev])
    dev_people = sorted(set(groups[dev]))
    patient_delta = np.array([delta[groups[dev]==p].mean() for p in dev_people])
    boot = np.random.default_rng(9571).choice(patient_delta,(20000,len(dev_people))).mean(1)
    ci = np.quantile(boot,[.025,.975]).tolist()
    passed = all(results['adapted'][k] <= .95*results['prior'][k] for k in ('mae','participant_mae')) and ci[1]<0
    detail = [{**rows[j],'upstream':raw[j],'estimate':pred[i],'prior':prior[i]} for i,j in enumerate(dev)]
    store(EXPERIMENT/'development_predictions.json', detail)
    result = {'groups':len(dev_people),'train':len(train),'development':len(dev),'dish_names':len(set(foods[dev])),
              'train_only_selection':cv,'chosen_penalty':penalty,'development_metrics':results,
              'participant_paired_bootstrap_ci_grams':ci,'passed':bool(passed),'final_test_accessed':False}
    store(EXPERIMENT/'development_metrics.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['plan','extract','evaluate'])
    stage=cli.parse_args().stage
    rows=plan() if stage=='plan' else read(EXPERIMENT/'protocol.json')['rows']
    if stage=='extract': extract(rows)
    if stage=='evaluate': evaluate(rows)
