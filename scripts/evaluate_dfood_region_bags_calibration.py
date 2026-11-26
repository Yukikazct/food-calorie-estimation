"""Frozen WSDDN-inspired and whole-plate models on participant-separated historical calibration meals."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize
from transformers import AutoModel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.context_mass import letterbox_tensor
from extract_dfood_nonrice_auto_rois import plate_source,regions
from extract_dfood_region_identity_features import OUT as FEATURES, masked_crop, possible_lcd
from prepare_named_rgb_mass import DINO,MENU,read,rgb,write_new
from prepare_dishseg_pilot import difference_hash
from replay_dfood_rgb_market_rice import (MEALS,COMPONENTS,SPLITS,fit_heads,proposals)
from replay_dfood_photo_to_meal import OUT as ORIGINAL
from score_dfood_photo_menus import summarize,compare
from study_dfood_adapted_mask_portions import OPTIONS,WEIGHTS,LOCATION_RUN
from study_dfood_region_bags import OUT as BAGS,data,run_fold
from study_named_rgb_mass import priors,retrieval

OUT=ROOT/'runs/dfood_region_bags_calibration_v1'
CACHE=ROOT/'runs/chinese_portion_study_v1/features'
COMPONENT_AUDIT=COMPONENTS.with_name('component_audit.json')
RAW=ROOT/'data/raw/dfood_tj_v3/portion_food_v1/photos'
CHECKED_TABLE=ROOT/'data/processed/chinese_portions_v2/photos.json'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    assert read(BAGS/'selection.json')['best']==[True,36,.55]
    assert read(ORIGINAL/'selection.json')['best']==['logistic_0.1',.45]
    split={p:role for role,ids in read(SPLITS).items() for p in ids}
    original=read(COMPONENT_AUDIT)['retained']['calibration']; assert len(original)==101
    meals=read(MEALS);member=read(COMPONENTS);comp={p:c for c,ids in member.items() for p in ids}
    compare_to={p['photo']:p for p in read(FEATURES/'auto_plan.json') if p['role']=='train'}
    for p in read(LOCATION_RUN/'assignment.json')['train']:
        compare_to.setdefault(p['photo'],{'photo':p['photo'],'group':p['participant_group'],'meal':p['meal_group'],
                           'component':p['foreground_component'],'image_sha256':p['image_sha256']})
    train_people={r['group'] for r in compare_to.values()};train_meals={r['meal'] for r in compare_to.values()}
    train_comp={r['component'] for r in compare_to.values()};train_sha=set();train_hash={}
    for p,r in compare_to.items():
        source=RAW/(p+'.png'); sha=digest(source); assert sha==r['image_sha256'];train_sha.add(sha)
        with Image.open(source) as im:train_hash[p]=difference_hash(ImageOps.exif_transpose(im).convert('RGB'))
    eligible=[]; excluded=Counter(); failures=[]
    order=lambda *v:hashlib.sha256(('/'.join(('dfood-region-bags-calibration-20261126-v1',*v))).encode()).hexdigest()
    for p in sorted(original,key=lambda x:order('view',x)):
        assert split[p]=='calibration'
        c=comp[p];g=meals[p].split('-')[0]
        if {split.get(x) for x in member[c]}!={'calibration'} or c in train_comp:
            excluded['shared_or_unassigned_component']+=1; continue
        if g in train_people or meals[p] in train_meals:
            excluded['training_person_or_meal']+=1;continue
        path=RAW/(p+'.png'); sha=digest(path)
        with Image.open(path) as im:bits=difference_hash(ImageOps.exif_transpose(im).convert('RGB'))
        nearest=min((bits^b).bit_count() for b in train_hash.values())
        if sha in train_sha or nearest<=5:
            excluded['training_sha_or_near_rgb']+=1;continue
        if any(r['meal']==meals[p] or r['component']==c or r['image_sha256']==sha or (r['dhash']^bits).bit_count()<=5 for r in eligible):
            excluded['duplicate_meal_component_or_near_rgb']+=1;continue
        feature=CACHE/f'{p}.npz'
        with np.load(feature,allow_pickle=False) as f:
            assert str(f['source_sha'])==sha
            box=f['plate'].tolist() if 'plate' in f and f['plate'].size==4 else None
        eligible.append({'photo':p,'group':g,'meal':meals[p],'component':c,'path':str(path.relative_to(ROOT)),
                         'image_sha256':sha,'dhash':bits,'nearest_training_rgb_dhash':nearest,'plate_bbox':box,'plate_cache_sha256':digest(feature)})
    # Use every eligible calibration meal: frozen boxes and cached train descriptors make the whole cohort practical.
    rows=sorted(eligible,key=lambda r:order('meal',r['meal']))
    assert rows and len(rows)+sum(excluded.values())==len(original)
    OUT.mkdir(exist_ok=False)
    write_new(OUT/'worklist.json',rows)
    paths=[Path(__file__),BAGS/'protocol.json',BAGS/'selection.json',BAGS/'prediction_receipt.json',BAGS/'predictions.json',
           ORIGINAL/'selection.json',FEATURES/'protocol.json',FEATURES/'native_receipt.json',FEATURES/'automatic_receipt.json',
           FEATURES/'auto_plan.json',LOCATION_RUN/'assignment.json',WEIGHTS,DINO/'model.safetensors',COMPONENT_AUDIT,COMPONENTS,MEALS,SPLITS,
           ROOT/'scripts/study_dfood_region_bags.py',ROOT/'scripts/extract_dfood_region_identity_features.py',ROOT/'scripts/score_dfood_photo_menus.py',
           ROOT/'scripts/extract_dfood_nonrice_auto_rois.py',ROOT/'scripts/study_dfood_region_height_texture.py',ROOT/'scripts/replay_dfood_rgb_market_rice.py']
    write_new(OUT/'freeze.json',{'utc':stamp(),'calibration_previously_used':True,'test_images_or_weights_opened':False,'candidate':'Use prior [native supervision=true, epochs=36, threshold=.55]. Compare prior C=.1, threshold=.45 whole classifier; same original 418-image nine-person reference gallery. Recreate 89 historical development names/grams before scoring.',
        'input':'One original RGB, prior frozen automatically located plate/bowl box verified against original full PNG SHA, fixed adapted YOLO class-free crops, ellipse, screen masking and DINOv2-S per original extractor. Missing plate gives neither arm any outputs. No dish names, meal count or grams are provided.',
        'selection':'Use all retained.calibration images eligible after upstream role filter. Require all component images assigned solely to calibration. Exclude any train participant, meal, component, SHA or 64-bit raw RGB dHash <=5 across full train/native/locator gallery. Select one view per meal and component by salted hash; remove duplicate query SHA or near RGB. No menus or grams used in choosing.',
        'score':'Evaluate all selected meals against every source portion. Same missed/spurious/matched absolute errors and 4000 person-cluster resamples as development. Report also predeclared 3-to-5-dish subset matching earlier development scope, without deleting any meal from the primary analysis.',
        'candidate_count':len(original),'excluded':dict(excluded),'retained':len(rows),'people':len({r['group'] for r in rows}),'training_native_and_auto_reference_photos_checked':len(compare_to),
        'minimum_cross_training_rgb_dhash':min(r['nearest_training_rgb_dhash'] for r in rows),'worklist_sha256':digest(OUT/'worklist.json'),
        'inputs_sha256':{str(p.relative_to(ROOT)):digest(p) for p in paths}})
    print(len(rows),'calibration meals in',len({r['group'] for r in rows}),'people',dict(excluded),flush=True)


@torch.inference_mode()
def describe(rows):
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'ultralytics_config');os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    enc=AutoModel.from_pretrained(DINO,local_files_only=True).to('cpu').eval()
    detector=YOLO(str(WEIGHTS));whole={};local={}
    for i in range(0,len(rows),4):
        batch=[r for r in rows[i:i+4] if r['plate_bbox'] is not None]
        if not batch: continue
        plates=[plate_source(r) for r in batch]
        dets=detector.predict([a[0] for a in plates],device='cpu',**OPTIONS)
        for row,(im,ell,box,_),det in zip(batch,plates,dets,strict=True):
            masks=regions(det,ell,box)[1];screen=possible_lcd(im);views=[]
            for m in masks:
                clean=m&~screen
                if clean.sum()<32 or clean.sum()<.95*m.sum():continue
                y,x=np.nonzero(clean); bounds=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                views.append(letterbox_tensor(masked_crop(im,clean,bounds)))
            vec=enc(pixel_values=letterbox_tensor(rgb(row,'dfood'))[None]).last_hidden_state[:,0]
            whole[row['photo']]=normalize(vec,dim=-1)[0].cpu().half().float().numpy()
            chunks=[]
            for j in range(0,len(views),12):
                vec=enc(pixel_values=torch.stack(views[j:j+12])).last_hidden_state[:,0]
                chunks.append(normalize(vec,dim=-1).cpu().half().float().numpy())
            local[row['photo']]=np.concatenate(chunks) if chunks else np.empty((0,384),np.float32)
        if i%16==0 or i+4>=len(rows):print('Encoded',min(len(rows),i+4),'/',len(rows),flush=True)
    return whole,local


def predict():
    spec=read(OUT/'freeze.json');rows=read(OUT/'worklist.json')
    assert digest(OUT/'worklist.json')==spec['worklist_sha256'] and all(digest(ROOT/p)==h for p,h in spec['inputs_sha256'].items())
    torch.set_num_threads(2);cv2.setNumThreads(1)
    loc=[r for r in rows if r['plate_bbox'] is not None]
    global_new,local=describe(rows)
    train,dev,codes,gram,whole,_,tensors,native=data(); n=len(train); nd=len(dev)
    maxlen=max(tensors[0].shape[1],max([len(a) for a in local.values()]+[1]))
    records=train+dev+loc
    vec=np.concatenate((whole,np.stack([global_new[r['photo']] for r in loc])))
    regions=np.zeros((len(records),maxlen,384),np.float32);mask=np.zeros(regions.shape[:2],bool)
    regions[:n+nd,:tensors[0].shape[1]]=tensors[0].numpy();mask[:n+nd,:tensors[1].shape[1]]=tensors[1].numpy()
    for j,r in enumerate(loc,n+nd):
        v=local[r['photo']];regions[j,:len(v)]=v;mask[j,:len(v)]=True
    tensor=(torch.from_numpy(regions),torch.from_numpy(mask),torch.from_numpy(vec),tensors[3]);fit=np.arange(n);check=np.arange(n,len(records))
    scores=run_fold(train,fit,check,tensor,native,True,[36])[36]
    masses=retrieval(vec[:,None,:],gram,records,fit,check,priors(gram,fit))['nearest_9']
    model=fit_heads(whole[:n],gram[:n],[r['group'] for r in train]);model['codes']=np.array(codes)
    incumbent=proposals(model,vec[n:]);outputs={}
    for i,r in enumerate(records[n:]):
        bag=[{'food_id':codes[j],'estimated_g':float(masses[i,j]),'score':float(scores[i,j])} for j in np.argsort(-scores[i],kind='stable') if scores[i,j]>=.55]
        outputs[r['photo']]={'whole_image':incumbent[i],'region_bags':bag}
    previous=read(BAGS/'predictions.json');verified=Counter()
    simple=lambda arr:[(q['food_id'],q['estimated_g']) for q in arr]
    for old in previous:
        for arm in ('whole_image','region_bags'):
            assert simple(outputs[old['photo']][arm])==simple(old['suggestions'][arm]); verified[arm]+=len(old['suggestions'][arm])
    items=[{'photo':r['photo'],'person':r['group'],'meal':r['meal'],'image_sha256':r['image_sha256'],'plate_located':r['plate_bbox'] is not None,
            'local_region_count':len(local.get(r['photo'],[])),'suggestions':outputs.get(r['photo'],{'whole_image':[],'region_bags':[]})} for r in rows]
    write_new(OUT/'predictions.json',items)
    write_new(OUT/'prediction_lock.json',{'utc':stamp(),'sha256':digest(OUT/'predictions.json'),'freeze_sha256':digest(OUT/'freeze.json'),'photos':len(items),'located':len(loc),
       'previous_89_exact_proposal_names_order_and_grams':dict(verified),'calibration_labels_decoded_before_lock':0})
    print('Locked',len(items),'calibration predictions;',dict(verified),flush=True)


def score():
    lock=read(OUT/'prediction_lock.json');assert lock['sha256']==digest(OUT/'predictions.json')
    items=read(OUT/'predictions.json');lookup={r['photo']:r for r in items};assert len(lookup)==len(items)
    # Select exact role-approved record spans in the mixed-role source, before JSON decoding.
    expected=read(ROOT/'runs/chinese_portion_study_v1/feature_protocol.json')['photos_sha256']
    table=CHECKED_TABLE.read_bytes();assert hashlib.sha256(table).hexdigest()==expected
    offsets=list(re.finditer(rb'(?m)^  \{\n    "id": "(\d{6})",',table));truth={}
    opened=stamp()
    for i,m in enumerate(offsets):
        p=m[1].decode('ascii')
        if p not in lookup: continue
        end=table.index(b'\n  }',m.end())+4
        x=json.loads(table[m.start():end]);assert p==x['id'] and x['patient_group']==lookup[p]['person'] and p not in truth
        values={a['food_id']:a['grams'] for a in x['portions']};assert len(values)==len(x['portions']) and all(g>0 for g in values.values())
        truth[p]=values
    assert truth.keys()==lookup.keys();dens={x['id']:x['kcal_per_100g']/100 for x in read(MENU)};arms=('whole_image','region_bags');stats={a:[] for a in arms}
    for r in items:
        actual=truth[r['photo']]
        for arm in arms:
            pred={g['food_id']:g['estimated_g'] for g in r['suggestions'][arm]}; common=actual.keys() & pred.keys()
            delta={c:pred.get(c,0.)-actual.get(c,0.) for c in actual.keys()|pred.keys()}
            stats[arm].append({'photo':r['photo'],'person':r['person'],'portions':len(actual),'proposals':len(pred),'matched':len(common),'exact':actual.keys()==pred.keys(),
                'matched_error_g':sum(abs(delta[c]) for c in common),'all_grams':sum(abs(v) for v in delta.values()),
                'all_kcal':sum(abs(v)*dens[c] for c,v in delta.items()),'meal_error_g':abs(sum(delta.values())),
                'meal_error_kcal':abs(sum(v*dens[c] for c,v in delta.items())),'missed_g':sum(actual[c] for c in actual.keys()-pred.keys()),
                'extra_g':sum(pred[c] for c in pred.keys()-actual.keys())})
    reports={}
    for name,s in [('all',stats),('three_to_five_dishes',{a:[r for r in stats[a] if 3<=r['portions']<=5] for a in arms})]:
        reports[name]={'metrics':{a:summarize(s[a]) for a in arms},'people':len({r['person'] for r in s[arms[0]]}),'paired_people_bootstrap_95':compare(s[arms[0]],s[arms[1]])}
    write_new(OUT/'meal_errors.json',stats)
    write_new(OUT/'metrics.json',{'source_table_sha256':expected,'scoped_reference_read_utc':opened,'prediction_sha256':lock['sha256'],'historic_calibration_role':True,
         'other_reference_rows_decoded':0,'final_test_photos_or_weights_opened':False,'all_registered_and_secondary':reports})
    print(json.dumps(reports,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','predict','score'))
    {'freeze':freeze,'predict':predict,'score':score}[p.parse_args().stage]()
