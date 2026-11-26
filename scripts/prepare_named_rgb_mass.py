"""Prepare named-target RGB inputs for a single-photo weighed-portion comparison."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from foodcal.dino_patch_features import encode_single_rgb_batch

from foodcal.chinese_portions import DINO_SHA
from extract_dfood_nonrice_auto_rois import plate_source
from prepare_dishseg_pilot import difference_hash
from prepare_food_r1_referred_ingredients import BROAD, MANIFEST, METADATA, NUTR, SPLITS, parts
from prepare_nutrition5k_mass import capture_groups
from study_dfood_nonrice_mask_portions import HISTORY, ROOT, digest, read, write_new
from study_dfood_region_height_texture import possible_lcd

OUT = ROOT / 'runs/named_rgb_grams_v1'  # Historical callers read explicit frozen v1 artifacts.
CURRENT_OUT = ROOT / 'runs/named_rgb_grams_v2'
FEATURE_VERSION = 'dinov2-small-local-2x2-contiguous-v2'
QUERY = ROOT / 'runs/food_r1_referred_ingredients_v1'
DINO = ROOT / 'models/dinov2-small'
MENU = ROOT / 'data/processed/chinese_portions_v2/menu.json'


def load_queries(dataset):
    path = QUERY / f'{dataset}_inputs.json'
    if digest(path) != read(QUERY/'protocol.json')['outputs_sha256'][path.name]:
        raise ValueError('Public comparison query inputs changed')
    queries = read(path)
    lookup = {}
    for r in queries:
        q = {k:r[k] for k in ('photo','group','path','image_sha256')}
        if lookup.setdefault(r['photo'],q) != q:
            raise ValueError('Mixed source photos for one query')
    return list(lookup.values()),[{k:r[k] for k in ('query_id','photo','target_name')} for r in queries]


def nutrition_rows(queries):
    names = {k:set((SPLITS/f'rgb_{k}_ids.txt').read_text().split()) for k in ('train','test')}
    groups = capture_groups(names['train'] | names['test'])
    touched = {groups[r['photo']] for r in queries}
    if any(r['photo'] not in names['test'] for r in queries):
        raise ValueError('A query is outside official test')
    with MANIFEST.open(newline='') as stream:
        source = list(csv.DictReader(stream))
    train = {r['dish_id']:r for r in source if r['official_split']=='train' and r['dish_id'] in names['train'] and groups[r['dish_id']] not in touched}
    occurrences = {i:[] for i in train}
    for path in METADATA:
        with path.open(newline='') as stream:
            for raw in csv.reader(stream):
                if raw[0] in train:
                    occurrences[raw[0]].append(raw)
    rows, rejected = [], Counter()
    for photo,r in sorted(train.items()):
        if len(occurrences[photo])!=1:
            raise ValueError('Official train source photo has an ambiguous row')
        orig, = occurrences[photo]
        try:
            labels = parts(orig)
        except ValueError:
            rejected['invalid_official_ingredient_row']+=1
            continue
        if not labels or abs(sum(x['grams'] for x in labels)-float(orig[2]))>max(1.,.02*float(orig[2])):
            rejected['missing_or_disagrees_with_total']+=1
            continue
        grams = defaultdict(float)
        for item in labels:
            grams[item['name'].casefold()] += item['grams']
        rows.append({'photo':photo,'group':groups[photo],'path':r['image_path'],'image_sha256':r['sha256'],
                     'components_in_order':[[a['ingredient_id'],a['grams']] for a in labels],
                     'last_added_name':labels[-1]['name'].casefold(), 'grams':dict(grams)})
    return rows,rejected


def dfood_rows(queries):
    file = HISTORY/'cohort_train.jsonl'
    if digest(file)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][file.name]:
        raise ValueError('Frozen DFood training mass source changed')
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    grams = defaultdict(dict)
    meta = {}
    names = {r['id']:r['name'] for r in read(MENU)}
    for r in rows:
        p,f = r['id'],r['food_id']
        if names[f] in grams[p]:
            raise ValueError('Ambiguous named training portions')
        grams[p][names[f]]=r['grams']
        meta[p]=(r['person'],r['meal'],r['component'])
    candidates = [p for p in read(BROAD) if p['role']=='train' and p['status']=='planned' and p['plate_bbox']]
    known = {q['group'] for q in queries}
    dev = [x for x in read(BROAD) if x['role']=='development']
    groups = {r['meal'] for r in dev}|{r['component'] for r in dev}
    accepted = []
    for r in candidates:
        p = r['photo']
        if meta[p]!=(r['group'],r['meal'],r['component']) or r['group'] in known or r['meal'] in groups or r['component'] in groups:
            raise ValueError('DFood train/development identity mismatch')
        if sorted(r['menu_ids'])!=sorted(x['food_id'] for x in rows if x['id']==p):
            raise ValueError('Named weights and plate menu differ')
        accepted.append({'photo':p,'group':r['group'],'meal':r['meal'],'component':r['component'],
                         'path':str((NUTR.parent/'dfood_tj_v3/portion_food_v1/photos'/f'{p}.png').relative_to(ROOT)),
                         'image_sha256':r['image_sha256'],'plate_bbox':r['plate_bbox'],'grams':grams[p]})
    return accepted,Counter()


def rgb(row, dataset):
    path = ROOT/row['path']
    if digest(path)!=row['image_sha256']:
        raise ValueError(f'Unexpected RGB bytes: {path}')
    if 'plate_bbox' in row:
        image = plate_source(row)[0]
    else:
        with Image.open(path) as src:
            image = src.convert('RGB')
    if dataset=='dfood':
        marked = possible_lcd(image)
        image = Image.fromarray(np.where(marked[:,:,None],(122,117,106),np.asarray(image)).astype(np.uint8))
    return image


def freeze(dataset):
    out = CURRENT_OUT/dataset
    photos,queries=load_queries(dataset)
    candidates,excluded = nutrition_rows(photos) if dataset=='nutrition5k' else dfood_rows(photos)
    source_dh={difference_hash(rgb(r,dataset)) for r in photos}
    # Cross-group near copies share a fold; no score can select hyperparameters on the same physical view.
    dhashes = {}
    rows=[]
    for r in candidates:
        bit=difference_hash(rgb(r,dataset))
        if any((bit^other).bit_count()<=5 for other in source_dh):
            excluded['near_query_rgb']+=1
            continue
        dhashes[r['photo']]=bit
        rows.append(r)
    groups = {r['group']:r['group'] for r in rows}
    def root(key):
        while groups[key]!=key:
            key=groups[key]
        return key
    for i,r in enumerate(rows):
        for s in rows[:i]:
            if r['group']==s['group']:
                continue
            same_component=dataset=='dfood' and r['component']==s['component']
            if same_component or (dhashes[r['photo']]^dhashes[s['photo']]).bit_count()<=5:
                a,b=sorted((root(r['group']),root(s['group'])))
                groups[b]=a
    for r in rows:
        r['validation_group']=root(r['group'])
    # Split by groups, balance dish counts without looking at any masses.
    blocks=Counter(r['validation_group'] for r in rows)
    folds=[[] for _ in range(4)]
    loads=[0]*4
    for g,n in sorted(blocks.items(),key=lambda pair:(-pair[1],pair[0])):
        fold=min(range(4),key=loads.__getitem__)
        folds[fold].append(g)
        loads[fold]+=n
    if min(loads)==0:
        raise ValueError('Insufficient independent groups for the frozen folds')
    out.mkdir(parents=True,exist_ok=True)
    write_new(out/'train.json',rows)
    write_new(out/'query.json',{'photos':photos,'queries':queries})
    prereqs = (Path(__file__), ROOT/'foodcal/dino_patch_features.py',QUERY/'protocol.json',QUERY/f'{dataset}_inputs.json',
               DINO/'config.json',DINO/'model.safetensors',ROOT/'scripts/study_dfood_region_height_texture.py',
               *((MANIFEST,*METADATA,SPLITS/'rgb_train_ids.txt',SPLITS/'rgb_test_ids.txt') if dataset=='nutrition5k' else
                 (HISTORY/'cohort_train.jsonl',BROAD,MENU)))
    if digest(DINO/'model.safetensors')!=DINO_SHA:
        raise ValueError('DINO weights changed')
    write_new(out/'protocol.json',{'dataset':dataset,'train_photos':len(rows),'train_groups':len(groups),'fold_group_count':len(blocks),
          'largest_fold_group':max(blocks.values()),'folds':folds,'fold_photo_counts':loads,'excluded':dict(excluded),'query_photos':len(photos),
          'question':'Given exactly one target name and RGB image, estimate its weighed grams. No other menu names, weighed rank, '
          'depth, box, reference contour, or meal total at inference. Only official training labels, filter source overlap and pixel-near copies. '
          'Nutrition5k session groups are recomputed on all official RGB IDs. DFood trains on prior isolated participants. '
          'Use consistent letterbox, frozen DINOv2-S patch/CLS, and redact the potential blue scale screen in DFood RGB. '
          'Training-only cross-validation, separate model selection before opening either comparison answer key.',
          'feature_version':FEATURE_VERSION,'feature_spec':'224 by 224 normalized letterbox, class token and 8 by 8 mean-pooled 2 by 2 patch tokens; all vectors unit normalized.',
          'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in prereqs},'train_sha256':digest(out/'train.json'),'query_sha256':digest(out/'query.json')})
    print(dataset,'train',len(rows),'groups',len(groups),'folds',loads,'largest block',max(blocks.values()),'excluded',dict(excluded),flush=True)


def extract(dataset,device):
    from transformers import AutoModel
    out=CURRENT_OUT/dataset
    spec=read(out/'protocol.json')
    if spec.get('feature_version')!=FEATURE_VERSION or digest(out/'train.json')!=spec['train_sha256'] or digest(out/'query.json')!=spec['query_sha256'] or any(digest(ROOT/p)!=v for p,v in spec['source_sha256'].items()):
        raise ValueError('Frozen comparison inputs changed')
    rows=read(out/'train.json')+read(out/'query.json')['photos']
    if len({r['photo'] for r in rows})!=len(rows):
        raise ValueError('A feature extraction photo occurs in both roles')
    cache=out/'tokens'
    cache.mkdir(exist_ok=True)
    model=AutoModel.from_pretrained(DINO,local_files_only=True).to(device).eval()
    torch.set_num_threads(3)
    todo=[r for r in rows if not (cache/f"{r['photo']}.npz").exists()]
    with torch.inference_mode():
        for i in range(0,len(todo),8):
            group=todo[i:i+8]
            result=encode_single_rgb_batch([rgb(r,dataset) for r in group],model,device,validate=True)
            for r,arr in zip(group,result,strict=True):
                path=cache/f"{r['photo']}.npz"
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as stream:
                    np.savez(stream,tokens=arr,source_sha256=r['image_sha256'],feature_version=FEATURE_VERSION)
                tmp.replace(path)
            if i%128==0 or i+8>=len(todo):
                print(dataset,'extracted',min(i+8,len(todo)),'/',len(todo),flush=True)
    hashes={}
    for r in rows:
        path=cache/f"{r['photo']}.npz"
        with np.load(path,allow_pickle=False) as data:
            if 'feature_version' not in data or str(data['feature_version'])!=FEATURE_VERSION or str(data['source_sha256'])!=r['image_sha256'] or data['tokens'].shape!=(65,384) or not np.isfinite(data['tokens']).all():
                raise ValueError('Corrupt token cache')
        hashes[r['photo']]=digest(path)
    write_new(out/'feature_receipt.json',{'protocol_sha256':digest(out/'protocol.json'),'device':device,'feature_version':FEATURE_VERSION,'individual_cpu_pool_checks':len(rows),'sha256':hashes})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','extract'))
    cli.add_argument('dataset',choices=('nutrition5k','dfood'))
    cli.add_argument('--device',choices=('cpu','mps'),default='mps')
    args=cli.parse_args()
    if args.phase=='freeze':
        freeze(args.dataset)
    else:
        extract(args.dataset,args.device)
