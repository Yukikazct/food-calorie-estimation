"""Acquire unique, training-only DFood native instances from the two official ZIPs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from audit_dfood_mask_pseudolabels import FOREGROUND, MEALS, MENU, PARTICIPANTS, SPLITS, digest, read, write
from prepare_dfood_weighed_masks import NUTR, ROOT, VERIFIED, load_member, save, setup, verify
from prepare_dishseg_pilot import difference_hash
from study_dfood_reference_photo_delta import FEATURES, HISTORY

RUN = ROOT/'runs/dfood_expanded_training_regions_v1'
OLD = ROOT/'runs/dfood_train_assignment_controls_v1'
BLIND = ROOT/'runs/dfood_development_blind_binding_v1'
sys.path.append(str(BLIND))
from prepare import fetch_members


def freeze():
    RUN.mkdir(exist_ok=False)
    pairs, rgb, masks, ends = setup()
    stages = {p: k for k, values in read(SPLITS).items() for p in values}
    members = read(FOREGROUND/'source_components.json')
    group = {p: k for k, ids in members.items() for p in ids}
    allowed = set(read(PARTICIPANTS)['participants']['train'])
    meals = read(MEALS)
    old = {r['photo'] for r in read(OLD/'train_images.json')}
    target = read(BLIND/'private/native_assets.json')
    dev = [json.loads(s) for s in (HISTORY/'cohort_development.jsonl').read_text().splitlines()]
    dev_photos = {r['id'] for r in dev} | {r['nutr'] for r in target}
    dev_signatures = set()
    for photo in sorted(dev_photos):
        with Image.open(NUTR/'photos'/f'{photo}.png') as image:
            dev_signatures.add(difference_hash(image))
    dev_people = {r['person'] for r in (*dev, *target)}
    dev_meals = {r['meal'] for r in (*dev, *target)}
    dev_components = {r['component'] for r in (*dev, *target)}
    if allowed & dev_people:
        raise ValueError('Train and development roles share participants')
    candidates, excluded = [], Counter()
    for pair in pairs:
        p, seg = pair['nutr'], pair['seg']
        if stages.get(p) != 'train':
            continue
        meal, component = meals.get(p), group.get(p)
        if not meal or not component or {stages[i] for i in members[component] if i in stages} != {'train'}:
            excluded['ambiguous_source_component'] += 1
            continue
        person = meal.split('-')[0]
        if person not in allowed or person in dev_people or meal in dev_meals or component in dev_components:
            raise ValueError('Photo outside isolated train role')
        path = NUTR/'photos'/f'{p}.png'
        geom = FEATURES/f'{p}.npz'
        if not path.exists() or not geom.exists():
            excluded['source_rgb_or_plate_unavailable'] += 1
            continue
        signature = digest(path)
        with np.load(geom, allow_pickle=False) as data:
            plate = data['plate']
            if str(data['source_sha']) != signature:
                raise ValueError('Plate geometry from a different image')
            if plate.shape != (4,) or not np.isfinite(plate).all():
                excluded['no_valid_frozen_plate'] += 1
                continue
        with Image.open(path) as image:
            dh = difference_hash(image)
        if any((dh ^ other).bit_count() <= 5 for other in dev_signatures):
            excluded['near_development_rgb'] += 1
            continue
        try:
            for entry in (rgb[seg], masks[seg]):
                load_member(entry, ends, False)
            local = True
        except FileNotFoundError:
            local = False
        candidates.append(pair | {'person': person, 'meal': meal, 'component': component, 'role': 'train',
            'image_sha256': signature, 'dhash': f'{dh:016x}', 'plate_bbox': plate.tolist(),
            'rgb_offset': rgb[seg].header_offset, 'mask_offset': masks[seg].header_offset, 'local': local})
    selected, used_meals, used_components, hashes = [], set(), set(), set()
    # Retain previous reviewed views where available, then local source, then a stable photo ID.
    for r in sorted(candidates, key=lambda r: (r['nutr'] not in old, not r['local'], r['nutr'])):
        dh = int(r['dhash'],16)
        if r['meal'] in used_meals or r['component'] in used_components or any((dh ^ v).bit_count()<=5 for v in hashes):
            excluded['other_train_primary_or_similar'] += 1
            continue
        selected.append(r)
        used_meals.add(r['meal'])
        used_components.add(r['component'])
        hashes.add(dh)
    # Look up names by authorized image ID. Decode only these train records.
    from study_personal_weighed_history import allowed_photos
    source = {r['id']:r for r in allowed_photos({r['nutr'] for r in selected})}
    menu = {r['id']:r['name'] for r in read(MENU)}
    for r in selected:
        src = source[r['nutr']]
        if src['patient_group'] != r['person']:
            raise ValueError('Source menu and participant mismatch')
        codes = [i['food_id'] for i in src['portions']]
        r['menu'] = {str(i):menu[i] for i in sorted(set(codes))}
        r['unique_food_ids'] = sorted(k for k,v in Counter(codes).items() if v==1)
    write(RUN/'protocol.json', {'scope':'Only the frozen train role; one physical component and one meal per photo. '
          'Photos have frozen plate geometry. Exclude dHash <=5 within the selection and against reviewed plus earlier canonical development photos. '
          'Retain verified recognized menus separately from native instance semantics. No gram or proposed semantic label used for primary selection.',
          'photos':len(selected),'people':len({r['person'] for r in selected}),'already_local':sum(r['local'] for r in selected),
          'existing_assignment_train_overlap':len(old & {r['nutr'] for r in selected}), 'excluded':dict(excluded),
          'compared_development_photos': len(dev_photos), 'sources_sha256': {str(p.relative_to(ROOT)):digest(p) for p in
          (Path(__file__),SPLITS,PARTICIPANTS,MEALS,MENU,FOREGROUND/'source_components.json',OLD/'train_images.json',BLIND/'private/native_assets.json')},
          'selected':selected})
    print(len(selected),'train meals',len({r['person'] for r in selected}),'people',sum(r['local'] for r in selected),'cached',flush=True)


def acquire():
    protocol = read(RUN/'protocol.json')
    if any(digest(ROOT/p)!=d for p,d in protocol['sources_sha256'].items()):
        raise ValueError('Training region collection protocol changed')
    _, rgb, masks, ends = setup()
    cached = RUN/'assets'
    cached.mkdir(exist_ok=True)
    fragments = VERIFIED/'fragments'
    fragments.mkdir(exist_ok=True)
    def fetch(r):
        path = cached/f"{r['nutr']}.json"
        if path.exists():
            a = read(path)
            if digest(ROOT/a['mask_path']) != a['mask_sha256'] or digest(ROOT/a['nutr_path']) != a['image_sha256']:
                raise ValueError('Completed training asset changed')
            return
        fetch_members(r,rgb,masks,ends,fragments)
        a = verify(r,rgb,masks,ends,False)
        if a['image_sha256'] != r['image_sha256']:
            raise ValueError('Two original archives disagree on photo bytes')
        save(path,(json.dumps(a,ensure_ascii=False,indent=2)+'\n').encode())
    errors = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fetch,r):r['nutr'] for r in protocol['selected']}
        for i,future in enumerate(as_completed(futures),1):
            try:
                future.result()
            except (OSError,ValueError) as exc:
                errors[futures[future]] = str(exc)
            if i%8==0 or i==len(futures):
                print(f'{i}/{len(futures)} attempts, {len(errors)} errors, {len(list(cached.glob("*.json")))} verified',flush=True)
    status = {'protocol_sha256':digest(RUN/'protocol.json'),'expected':len(futures),'verified':len(list(cached.glob('*.json'))),'errors':errors}
    save(RUN/'acquisition.json',(json.dumps(status,ensure_ascii=False,indent=2)+'\n').encode())
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','acquire'))
    (freeze if p.parse_args().phase=='freeze' else acquire)()
