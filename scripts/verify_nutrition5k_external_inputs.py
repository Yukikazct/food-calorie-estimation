"""Independently verify the external scans, image identities and official group assignments without opening held answers."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT=Path(__file__).resolve().parents[1]
CAFE=ROOT/"runs/nutrition5k_cafe2_external_v1"
SIDE=ROOT/"runs/nutrition5k_mixed_side_external_v1"
TRAIN=ROOT/"runs/named_rgb_grams_v1/nutrition5k/train.json"
OLD=ROOT/"runs/food_r1_referred_ingredients_v1/nutrition5k_inputs.json"
PREVIOUS=ROOT/"runs/direct_mass_models_v1/vlm/nutrition5k_new_side/protocol.json"
OVERHEAD=ROOT/"data/processed/nutrition5k_mass_v1/manifest.csv"
RAW=ROOT/"data/raw/nutrition5k"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    content=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if path.exists() and path.read_text()!=content:
        raise ValueError("A previously verified file changed")
    path.write_text(content)


def sessions(ids):
    times=sorted((int(i.removeprefix("dish_")),i) for i in ids)
    blocks={}
    start=0
    for j,(t,i) in enumerate(times):
        if not j or t-times[j-1][0]>3600:
            start=j
        blocks[i]="capture_session_"+times[start][1]
    return blocks


def verify(cohort):
    directory=CAFE if cohort=="cafe2" else SIDE
    evidence=read(directory/"eligibility.json")
    qfile=directory/"queries.json"
    pfile=directory/"photos.json"
    assert digest(qfile)==evidence['queries_sha256']
    source_ids=RAW/"dish_ids"
    official={part:set((source_ids/"splits"/f"rgb_{part}_ids.txt").read_text().split()) for part in ('train','test')}
    by_cafe={i:set((source_ids/f"dish_ids_cafe{i}.txt").read_text().split()) for i in (1,2)}
    all_samples=set((source_ids/"dish_ids_all.txt").read_text().split())
    assert by_cafe[1]|by_cafe[2]==all_samples and not by_cafe[1]&by_cafe[2]
    assert official['train']|official['test']==by_cafe[1] and not official['train']&official['test']
    group_map=sessions(all_samples)
    photos=read(pfile)
    if cohort=='cafe2':
        assert digest(pfile)==read(directory/"full_menu_lock.json")['image_only_sha256']
        assert all(set(r)=={'group','photo','path','image_sha256'} for r in photos)
        src=read(RAW/'source_inventory.json')['objects']
        objects={o['name']:o for o in src}
    else:
        assert digest(pfile)==evidence['photos_sha256']
        videos=read(directory/'video_receipts.json')
    train={r['photo'] for r in read(TRAIN)}
    old={r['photo'] for r in read(OLD)}
    groups={group_map[i] for i in train|old}
    prior_side={r['id'] for r in read(PREVIOUS)['sample']}
    with OVERHEAD.open(newline='') as f:
        prior_overhead={r['dish_id'] for r in csv.DictReader(f)}
    ids={r['photo'] for r in photos}
    assert ids.isdisjoint(train|old)
    assert len(ids)==len(photos)
    held_groups={group_map[i] for i in ids}
    assert held_groups.isdisjoint(groups) and len(held_groups)==len(ids)
    assert all(group_map[r['photo']]==r['group'] for r in photos)
    assert ids.isdisjoint(prior_side|prior_overhead)
    broad_previous={group_map[i] for i in prior_side|prior_overhead}
    if cohort=='cafe2':
        assert ids<=by_cafe[2] and not (held_groups&broad_previous)
    else:
        assert ids<=official['test']
    lookup={r['photo']:r for r in photos}
    for r in photos:
        p=ROOT/r['path']
        data=p.read_bytes()
        assert hashlib.sha256(data).hexdigest()==r['image_sha256']
        if cohort=='cafe2':
            obj=objects[f"nutrition5k_dataset/imagery/realsense_overhead/{r['photo']}/rgb.png"]
            assert len(data)==int(obj['size']) and base64.b64encode(hashlib.md5(data).digest()).decode()==obj['md5Hash']
        else:
            import cv2
            receipt=videos[r['photo']];obj=receipt['object']
            vp=ROOT/"data/raw/nutrition5k_mixed_side_v1"/obj['name'].removeprefix('nutrition5k_dataset/')
            with vp.open('rb') as f:
                assert base64.b64encode(hashlib.file_digest(f,'md5').digest()).decode()==obj['md5Hash']
            cap=cv2.VideoCapture(str(vp))
            try:
                ok,frame=cap.read()
                assert ok
            finally:
                cap.release()
            with Image.open(p) as im:
                assert np.array_equal(np.asarray(im.convert('RGB')),frame[:,:,::-1])
    qs=read(qfile)
    assert {r['photo'] for r in qs}==ids and len(qs)==len(ids)*3
    assert len({r['query_id'] for r in qs})==len(qs)
    forbidden={'grams','weight','kcal','rank','truth','label','menu'}
    assert all(not (set(q)&forbidden) for q in qs)
    for r in qs:
        assert r['image_sha256']==lookup[r['photo']]['image_sha256'] and r['group']==lookup[r['photo']]['group']
        same=[q for q in qs if q['photo']==r['photo']]
        assert len(same)==3 and len({q['target_name'] for q in same})==3
    result={'role':cohort,'input_sha256':digest(qfile),'selected_photos':len(ids),'selected_distinct_sessions':len(held_groups),
        'prior_training_images':len(train),'prior_30_query_photos':len(old),'scope_previous_singleton_side_frames':len(prior_side),
        'previous_overhead_manifest':len(prior_overhead),'overlap_with_fit_or_old_query_sessions':len(held_groups&groups),
        'overlap_with_historical_overhead_or_side_sessions':len(held_groups&broad_previous),
        'actual_google_object_checksum_verifications':len(ids),'unique_queries':len(qs),'held_weights_opened':False,
        'weakness':'An external foundation model may have seen the public photos in its pretraining. The sessions are clock-derived, not released plate IDs.'}
    write(directory/'independent_input_verification.json',result)
    return result


@torch.inference_mode()
def side_local():
    from infer_nutrition5k_single_rgb import load_model,one
    with (ROOT/'runs/nutrition5k_named_mass_single_rgb_v2/model.json').open() as f:
        config=json.load(f)
    names=config['names']
    local,net,encoder=load_model('cpu')
    assert local['names']==names
    train=read(TRAIN)
    baseline={n:float(np.median([r['grams'][n] for r in train if n in r['grams']])) for n in names}
    torch.set_num_threads(2)
    pred=[]
    r=verify('side')
    inputs=read(SIDE/'queries.json')
    for photo in read(SIDE/'photos.json'):
        with Image.open(ROOT/photo['path']) as im:
            raw=ImageOps.exif_transpose(im).convert('RGB')
        out,_=one(raw,encoder,net,'cpu')
        for q in inputs:
            if q['photo']!=photo['photo']:
                continue
            n=q['target_name'].casefold()
            pred.append({'query_id':q['query_id'],'photo':q['photo'],'group':q['group'],'target_name':n,
              'candidate':float(out[names.index(n)]) if n in baseline else None,'name_median':baseline.get(n)})
    write(SIDE/'local_predictions.json',pred)
    write(SIDE/'local_lock.json',{'input_sha256':r['input_sha256'],'raw_rgb':len(pred)//3,'queries':len(pred),
          'local_supported':sum(x['candidate'] is not None for x in pred),'device':'cpu raw one image at a time',
          'model_sha256':config['head_sha256'],'local_payload_sha256':digest(SIDE/'local_predictions.json'),'answer_key_used_for_prediction':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("cafe2","side","side-local"))
    x=p.parse_args().phase
    if x=='side-local':
        side_local()
    else:
        print(json.dumps(verify(x),indent=2))
