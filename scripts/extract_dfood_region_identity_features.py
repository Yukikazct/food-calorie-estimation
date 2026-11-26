"""Freeze image-only proposal descriptors and training-only native instance descriptors."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from transformers import AutoModel

from foodcal.context_mass import letterbox_tensor
from prepare_named_rgb_mass import BROAD,DINO,ROOT,digest,read,write_new
from extract_dfood_nonrice_auto_rois import plate_source,regions
from study_dfood_adapted_mask_portions import OPTIONS,WEIGHTS
from study_dfood_region_height_texture import possible_lcd
from study_flic_portion_depth import masked_crop

OUT=ROOT/'runs/dfood_full_menu_regions_v1'
EXTRA=ROOT/'runs/dfood_expanded_training_regions_v1'
OLD=ROOT/'runs/dfood_train_assignment_controls_v1'
OLD_DEV=ROOT/'runs/dfood_reviewed_development_localization_v1'


def freeze():
    OUT.mkdir(exist_ok=False)
    # Do not include menu names, weight records, or native dev masks in the inference plan.
    auto={r['photo']:{k:r[k] for k in ('photo','role','group','meal','component','image_sha256','plate_bbox')}
          for r in read(BROAD) if r['status']=='planned'}
    reviewed=read(ROOT/'runs/dfood_development_blind_binding_v1/private/native_assets.json')
    native={}
    old={r['photo']:r for r in read(OLD/'train_images.json')}
    for path in sorted((EXTRA/'assets').glob('*.json')):
        r=read(path)
        native[r['nutr']]={'photo':r['nutr'],'role':'train','group':r['person'],'meal':r['meal'],'component':r['component'],
            **{k:r[k] for k in ('image_sha256','mask_sha256','mask_path','plate_bbox')}}
    for p,r in old.items():
        native.setdefault(p,{'photo':p,'role':'train','group':r['person'],'meal':r['meal'],'component':r['component'],
            **{k:r[k] for k in ('image_sha256','mask_sha256','mask_path','plate_bbox')}})
    for p,r in native.items():
        auto.setdefault(p,{k:v for k,v in r.items() if k not in ('mask_path','mask_sha256')})
    for r in read(OLD_DEV/'protocol.json')['inputs']:
        p=r['photo']; meta=next(x for x in reviewed if x['nutr']==p)
        auto.setdefault(p,{'photo':p,'role':'development','group':meta['person'],'meal':meta['meal'],'component':meta['component'],
            'image_sha256':r['image_sha256'],'plate_bbox':r['plate_bbox']})
    for k in ('photo','group','meal','component','image_sha256'):
        if {r[k] for r in auto.values() if r['role']=='development'} & {r[k] for r in auto.values() if r['role']=='train'}:
            raise ValueError('Source roles overlap at '+k)
    write_new(OUT/'auto_plan.json',list(auto.values()))
    write_new(OUT/'native_train_plan.json',list(native.values()))
    write_new(OUT/'protocol.json',{'scope':'All automatically proposed regions use the same fixed YOLO contour checkpoint, thresholds, '
        'automatic plate box, native grid and DINOv2-S as the prior food segmentation study. The automatic branch receives RGB pixels '
        'and automatic plate boxes only. The extra training descriptor branch uses native source region IDs without any dish names or grams. '
        'Any later semantic association is handled independently. Never reveal development native contours in image-only feature extraction.',
        'auto_photos':len(auto),'native_train_photos':len(native),'config':OPTIONS,'inputs_sha256':{str(p.relative_to(ROOT)):digest(p) for p in
        (Path(__file__),DINO/'model.safetensors',WEIGHTS,OUT/'auto_plan.json',OUT/'native_train_plan.json')}})


def extract(device):
    spec=read(OUT/'protocol.json')
    if any(digest(ROOT/k)!=v for k,v in spec['inputs_sha256'].items()):
        raise ValueError('Source weights or image plans changed')
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'ultralytics_config')
    os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    encoder=AutoModel.from_pretrained(DINO,local_files_only=True).to(device).eval()
    detector=YOLO(str(WEIGHTS))
    for phase,filename in [('native','native_train_plan.json'),('automatic','auto_plan.json')]:
        cache=OUT/phase
        cache.mkdir(exist_ok=True)
        plan=read(OUT/filename)
        todo=[r for r in plan if not (cache/f"{r['photo']}.npz").exists()]
        with torch.inference_mode():
            for i in range(0,len(todo),4):
                batch=todo[i:i+4]
                plates=[plate_source(r) for r in batch]
                outputs=detector.predict([p[0] for p in plates],device=device,**OPTIONS) if phase=='automatic' else [None]*len(batch)
                tensors=[]; metadata=[]
                for row,(im,ell,box,_),det in zip(batch,plates,outputs,strict=True):
                    x0,y0,x1,y1=box
                    if phase=='native':
                        path=ROOT/row['mask_path']
                        if digest(path)!=row['mask_sha256'] or row['role']!='train':
                            raise ValueError('Unexpected native training region')
                        with Image.open(path) as raw:
                            mask=np.array(raw)[y0:y1,x0:x1]
                        ids=sorted(int(k) for k in np.unique(mask) if k)
                        masks=[(mask==key)&ell for key in ids]
                        conf=np.ones(len(ids),np.float32)
                    else:
                        props,masks=regions(det,ell,box)
                        ids=[p['candidate_id'] for p in props]
                        conf=np.array([p['detector_conf'] for p in props],np.float32)
                    screen=possible_lcd(im)
                    good=[]; boxes=[]; coverage=[]
                    for j,m in enumerate(masks):
                        clean=m&~screen
                        if clean.sum()<32 or clean.sum()<.95*m.sum():
                            continue
                        y,x=np.nonzero(clean);bounds=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                        tensors.append(letterbox_tensor(masked_crop(im,clean,bounds)))
                        good.append(j);boxes.append(bounds);coverage.append(float(m.sum()/ell.sum()))
                    metadata.append({'photo':row['photo'],'ids':np.asarray([ids[j] for j in good],int),'confidence':conf[good],
                        'boxes':np.asarray(boxes,int).reshape(-1,4),'area_frac':np.asarray(coverage,np.float32),'source_sha256':row['image_sha256']})
                chunks=[]
                for j in range(0,len(tensors),12):
                    tokens=encoder(pixel_values=torch.stack(tensors[j:j+12]).to(device)).last_hidden_state[:,0]
                    chunks.append(normalize(tokens,dim=-1).cpu().numpy().astype(np.float16))
                all_features=np.concatenate(chunks) if chunks else np.empty((0,384),dtype=np.float16)
                pos=0
                for item in metadata:
                    end=pos+len(item['ids']);path=cache/f"{item['photo']}.npz"
                    with path.with_suffix('.part').open('wb') as stream:
                        np.savez_compressed(stream,**item,vectors=all_features[pos:end])
                    path.with_suffix('.part').replace(path);pos=end
                if pos!=len(all_features):
                    raise ValueError('Feature offsets do not match rows')
                if i%64==0 or i+4>=len(todo):
                    print(phase,min(i+4,len(todo)),'/',len(todo),flush=True)
        hashes={}
        for r in plan:
            path=cache/f"{r['photo']}.npz"
            with np.load(path,allow_pickle=False) as d:
                if str(d['source_sha256'])!=r['image_sha256'] or d['vectors'].shape!=(len(d['ids']),384) or not np.isfinite(d['vectors']).all():
                    raise ValueError('Incomplete local embedding journal')
            hashes[r['photo']]=digest(path)
        receipt=OUT/(phase+'_receipt.json')
        expected={'sha256':hashes,'protocol_sha256':digest(OUT/'protocol.json'),'device':device}
        if receipt.exists():
            if expected!=read(receipt):
                raise ValueError('Changed phase receipt')
        else:
            write_new(receipt,expected)


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('phase',choices=('freeze','extract'))
    cmd.add_argument('--device',choices=('cpu','mps'),default='cpu')
    args=cmd.parse_args()
    if args.phase=='freeze':
        freeze()
    else:
        extract(args.device)
