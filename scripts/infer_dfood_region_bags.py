"""Research-only meal proposal and calorie preview from one local RGB image."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.chinese_portions import PlateLocator,plate_box
from foodcal.context_mass import letterbox_tensor
from foodcal.runtime import file_sha256
from extract_dfood_nonrice_auto_rois import regions
from prepare_named_rgb_mass import MENU, DINO, read, write_new
from study_dfood_adapted_mask_portions import WEIGHTS,OPTIONS
from study_dfood_region_bags import OUT as STUDY, RegionBags, SEED
from study_dfood_region_height_texture import possible_lcd
from study_flic_portion_depth import masked_crop

OUT=ROOT/'runs/dfood_region_bag_cli_v1'
LOCATOR=ROOT/'models/grounding-dino-tiny'
DOI='https://doi.org/10.57760/sciencedb.28012'


def encode(encoder, images):
    pixels=torch.stack([letterbox_tensor(im) for im in images])
    return F.normalize(encoder(pixel_values=pixels).last_hidden_state[:,0],dim=-1).cpu().half().float()


def prep_plate(image,box):
    w,h=image.size; x,y,b,r=box
    extent=[math.floor(x*w),math.floor(y*h),math.ceil(b*w),math.ceil(r*h)]
    crop=image.crop(extent);w,h=crop.size;dx,dy=round(.01*w),round(.01*h)
    m=Image.new('L',crop.size);ImageDraw.Draw(m).ellipse((dx,dy,w-1-dx,h-1-dy),fill=255)
    return Image.composite(crop,Image.new('RGB',crop.size,(124,116,104)),m),np.asarray(m)>0,extent


def export():
    from study_dfood_region_bags import data
    assert read(STUDY/'selection.json')['best']==[True,36,.55]
    receipt=read(STUDY/'prediction_receipt.json')
    assert file_sha256(STUDY/'predictions.json')==receipt['sha256'] and file_sha256(STUDY/'selection.json')==receipt['selection']
    train,dev,codes,grams,whole,_,tensors,native=data();n=len(train)
    torch.manual_seed(SEED);net=RegionBags(len(codes));regions,mask,vec,labels=tensors
    with torch.no_grad():net.whole.bias.copy_(torch.logit((labels[:n].sum(0)+.5)/(n+1)))
    groups=[r['group'] for r in train];counts=Counter(groups)
    eligible=np.isin(native[1],groups);x,y=native[0][eligible],native[2][eligible]
    rng=np.random.default_rng(SEED);w=np.array([1/counts[g] for g in groups]);fit=np.arange(n)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    for _ in range(36):
        for start in range(0,n,48):
            batch=rng.choice(fit,size=min(48,n-start),replace=True,p=w/w.sum())
            loss=F.binary_cross_entropy_with_logits(net(regions[batch],mask[batch],vec[batch]),labels[batch]);j=rng.choice(len(x),size=48)
            loss=loss+.12*F.cross_entropy(net.category(x[j]*15),y[j]);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    net.eval()
    with torch.no_grad():scores=net(regions[n:],mask[n:],vec[n:]).sigmoid().numpy()
    orig=read(STUDY/'predictions.json'); verified=0
    for i,r in enumerate(orig):
        assert r['photo']==dev[i]['photo'];o=r['suggestions']['region_bags'];js=[j for j in np.argsort(-scores[i],kind='stable') if scores[i,j]>=.55]
        assert [codes[j] for j in js]==[q['food_id'] for q in o]
        assert np.allclose([scores[i,j] for j in js],[q['score'] for q in o],atol=1e-6,rtol=0)
        verified+=len(js)
    OUT.mkdir(exist_ok=False);save_file(net.state_dict(),str(OUT/'head.safetensors'))
    with (OUT/'references.npz').open('xb') as fp:np.savez_compressed(fp,vec=whole[:n].astype(np.float16),grams=grams[:n],people=np.asarray(groups),codes=np.asarray(codes))
    write_new(OUT/'menu.json',read(MENU))
    deps=[WEIGHTS,DINO/'model.safetensors',DINO/'config.json',*sorted(p for p in LOCATOR.iterdir() if p.is_file()),OUT/'head.safetensors',OUT/'references.npz',OUT/'menu.json']
    write_new(OUT/'model.json',{'device':'cpu','confidence_threshold':.55,'seed':SEED,'epochs':36,'supervised':True,'development_meals_reproduced':len(orig),
              'development_proposals_reproduced':verified,'source':DOI,'training_photos':n,'training_people':len(set(groups)),
              'source_selection_sha256':receipt['selection'],'source_predictions_sha256':receipt['sha256'],
              'source_menu_sha256':file_sha256(MENU),'sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in deps}})
    print('Exported head and gallery; reproduced',len(orig),'development meals and',verified,'proposal scores.',flush=True)


@torch.inference_mode()
def infer(path):
    from transformers import AutoModel
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'ultralytics_config');os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    spec=read(OUT/'model.json')
    if not all(file_sha256(ROOT/p)==sha for p,sha in spec['sha256'].items()):raise ValueError('Local inference assets differ from the published research export.')
    with Image.open(path) as opened:image=ImageOps.exif_transpose(opened).convert('RGB')
    locator=PlateLocator(model_dir=LOCATOR,device='cpu');box=plate_box(image,locator)
    out={'input_sha256':file_sha256(path),'located':box is not None,'plate_box_xyxy_normalized':box,'research_preview':True,'confirmation_required':True,
         'source':{'name':'DFood-TJ 逐菜实称和参考配方','url':DOI},'candidates':[],'candidate_kcal_sum_preview':None}
    if box is None:return out
    plate,ell,bounds=prep_plate(image,box)
    # Training used square padding for mixed-size plates. Ultralytics otherwise
    # switches to a rectangular input when a user submits a single photograph.
    det=YOLO(str(WEIGHTS)).predict([plate],device='cpu',rect=False,**OPTIONS)[0]
    screen=possible_lcd(plate);views=[]
    for m in regions(det,ell,bounds)[1]:
        clean=m&~screen
        if clean.sum()<32 or clean.sum()<.95*m.sum():continue
        y,x=np.nonzero(clean);views.append(masked_crop(plate,clean,[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]))
    enc=AutoModel.from_pretrained(DINO,local_files_only=True).to('cpu').eval()
    full=encode(enc,[Image.fromarray(np.where(screen[:,:,None],(122,117,106),np.asarray(plate)).astype(np.uint8))])
    size=max(1,len(views));reg=torch.zeros((1,size,384));valid=torch.zeros((1,size),dtype=torch.bool)
    for j in range(0,len(views),12):
        arr=encode(enc,views[j:j+12]);reg[0,j:j+len(arr)]=arr;valid[0,j:j+len(arr)]=True
    with np.load(OUT/'references.npz',allow_pickle=False) as g:
        codes=g['codes'];grams=g['grams'];people=g['people'];rank=np.argsort(-(g['vec'].astype(np.float32) @ full[0].numpy()),kind='stable')
    model=RegionBags(len(codes));model.load_state_dict(load_file(str(OUT/'head.safetensors')));model.eval()
    prob=model(reg,valid,full).sigmoid()[0].numpy();menu={r['id']:r for r in read(OUT/'menu.json')}
    for j in np.argsort(-prob,kind='stable'):
        if prob[j]<spec['confidence_threshold']:break
        ordered=rank[grams[rank,j]>0];_,ix=np.unique(people[ordered],return_index=True);chosen=ordered[np.sort(ix)[:9]]
        mass=float(np.median(grams[chosen,j]));code=int(codes[j]);dish=menu[code];kcal=dish['kcal_per_100g'];out['candidates'].append({
            'food_id':code,'class_name':f'dfood_{code:03d}','name':dish['name'],'score':float(prob[j]),'estimated_g':mass,'reference_people':len(chosen),
            'kcal_per_100g':kcal,'kcal_source':DOI,'kcal_preview':mass*kcal/100,'confirmed':False})
    out['region_count']=len(views)
    if out['candidates']:out['candidate_kcal_sum_preview']=sum(r['kcal_preview'] for r in out['candidates'])
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='command',required=True);sub.add_parser('export')
    pred=sub.add_parser('predict');pred.add_argument('image',type=Path);pred.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.command=='export':export()
    else:
        result=infer(args.image)
        if args.output:write_new(args.output,result)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
