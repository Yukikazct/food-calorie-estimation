"""Render training-only, weighed mixed-plate examples for the portion photo picker."""

import argparse
from collections import defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from audit_dfood_mask_pseudolabels import ROOT,digest,read,write
from extract_dfood_nonrice_auto_rois import plate_source

STATIC=ROOT/'foodcal/static/portion-photos'
TRAIN=ROOT/'runs/dfood_train_reviewed_bindings_v1'
EXPANDED=ROOT/'runs/dfood_expanded_training_blind_v1'
SOURCES=ROOT/'runs/dfood_expanded_training_regions_v1'
METHOD='reviewed_mixed_plate_v1'
BG=(230,227,220)
# Gallery review: the filling and pepper rim disappear into shadow in this photograph.
GALLERY_EXCLUSIONS={('000141',43)}


def color_reference(item,source):
    """Keep the native positions of all foods; highlight only the weighed portion."""
    if item['image_sha256']!=source['image_sha256'] or item['mask_sha256']!=source['mask_sha256']:
        raise ValueError('Photo, contour and weight come from different sources')
    photo=source.get('nutr',source.get('photo'))
    cropped,ellipse,box,_=plate_source({'photo':photo,'plate_bbox':source['plate_bbox'],'image_sha256':source['image_sha256']})
    path=ROOT/item['mask_path']
    if digest(path)!=item['mask_sha256']:
        raise ValueError('Native contour file changed')
    with Image.open(path) as image:
        native=np.array(image)
    x0,y0,x1,y1=box
    full=native==item['source_native_mask_index']
    if int(full.sum())!=item['source_native_pixels']:
        raise ValueError('Unexpected weighed mask area')
    labels=native[y0:y1,x0:x1]
    foreground=(labels==item['source_native_mask_index'])&ellipse
    retained=float(foreground.sum()/full.sum())
    if retained<.97:
        return None
    yy,xx=np.nonzero(foreground)
    if min(xx.max()-xx.min(),yy.max()-yy.min())<16:
        return None
    rgb=np.asarray(cropped)
    # Mask non-food pixels entirely, including any scale display or people outside the food regions.
    muted=.38*np.asarray(ImageOps.grayscale(cropped),dtype=float)[:,:,None]+.62*np.asarray(BG)
    canvas=np.broadcast_to(np.asarray(BG,dtype=np.uint8),rgb.shape).copy()
    neighbours=(labels!=0)&ellipse
    canvas[neighbours]=muted[neighbours].astype(np.uint8)
    alpha=Image.fromarray(foreground.astype(np.uint8)*255)
    radius=max(1,round(max(cropped.size)/220))
    exterior=np.asarray(alpha.filter(ImageFilter.MaxFilter(2*radius+1)))>0
    canvas[exterior&~foreground]=(25,95,95)
    canvas[foreground]=rgb[foreground]
    food=Image.fromarray(canvas)
    # Preserve the aspect ratio of the photographed plate when fitting the square picker.
    food=ImageOps.contain(food,(330,330),Image.Resampling.LANCZOS)
    framed=Image.new('RGB',(360,360),BG)
    pos=((360-food.width)//2,(360-food.height)//2)
    framed.paste(food,pos)
    return framed,retained,box


def choose(candidates):
    values=sorted(candidates,key=lambda x:(x['grams'],x['photo']))
    if len(values)<2:
        return []
    # Show a small, distinct set from separate participants with a visibly meaningful gram difference.
    groups=[]
    for count in (3,2):
        for group in combinations(values,count):
            masses=[r['grams'] for r in group]
            if len({r['person'] for r in group})!=count or any(b-a<10 for a,b in zip(masses,masses[1:])):
                continue
            span=masses[-1]-masses[0]
            if span<20:
                continue
            middle=abs(masses[1]-(masses[-1]+masses[0])/2) if count==3 else 0
            groups.append(((-span,middle,tuple(r['photo'] for r in group)),group))
        if groups:
            return list(min(groups,key=lambda x:x[0])[1])
    return []


def build(dest,expanded):
    dest.mkdir(parents=True,exist_ok=False)
    catalog=read(STATIC/'catalog.json')
    # Preserve established standalone-food guides and recreate only our own reviewed mixed-plate additions.
    legacy=[r for r in catalog['references'] if read(STATIC/Path(r['url']).name).get('preparation_method')!=METHOD]
    existing={r['class_name'] for r in legacy}
    assets={r['photo']:r for r in read(ROOT/'runs/dfood_train_assignment_controls_v1/train_images.json')}
    for path in (SOURCES/'assets').glob('*.json'):
        r=read(path)
        assets[r['nutr']]=r
    sources=[(TRAIN/'official_weighed_bindings.json',read(TRAIN/'receipt.json')['bindings_sha256'])]
    if expanded:
        verified=EXPANDED/'reconciliation'
        sources.append((verified/'official_weighed_bindings.json',read(verified/'receipt.json')['bindings_sha256']))
    candidates=defaultdict(list)
    used=set()
    for path,expected in sources:
        if digest(path)!=expected:
            raise ValueError('Reviewed binding archive changed')
        for item in read(path):
            key=(item['photo'],item['food_id'])
            if key in used or item['role']!='train':
                raise ValueError('Duplicate or outside training role')
            used.add(key)
            if key in GALLERY_EXCLUSIONS:
                continue
            code=f"dfood_{item['food_id']:03d}"
            if code in existing:
                continue
            made=color_reference(item,assets[item['photo']])
            if made is None:
                continue
            image,fraction,box=made
            candidates[code].append({'photo':item['photo'],'person':item['participant'],'grams':item['observed_grams'],
                'name':item['food_name'],'source':item,'image':image,'fraction':fraction,'box':box})
    added=[]
    thumb=[]
    for code,rows in sorted(candidates.items()):
        selected=choose(rows)
        if not selected:
            continue
        stem=code.replace('_','-')
        photos=[]
        for r in selected:
            weight=format(Decimal(str(r['grams'])).normalize(),'f')
            filename=f'{stem}-{weight}.jpg'
            r['image'].save(dest/filename,quality=90,optimize=True)
            src=r['source']
            photos.append({'grams':r['grams'],'url':'/portion-photos/'+filename,
                'alt':f"混合餐盘中彩色轮廓内的{r['name']}，原始实称 {weight} 克",'source_image_id':r['photo'],
                'source_image_sha256':src['image_sha256'],'source_mask_sha256':src['mask_sha256'],
                'source_native_mask_index':src['source_native_mask_index'],'source_workbook_row':src['official_workbook']['row'],
                'source_weight_cell':src['official_workbook']['weight_g_cell'],'source_role':'train','retained_native_fraction':r['fraction'],
                'plate_crop_xyxy':r['box'],'sha256':digest(dest/filename)})
            thumb.append((r['image'],f"{r['name']} {weight} g"))
        guide={'class_name':code,'name':selected[0]['name'],'source_label':'DFood-TJ V3 · Jin 等','source_url':'https://doi.org/10.57760/sciencedb.28012',
               'license':'CC0-1.0','license_url':'https://creativecommons.org/publicdomain/zero/1.0/',
               'preparation_method':METHOD,'selection_hint':'彩色轮廓标出实称菜品，灰色为同盘其他食物。各图拍摄距离和角度不同。点选接近的份量，再按实际食用量修改克数。',
               'preparation':'原图按自动餐盘框等比缩放到同一画布。保留已核对食物的原图颜色和位置，同盘其他食物淡化。',
               'photos':photos}
        write(dest/(stem+'.json'),guide)
        added.append({'class_name':code,'name':guide['name'],'url':'/portion-photos/'+stem+'.json'})
    write(dest/'catalog.json',{'references':sorted(legacy+added,key=lambda r:r['class_name'])})
    if thumb:
        from PIL import ImageFont
        w=205
        sheet=Image.new('RGB',(w*6,(len(thumb)+5)//6*226),'white')
        draw=ImageDraw.Draw(sheet)
        fonts=(Path('/System/Library/Fonts/PingFang.ttc'),Path('/System/Library/Fonts/Supplemental/Songti.ttc'))
        font=ImageFont.truetype(str(next(f for f in fonts if f.is_file())),16)
        for i,(im,name) in enumerate(thumb):
            x,y=i%6*w,i//6*226
            sheet.paste(im.resize((w,w)),(x,y));draw.text((x+5,y+w),name,font=font,fill=(30,30,30))
        sheet.save(dest/'gallery_review.jpg',quality=88)
    write(dest/'build_receipt.json',{'added_guides':added,'references':len(thumb),'inputs_sha256':{str(p.relative_to(ROOT)):h for p,h in sources},
          'scope':'New training-source guides with at least two different participants, at least 20 g observed span, >=10 g between displayed examples. '
          'Rank by observed span then spacing. Requires >=97% target pixels inside the display crop. These are user-selected source examples.'})
    print('guides',len(added),'photos',len(thumb))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--expanded',action='store_true')
    a=cli.parse_args()
    build(a.output,a.expanded)
