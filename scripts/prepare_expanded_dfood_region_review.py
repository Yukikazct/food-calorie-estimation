"""Freeze two independent visual reviews of new, physically distinct training meals."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

from PIL import Image

from collect_dfood_training_regions import RUN as SOURCE
from audit_dfood_mask_pseudolabels import ROOT,digest,read,write

OUT=ROOT/'runs/dfood_expanded_training_blind_v1'
BASE=ROOT/'runs/dfood_development_blind_binding_v1'
sys.path.insert(0,str(BASE))
from prepare import card_image


def order(*keys):
    return sha256(('/'.join(map(str,keys))).encode()).hexdigest()


def main():
    protocol=read(SOURCE/'protocol.json')
    receipt=read(SOURCE/'resume_receipt.json')
    if receipt['verified']!=protocol['photos'] or receipt['missing']:
        raise ValueError('Training archive acquisition is still incomplete')
    new=ROOT/'runs/dfood_train_reviewed_bindings_v1'
    old=ROOT/'runs/dfood_verified_region_mass_binding_v1'
    prev=read(new/'confirmed_name_region_only.json')
    original=read(old/'verified_bindings.json')
    used={r['meal'] for r in prev} | {r['meal'] for r in original if r['role']=='train'}
    used_comps={r['foreground_component'] for r in prev} | {r['foreground_component'] for r in original if r['role']=='train'}
    admitted=[]
    reasons=Counter()
    for planned in protocol['selected']:
        path=SOURCE/'assets'/f"{planned['nutr']}.json"
        r=read(path)
        if r['role']!='train' or r['image_sha256']!=planned['image_sha256'] or digest(ROOT/r['nutr_path'])!=r['image_sha256'] or digest(ROOT/r['mask_path'])!=r['mask_sha256']:
            raise ValueError('Input changed after acquire')
        if r['meal'] in used or r['component'] in used_comps:
            reasons['previous_review_meal_or_component']+=1
            continue
        names=[str(f) for f in r['unique_food_ids']]
        if not names or len({r['menu'][f] for f in names})!=len(names) or not 2<=len(r['areas'])<=10 or min(r['areas'].values())<32:
            reasons['ambiguous_name_or_unusable_source_mask']+=1
            continue
        admitted.append(r)
    OUT.mkdir(exist_ok=False)
    private=OUT/'private'
    private.mkdir()
    write(private/'sources.json',admitted)
    hashes={}
    for version in ('A','B'):
        public=OUT/f'reviewer_{version}'
        public.mkdir()
        form=[]
        keys={}
        files={}
        for i,row in enumerate(sorted(admitted,key=lambda r:order('train-expanded',version,r['nutr']))):
            photo=row['nutr']
            card='E'+version+order(version,'train-expanded-card',photo)[:7].upper()
            gray=sorted(map(int,row['areas']),key=lambda g:order(version,'mask',photo,g))
            target=sorted(map(str,row['unique_food_ids']),key=lambda f:order(version,'target',photo,f))
            menu=sorted(row['menu'],key=lambda f:order(version,'food',photo,f))
            names=[row['menu'][f] for f in target]
            options=[chr(65+j) for j in range(len(gray))]
            image=public/f'{card}.png'
            card_image(row['nutr_path'],row['mask_path'],card,gray,[row['menu'][f] for f in menu],names,image)
            files[image.name]=digest(image)
            form.append({'card':card,'options':options+['不确定','未见'],'responses':dict.fromkeys(names)})
            keys[card]={'nutr':photo,'food_id_for_name':dict(zip(names,target,strict=True)),
                        'source_gray_for_letter':dict(zip(options,gray,strict=True))}
        for i in range(0,len(form),2):
            cards=form[i:i+2]
            images=[]
            for c in cards:
                with Image.open(public/(c['card']+'.png')) as im:
                    images.append(im.convert('RGB'))
            w=max(im.width for im in images)
            sheet=Image.new('RGB',(w,sum(im.height for im in images)),(250,250,250))
            offset=0
            for im in images:
                sheet.paste(im,(0,offset))
                offset+=im.height
            path=public/f'page_{i//2+1:03d}.jpg'
            sheet.save(path,quality=92)
            files[path.name]=digest(path)
        write(public/'review_template.json',form)
        (public/'说明.txt').write_text('各页按 review_template.json 顺序，每页两餐。请逐图独立判断各待找菜名对应的一个字母。'
            '混杂、多区或无法区分可填“不确定”，看不到填“未见”。保持模板所有卡号、菜名、选项，整份存为 reviews_completed.json。'
            '可按需放大本目录的单卡原图。不要查看另一包或其他模型的结果。\n',encoding='utf8')
        files['review_template.json']=digest(public/'review_template.json')
        files['说明.txt']=digest(public/'说明.txt')
        write(private/f'{version}_key.json',keys)
        hashes[version]={'key':digest(private/f'{version}_key.json'),'public':files}
    write(OUT/'receipt.json',{'photos':len(admitted),'questions':sum(len(r['unique_food_ids']) for r in admitted),
          'people':len({r['person'] for r in admitted}),'source':digest(private/'sources.json'),'hashes':hashes,
          'exclusions':dict(reasons),'scope':'Unique training-only meals and foreground components outside the preceding 2-reviewed sets. '
          'Native mask indices randomized independently. Previously seen weak labels, source ids and weight values absent from public cards. '
          'All nonduplicated source names on a meal may be reviewed, including rice. No change to held-out sets.'})
    print(len(admitted),sum(len(r['unique_food_ids']) for r in admitted),flush=True)


if __name__=='__main__':
    main()
