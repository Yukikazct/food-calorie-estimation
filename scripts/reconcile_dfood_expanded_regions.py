"""Reconcile disjoint training review packets, then attach unique original scale records."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

from PIL import Image

from prepare_expanded_dfood_region_review import BASE, OUT as PACK, ROOT, digest, read, write
sys.path.insert(0,str(BASE))
from bind_official import BOOK, DOI, SHEET, TRUTH_MEMBER, TRUTH_SHA256, raw_portions
from prepare import FOREGROUND, MEALS, MENU, PARTICIPANTS, SPLITS, allowed_photos
from reconcile import ABSTAIN, convert


def main():
    lock=read(PACK/'receipt.json')
    original=PACK/'private/sources.json'
    if digest(original)!=lock['source']:
        raise ValueError('Source manifest changed')
    sources={r['nutr']:r for r in read(original)}
    if len(sources)!=lock['photos'] or len({r['meal'] for r in sources.values()})!=len(sources) or len({r['component'] for r in sources.values()})!=len(sources):
        raise ValueError('Incomplete training meal or foreground identities')
    stages={p:k for k,ids in read(SPLITS).items() for p in ids}
    groups=set(read(PARTICIPANTS)['participants']['train'])
    meals=read(MEALS)
    components=read(FOREGROUND/'source_components.json')
    for p,r in sources.items():
        if (r['role']!='train' or r['person'] not in groups or stages.get(p)!='train' or meals[p]!=r['meal'] or p not in components[r['component']]
            or {stages[i] for i in components[r['component']] if i in stages}!={'train'} or digest(ROOT/r['nutr_path'])!=r['image_sha256'] or digest(ROOT/r['mask_path'])!=r['mask_sha256']):
            raise ValueError('Changed training source identity')
    expected={(p,int(f)) for p,r in sources.items() for f in r['unique_food_ids']}
    choices={};submitted_hashes={}
    for version in ('A','B'):
        public=PACK/f'reviewer_{version}'
        key=PACK/'private'/f'{version}_key.json'
        form={r['card']:r for r in read(public/'review_template.json')}
        if digest(key)!=lock['hashes'][version]['key'] or any(digest(public/n)!=sha for n,sha in lock['hashes'][version]['public'].items()):
            raise ValueError('Review form, page or private key changed')
        mapping=read(key)
        if mapping.keys()!=form.keys() or {r['nutr'] for r in mapping.values()}!=sources.keys():
            raise ValueError('Review cards do not cover the frozen images')
        for card,row in mapping.items():
            native=sources[row['nutr']]
            names=row['food_id_for_name'];gray=row['source_gray_for_letter']
            if (names.keys()!=form[card]['responses'].keys() or any(native['menu'][str(k)]!=n for n,k in names.items())
                or gray.keys()|ABSTAIN!=set(form[card]['options']) or set(gray.values())!=set(map(int,native['areas']))):
                raise ValueError('Private codebook/image semantics diverged')
        submitted=public/'reviews_completed.json'
        choices[version]=convert(submitted,(mapping,form))
        submitted_hashes[version]=digest(submitted)
        if choices[version].keys()!=expected:
            raise ValueError('Incomplete independent submission')
    outcomes=[];accepted=[]
    for (p,food),a in sorted(choices['A'].items()):
        b=choices['B'][p,food]
        reason=('agreement' if isinstance(a,int) and a==b else 'different_native_regions' if isinstance(a,int) and isinstance(b,int) else 'abstain_or_duplicate_assignment')
        outcomes.append({'photo':p,'food_id':food,'a':a,'b':b,'outcome':reason})
        if reason!='agreement':
            continue
        src=sources[p]
        with Image.open(ROOT/src['mask_path']) as mask:
            counts={v:n for n,v in mask.getcolors(256)}
        if counts[a]!=src['areas'][str(a)]:
            raise ValueError('Native mask pixel count changed')
        accepted.append({'photo':p,'seg_id':src['seg'],'role':'train','participant':src['person'],'meal':src['meal'],
            'foreground_component':src['component'],'image_path':src['nutr_path'],'mask_path':src['mask_path'],'image_sha256':src['image_sha256'],
            'mask_sha256':src['mask_sha256'],'food_id':food,'food_name':src['menu'][str(food)],'source_native_mask_index':a,'source_native_pixels':counts[a]})
    if len({(r['photo'],r['source_native_mask_index']) for r in accepted})!=len(accepted):
        raise ValueError('A source region assigned to more than one food')
    wanted=defaultdict(set)
    for r in accepted:
        wanted[r['photo']].add(r['food_id'])
    labels=raw_portions(wanted)
    clean={r['id']:r for r in allowed_photos(set(wanted))}
    food_menu={r['id']:r for r in read(MENU)}
    weighed=[];excluded=[]
    for r in accepted:
        p,f=r['photo'],r['food_id']
        raw=labels.get((p,f),[])
        processed=[x['grams'] for x in clean[p]['portions'] if x['food_id']==f]
        if len(raw)!=1 or len(processed)!=1:
            excluded.append({'photo':p,'food_id':f,'official_count':len(raw),'processed_count':len(processed)})
            continue
        n,name,grams=raw[0]
        if (clean[p]['patient_group']!=r['participant'] or food_menu[f]['name_en'].casefold()!=name.casefold() or food_menu[f]['name']!=r['food_name'] or float(grams)!=processed[0]):
            raise ValueError('Official workbook, menu or processed label mismatch')
        weighed.append(r | {'observed_grams':float(grams),'official_workbook':{'release':'DFood-TJ V3','doi':DOI,'archive_member':TRUTH_MEMBER,
             'worksheet_member':SHEET,'workbook_sha256':TRUTH_SHA256,'row':n,'official_name_cell':f'D{n}','food_id_cell':f'E{n}',
             'weight_g_cell':f'F{n}','official_name_as_written':name,'grams_as_written':str(grams)}})
    out=PACK/'reconciliation'
    out.mkdir(exist_ok=False)
    write(out/'confirmed_name_region_only.json',accepted)
    write(out/'official_weighed_bindings.json',weighed)
    write(out/'decisions.json',outcomes)
    result={'scope':'Two independent Codex visual readings of randomized native instances, all within strict original train role, meal and foreground component. '
            'Original split identity and source-coordinate images checked. Each weighed target has a unique matching row in the two original data tables.',
        'questions':len(expected),'agreement':len(accepted),'verified_weighed':len(weighed),'people':len({r['participant'] for r in weighed}),
        'meals':len({r['meal'] for r in weighed}),'dish_names':len({r['food_id'] for r in weighed}),'rice':sum(r['food_id'] in (0,15) for r in weighed),
        'excluded_nonunique':excluded,'outcomes':dict(Counter(r['outcome'] for r in outcomes)),'submitted_sha256':submitted_hashes,
        'confirmed_sha256':digest(out/'confirmed_name_region_only.json'),'bindings_sha256':digest(out/'official_weighed_bindings.json'),
        'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (PACK/'receipt.json',original,Path(__file__),BASE/'reconcile.py',BASE/'bind_official.py',BOOK)}}
    write(out/'receipt.json',result)
    print({k:result[k] for k in ('questions','agreement','verified_weighed','people','meals','dish_names','outcomes')})


if __name__=='__main__':
    main()
