"""Learn an area-to-grams calibration from verified training portions and test its transfer."""

import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

import numpy as np

from study_dfood_nonrice_mask_portions import MENU_LOCK,fit_menu,grouped_meals,metric,paired_interval
from study_dfood_reviewed_region_grams import (
    ASSIGN,CAL,GOLD,HISTORY,LOC,MENU,ROOT,checked,digest,read,target_views,write_new,
)

OUT=ROOT/'runs/dfood_verified_area_calibration_v1'
TRAIN=ROOT/'runs/dfood_train_reviewed_bindings_v1'
PRIOR=ROOT/'runs/dfood_verified_region_mass_binding_v1'
TRAIN_LOC=ROOT/'runs/dfood_train_assignment_controls_v1'
VISUAL=('automatic','best_proposal','native_contour')


def base_model(held_people):
    file=HISTORY/'cohort_train.jsonl'
    if digest(file)!=read(HISTORY/'cohort_receipt.json')['role_artifact_hashes'][file.name]:
        raise ValueError('Training label manifest changed')
    train=[r for line in file.read_text().splitlines() if (r:=json.loads(line))['person'] not in held_people]
    model=fit_menu(grouped_meals(train),read(MENU_LOCK)['selected'])
    portions=defaultdict(lambda:defaultdict(list))
    for r in train:
        if r['food_id'] not in (0,15):
            portions[r['food_id']][r['person']].append(r['grams'])
    median={k:float(np.median([np.median(xs) for xs in group.values()])) for k,group in portions.items()}
    typical=float(np.median(list(median.values())))
    return model['foods'],median,typical


def reference_mass(code,names,fit):
    model,by_dish,default=fit
    food=f'dfood_{code:03d}'
    if food not in model:
        return by_dish.get(code,default),('rare_dish' if code in by_dish else 'global')
    desc=model[food]
    adjust=desc['intercept']+sum(desc['coefficients'].get(f'dfood_{int(k):03d}',0.) for k in names if int(k)!=code)
    return float(np.clip(adjust,.4*desc['median'],2.5*desc['median'])),'menu_supported'


def training_rows():
    from PIL import Image
    from extract_dfood_nonrice_auto_rois import plate_source
    from study_dfood_nonrice_mask_portions import one_to_one
    new=checked(TRAIN/'official_weighed_bindings.json',read(TRAIN/'receipt.json')['bindings_sha256'])
    old=checked(PRIOR/'verified_bindings.json',read(PRIOR/'receipt.json')['manifest_sha256'])
    new += [dict(photo=r['nutr'],role='train',participant=r['group'],meal=r['meal'],food_id=r['food_id'],
                 source_native_mask_index=r['candidate_mask_index'],source_native_pixels=r['candidate_mask_pixels'],
                 mask_path=r['mask_path'],mask_sha256=r['verified_mask_hash'],image_sha256=r['verified_photo_hash'],observed_grams=r['source_weighed_g'])
            for r in old if r['role']=='train' and r['strict_same_role_component']]
    if len({(r['photo'],r['food_id']) for r in new})!=len(new):
        raise ValueError('Repeated source weight')
    allowed=set(read(CAL/'adapted/protocol.json')['training_participants_reserved_for_localization'])
    if {r['participant'] for r in new} - allowed or any(r['role']!='train' for r in new):
        raise ValueError('Menu priors and region calibration share a participant')
    fit=base_model(allowed)
    inputs={r['photo']:r for r in read(TRAIN_LOC/'train_images.json')}
    pred=TRAIN_LOC/'training_prediction'
    manifest=checked(pred/'predictions.json',read(pred/'prediction_receipt.json')['prediction_sha256'])
    proposals={r['photo']:r for r in manifest}
    out=[]
    for r in new:
        p,c=r['photo'],r['food_id']
        src=inputs[p]
        if src['role']!='train' or src['person']!=r['participant'] or src['meal']!=r['meal'] or src['image_sha256']!=r['image_sha256']:
            raise ValueError('Training region and RGB disagree')
        _,ellipse,box,_=plate_source(src)
        x0,y0,x1,y1=box
        path=ROOT/r['mask_path']
        if digest(path)!=r['mask_sha256']:
            raise ValueError('Training mask changed')
        with Image.open(path) as image:
            region=np.array(image)==r['source_native_mask_index']
        if region.sum()!=r['source_native_pixels']:
            raise ValueError('Reviewed label is on a different pixel grid')
        area=int((region[y0:y1,x0:x1]&ellipse).sum())/int(ellipse.sum())
        raw=proposals[p]
        props={x['candidate_id']:x for x in raw['proposals']}
        _,assignment=one_to_one(raw['best_by_food'],props)
        index=assignment.get(str(c))
        auto=props[index]['area_frac'] if index is not None else None
        g,kind=reference_mass(c,src['menu'],fit)
        out.append({'photo':p,'person':r['participant'],'meal':r['meal'],'food_id':c,'grams':r['observed_grams'],
                    'menu_prior':g,'support':kind,'native_contour':area if area>0 else None,'automatic':auto})
    return out,fit


def train_area(rows,view,mode):
    available=[r for r in rows if r[view] is not None]
    per_food=defaultdict(list)
    for r in available:
        per_food[r['food_id']].append(math.log(r[view]))
    center=np.median([math.log(r[view]) for r in available])
    centers={f:(len(v)*np.median(v)+3*center)/(len(v)+3) for f,v in per_food.items()}
    x=np.array([math.log(r[view])-centers[r['food_id']] for r in available])
    y=np.array([math.log(r['grams']/r['menu_prior']) for r in available])
    people=Counter(r['person'] for r in available)
    weights=np.array([1/people[r['person']] for r in available])
    weights/=weights.sum()
    slope=1.
    if mode!='unit_area':
        penalty={'regularized':.25,'light_regularization':.025}[mode]
        for _ in range(12):
            w=weights*np.minimum(1.,.2/np.maximum(1e-7,np.abs(y-x*slope)))
            slope=max(0.,float((w*x*y).sum()/((w*x*x).sum()+penalty)))
    return float(center),centers,slope


def estimate(row,view,fit):
    center,centers,slope=fit
    area=row[view]
    if area is None:
        return row['menu_prior']
    delta=slope*(math.log(area)-centers.get(row['food_id'],center))
    return row['menu_prior']*math.exp(float(np.clip(delta,-math.log(1.6),math.log(1.6))))


def generate():
    OUT.mkdir(exist_ok=False)
    train,prior=training_rows()
    people=sorted({r['person'] for r in train})
    modes=('regularized','light_regularization','unit_area')
    models,selection={},{}
    for view in ('native_contour','automatic'):
        cv={m:[] for m in modes}
        for p in people:
            fit=[r for r in train if r['person']!=p]
            hold=[r for r in train if r['person']==p]
            for m in modes:
                model=train_area(fit,view,m)
                cv[m]+=[r | {'candidate':estimate(r,view,model)} for r in hold]
        metrics={m:metric(batch,'candidate') for m,batch in cv.items()}
        choice=min(modes,key=lambda m:(metrics[m]['person_mae'],metrics[m]['mae'],modes.index(m)))
        model=train_area(train,view,choice)
        selection[view]={'picked':choice,'metrics':metrics,'pooled_log_area':model[0],'centers':model[1],'slope':model[2]}
        models[view]=model
    write_new(OUT/'selection.json',{'scope':'Transfer of the known-category area method. Use an independent 40-person name/menu reference model. '
        'For unsupported names retain the participant-balanced same-dish median if available, otherwise the median of training dish medians. '
        'Choose slope and positive shrinkage by leave-one-training-person-out. No test or development weights in selection.',
        'training_people':len(people),'training_portions':len(train),'training_meals':len({r['meal'] for r in train}),
        'train_reference_metrics':metric(train,'menu_prior'),'training_native_coverage':sum(r['native_contour'] is not None for r in train),
        'training_auto_coverage':sum(r['automatic'] is not None for r in train),'selections':selection,'source_sha256':{
            str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),TRAIN/'receipt.json',PRIOR/'receipt.json',TRAIN_LOC/'training_prediction/prediction_receipt.json',MENU_LOCK)}})
    reference=checked(GOLD/'confirmed_name_region_only.json',read(GOLD/'receipt.json')['confirmed_sha256'])
    receipt=read(LOC/'prediction_receipt.json')
    sources={r['photo']:r for r in read(LOC/'protocol.json')['inputs']}
    pred={r['photo']:r for r in checked(LOC/'predictions.json',receipt['prediction_sha256'])}
    outcome={(r['photo'],r['food_id']):r for r in read(ASSIGN/'result.json')['rows']}
    if set(people)&{r['participant'] for r in reference} or {r['meal'] for r in train}&{r['meal'] for r in reference}:
        raise ValueError('Native training area and development share identities')
    output=[]
    for p,src in sources.items():
        batch=[r for r in reference if r['photo']==p]
        for lab,views,detail in target_views(src,pred[p],batch,outcome,receipt):
            f=lab['food_id']
            g,kind=reference_mass(f,src['menu'],prior)
            row={'photo':p,'meal':lab['meal'],'person':lab['participant'],'food_id':f,'menu_prior':g,'support':kind,
                 **{v:math.exp(feature[0]) if feature else None for v,feature in views.items()}}
            for trained,model in models.items():
                for view in VISUAL:
                    row[f'{trained}_fit__{view}']=estimate(row,view,model)
            output.append(row | detail)
    write_new(OUT/'predictions.json',output)
    write_new(OUT/'prediction_receipt.json',{'selection_sha256':digest(OUT/'selection.json'),'predictions_sha256':digest(OUT/'predictions.json'),
        'train_rows_sha256':digest(TRAIN/'official_weighed_bindings.json'),'decoded_dev_grams':False})


def score():
    lock=read(OUT/'prediction_receipt.json')
    rows=checked(OUT/'predictions.json',lock['predictions_sha256'])
    truth=checked(GOLD/'official_weighed_bindings.json',read(GOLD/'official_binding_receipt.json')['bindings_sha256'])
    labels={(r['photo'],r['food_id']):r for r in truth}
    if len(labels)!=len(rows) or labels.keys()!={(r['photo'],r['food_id']) for r in rows}:
        raise ValueError('Not the complete reviewed cohort')
    rates={r['id']:r['kcal_per_100g'] for r in read(MENU)}
    for r in rows:
        r['grams']=labels[r['photo'],r['food_id']]['observed_grams']
    arms=['menu_prior']+[x for x in rows[0] if '_fit__' in x]
    def summarize(batch):
        return {a:metric(batch,a)|{'grams_induced_mae_kcal':float(np.mean([abs(r[a]-r['grams'])*rates[r['food_id']]/100 for r in batch])),
                 'vs_prior_95_g':paired_interval(batch,a,'menu_prior')} for a in arms}
    result={'coverage':dict(Counter(r['support'] for r in rows)),'all':summarize(rows),
            'by_support':{k:summarize([r for r in rows if r['support']==k]) for k in sorted({r['support'] for r in rows})},
            'truth_sha256':digest(GOLD/'official_weighed_bindings.json'),'prediction_sha256':lock['predictions_sha256']}
    write_new(OUT/'result.json',result)
    print(result['coverage'],{k:round(x['mae'],3) for k,x in result['all'].items()})


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('phase',choices=('generate','score'))
    (generate if cmd.parse_args().phase=='generate' else score)()
