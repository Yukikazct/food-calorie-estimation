"""Compare rice footprint area and a constant-slope mound proxy on DFood development participants."""
import argparse
import json
import math
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt

from study_dfood_rgb_rice_localization import (GRID, DISK, HISTORY, OUT as ROI, ROOT, cohort, digest,
        fit_heatmap, heatmap, read, read_features, region, save, stable, summary)
from study_dfood_rice_broad_anchor import create_anchor, fitted
from study_dfood_rim_mass_calibration import OUT as PRIOR_BOX, paired_interval

OUT = ROOT/'runs/dfood_rice_mound_shape_dev_v1'
ARMS = {'area_only':('ln_area',), 'mound_volume':('ln_volume',),
        'area_plus_compactness':('ln_area','ln_compactness')}
PRIMARY = 'area_plus_compactness'
UPSAMPLE = 8
PENALTY = .5


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    roi = read(ROI/'result.json')
    assert roi['features_sha256'] == digest(ROI/'rgb_patches.npz')
    previous = read(PRIOR_BOX/'result.json')
    assert previous['penalties']['box_area'] == PENALTY
    files = [Path(__file__), ROOT/'scripts/study_dfood_rgb_rice_localization.py',
             ROOT/'scripts/study_dfood_rice_broad_anchor.py', ROOT/'scripts/study_dfood_rim_mass_calibration.py',
             ROI/'protocol.json', ROI/'result.json', ROI/'rgb_patches.npz', HISTORY/'cohort_receipt.json',
             HISTORY/'cohort_train.jsonl', HISTORY/'cohort_development.jsonl', PRIOR_BOX/'result.json',
             PRIOR_BOX/'predictions.json']
    OUT.mkdir(exist_ok=False)
    save(OUT/'protocol.json',{'time_utc':stamp(),'roles':'Only original DFood train and previously studied development. No market worklist, calibration, or final-role inputs.',
        'comparison':'Single plate RGB with known source rice category (plain or mixed grain). Refit the frozen training-only rice patch localizer; no target-specific mask, actual mass, past measured meals or physical scale at query time.',
        'hypothesis':'At equal footprint area, a single compact rice mound can pile higher than narrow lobes. Reconstruct a constant-slope height above a normalized plate, proportional to distance to the silhouette boundary. This hypothesis is measurable with RGB masks but does not supply measured physical depth.',
        'feature':'A = existing soft rice area / plate box area. Rasterize the existing selected hard 16x16 patch component by nearest-neighbor repetition 8x and compute Euclidean boundary distance on a zero-padded plane. C = mean interior distance (minus half a fine pixel) / sqrt(hard mask pixels). Volume proxy V=A^1.5*C. All lengths are relative to the normalized plate box; C is scale invariant in the continuous limit.',
        'primary':PRIMARY,'controls':'Full source training same-class median; soft area only; one-feature mound V. Also reproduce published box-only predictions as an external historical comparator on the same 90 rows.',
        'models':'Original category-centered participant-balanced Huber log residual, no intercept, nonnegative first coefficient, bounded 0.5 to 2 times baseline; fixed penalty .5 from the earlier training-selected box-area arm for every model. Same usable rows for all. No search.',
        'isolation':'Only verified mask_train cases train the locator. Build the grams fitting rows from five participant-held-out localization fits. Use full mask-training locator on mass_development. Keep all 90: any missing region falls back to the same training median in all arms. Predictions are journaled without target grams before scoring.',
        'report':'Per-serving and participant-balanced MAE, P90, both rice types, paired participant-cluster percentile bootstrap (5000 draws, seed 20261125); same-image geometry. Primary contrast against area only; median and historical box are secondary.',
        'shape_sanity':'A compact square must have greater dimensionless thickness than an equal-area thin rectangle. A twice enlarged rectangle should preserve C and multiply unnormalized volume by approximately eight.',
        'ridge':PENALTY,'upsample':UPSAMPLE,'roi_ridge':roi['roi_ridge'],'roi_cutoff':roi['roi_cutoff'],
        'inputs_sha256':{str(p.relative_to(ROOT)):digest(p) for p in files}})


def compactness(mask):
    expanded = np.repeat(np.repeat(mask, UPSAMPLE, 0), UPSAMPLE, 1)
    distance = distance_transform_edt(np.pad(expanded,1))[1:-1,1:-1]
    thickness = (distance[expanded]-.5).mean()
    return float(thickness / math.sqrt(expanded.sum()))


def shape_checks():
    square = np.ones((4,4), bool)
    thin = np.ones((2,8), bool)
    big = np.ones((4,16), bool)
    c, t, b = map(compactness,(square,thin,big))
    assert c > t and abs(b/t-1) < .01
    ratio = big.sum()**1.5*b / (thin.sum()**1.5*t)
    assert abs(ratio-8) < .08
    return {'square_C':c,'equal_area_thin_rectangle_C':t,'twice_scaled_rectangle_C':b,'twice_scaled_volume_ratio':ratio}


def observations(rows, features, head, cutoff):
    obs = []
    for row in rows:
        info = features.get(row['source_photo'])
        if info is None:
            continue
        picked = region(heatmap(info,head),cutoff)
        if picked is None:
            continue
        mask, soft = picked
        a = soft*DISK.sum()/GRID**2
        c = compactness(mask)
        obs.append(row | {'ln_area':math.log(a),'ln_compactness':math.log(c),'ln_volume':1.5*math.log(a)+math.log(c)})
    return obs


def predict():
    spec=read(OUT/'protocol.json')
    assert all(digest(ROOT/p)==sha for p,sha in spec['inputs_sha256'].items())
    assert not (OUT/'predictions.json').exists()
    checks=shape_checks()
    roles=cohort()
    features=read_features(ROI)
    train=roles['mask_train']+roles['mass_train']
    dev=[{key:r[key] for key in ('source_photo','meal','group','food_id')} for r in roles['mass_development']]
    annotated=[r for r in roles['mask_train'] if r['source_photo'] in features and features[r['source_photo']][2].sum()>=3]
    assert len(train)==311 and len(annotated)==74 and len(dev)==90
    training_people=sorted({r['group'] for r in train},key=lambda k:stable('anchor-crossfit-'+k))
    assert set(training_people).isdisjoint(r['group'] for r in dev)
    folds=[]; observed=[]
    for k in range(5):
        held=set(training_people[k::5]); masks=[r for r in annotated if r['group'] not in held]
        scored=[r for r in train if r['group'] in held]
        assert not {r['group'] for r in masks} & {r['group'] for r in scored}
        head=fit_heatmap(masks,features,spec['roi_ridge'])
        observed.extend(observations(scored,features,head,spec['roi_cutoff']))
        folds.append({'held_people':sorted(held),'mask_fit_people':sorted({r['group'] for r in masks}),'test_rows':len(scored)})
    gold=[json.loads(s) for s in (HISTORY/'cohort_train.jsonl').read_text().splitlines()]
    anchor=create_anchor(gold)
    head=fit_heatmap(annotated,features,spec['roi_ridge'])
    fits={name:fitted(observed,fields,anchor,PENALTY) for name,fields in ARMS.items()}
    dev_obs={r['source_photo']:r for r in observations(dev,features,head,spec['roi_cutoff'])}
    predictions=[]
    for r in dev:
        typ=r['food_id']; photo=r['source_photo']; prior=float(anchor[typ]); geom=dev_obs.get(photo)
        row=r | {'class_median':prior,'has_roi':geom is not None,
                 'geometry':{k:geom[k] for k in ('ln_area','ln_compactness','ln_volume')} if geom else None}
        for arm,(centers,beta) in fits.items():
            row[arm]=prior
            if geom is not None:
                delta=np.asarray([geom[k] for k in ARMS[arm]])-centers[typ]
                row[arm]=float(prior*np.exp(np.clip(delta @ beta,-math.log(2),math.log(2))))
        predictions.append(row)
    save(OUT/'predictions.json',predictions)
    save(OUT/'fit.json',{'train_rows':len(train),'geometry_fit_rows':len(observed),'people_in_weight_fit':len({r['group'] for r in observed}),
         'folds':folds,'shape_checks':checks,'fitted':{arm:{'centers':{c:v.tolist() for c,v in ctr.items()},'beta':beta.tolist()} for arm,(ctr,beta) in fits.items()},
         'train_targets_sha256':digest(HISTORY/'cohort_train.jsonl'),'source_prior':{c:anchor[c] for c in (0,15)}})
    save(OUT/'prediction_lock.json',{'locked_utc':stamp(),'predictions_sha256':digest(OUT/'predictions.json'),
         'protocol_sha256':digest(OUT/'protocol.json'),'fit_sha256':digest(OUT/'fit.json'),'predictions':len(predictions)})
    print('Fitted',len(observed),'cross-fitted regions. Locked',len(predictions),'development estimates.',flush=True)


def score():
    lock=read(OUT/'prediction_lock.json')
    assert lock['predictions_sha256']==digest(OUT/'predictions.json') and lock['protocol_sha256']==digest(OUT/'protocol.json')
    spec=read(OUT/'protocol.json'); assert all(digest(ROOT/p)==sha for p,sha in spec['inputs_sha256'].items())
    rows=read(OUT/'predictions.json')
    check={(r['id'],r['food_id']):r for s in (HISTORY/'cohort_development.jsonl').read_text().splitlines() if (r:=json.loads(s))['food_id'] in (0,15)}
    old={(r['photo'],r['food_id']):r for r in read(PRIOR_BOX/'predictions.json')['targets']}
    assert len(old)==len(rows)==90
    for r in rows:
        key=(r['source_photo'],r['food_id']); original=check[key]; past=old[key]
        assert (original['meal'],original['person'],original['grams']) == (r['meal'],r['group'],past['grams'])
        assert past['same_food_median']==r['class_median'] and past['has_roi']==r['has_roi']
        r.update({'grams':original['grams'],'previous_box':past['box_area']})
    methods=['class_median',*ARMS,'previous_box']
    result={m:summary(rows,m) for m in methods}
    assert math.isclose(result['previous_box']['mae_g'],read(PRIOR_BOX/'result.json')['all_development']['box_area']['mae_g'])
    save(OUT/'scored_rows.json',rows)
    save(OUT/'result.json',{'scored_utc':stamp(),'protocol_sha256':lock['protocol_sha256'],'predictions_sha256':lock['predictions_sha256'],
         'scored_sha256':digest(OUT/'scored_rows.json'),'analysis':'Development only, no model or hyperparameter selection on the development outcomes.',
         'all':result,'geometry_available':sum(r['has_roi'] for r in rows),
         'by_food':{i:{m:summary([r for r in rows if r['food_id']==i],m) for m in methods} for i in (0,15)},
         'paired_cluster_mae_delta_95_g':{k:{'delta':result[PRIMARY]['mae_g']-result[k]['mae_g'],'interval':paired_interval(rows,PRIMARY,k)} for k in ('area_only','class_median','previous_box')},
         'heldout_or_market_inputs_used':False,'deployed':False})
    print({k:(v['mae_g'],v['participant_mae_g']) for k,v in result.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('freeze','predict','score'))
    {'freeze':freeze,'predict':predict,'score':score}[cli.parse_args().stage]()
