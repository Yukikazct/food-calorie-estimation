"""Replay the frozen DFood RGB-only dish recognizer and portion gallery on the historical market worklist."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn.functional import normalize
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.chinese_portions import PlateLocator, plate_box
from foodcal.context_mass import letterbox_tensor
from prepare_dishseg_pilot import difference_hash
from prepare_named_rgb_mass import DINO, MENU, read, rgb, write_new
from replay_dfood_photo_to_meal import CAL, FEATURES, OUT as ORIGINAL, read_inputs, verify_spec
from study_named_rgb_mass import priors, retrieval

OUT = ROOT/'runs/dfood_rgb_market_rice_replay_v1'
MARKET = ROOT/'runs/market_comparison_20261125'
WORK = MARKET/'same_image_worklist.json'
MEALS = ROOT/'data/processed/chinese_plate_meals_v1/meals.json'
COMPONENTS = ROOT/'runs/dfood_plate_fragment_audit_v1/source_components.json'
SPLITS = ROOT/'runs/chinese_portion_study_v1/menu/splits.json'
LOCATOR = ROOT/'models/grounding-dino-tiny'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def fit_heads(vectors, grams, groups):
    """Serialize the existing full-development C=.1 solution, including its penalized bias."""
    center = vectors.mean(0)
    scale = np.maximum(vectors.std(0), 1e-7)
    x = np.column_stack(((vectors-center)/scale, np.ones(len(vectors))))
    count = Counter(groups)
    weights = np.array([1/count[p] for p in groups])
    weights *= len(weights)/weights.sum()
    labels = (grams > 0).astype(float)
    beta = np.zeros((x.shape[1], labels.shape[1]))
    constant = np.full(labels.shape[1], -1.)
    for i, y in enumerate(labels.T):
        if y.min() == y.max():
            constant[i] = y[0]
            continue
        def objective(b):
            logits = x @ b
            loss = weights @ (np.logaddexp(0.,logits) - y*logits) + .5*(b @ b)/.1
            return loss, x.T @ (weights*(expit(logits)-y)) + b/.1
        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter':300})
        if not fit.success:
            raise ValueError(fit.message)
        beta[:,i] = fit.x
    return dict(center=center, scale=scale, beta=beta, constant=constant,
                gallery=vectors, grams=grams, groups=np.array(groups))


def proposals(model, query_vectors):
    if not len(query_vectors):
        return []
    x = np.column_stack(((query_vectors-model['center'])/model['scale'], np.ones(len(query_vectors))))
    prob = expit(x @ model['beta'])
    const = model['constant'] >= 0
    prob[:,const] = model['constant'][const]
    n = len(model['gallery'])
    vectors = np.vstack((model['gallery'], query_vectors))
    train, test = np.arange(n), np.arange(n, len(vectors))
    photos = [{'group':g} for g in model['groups']] + [{'group':'query'} for _ in test]
    prior = priors(model['grams'],train)
    mass = retrieval(vectors[:,None,:],model['grams'],photos,train,test,prior)['nearest_9']
    return [[{'food_id': int(model['codes'][j]), 'score': float(scores[j]), 'estimated_g': float(mass[i,j]),
              'median_g': float(prior[j])} for j in np.argsort(-scores,kind='stable') if scores[j] >= .45]
            for i,scores in enumerate(prob)]


def freeze():
    verify_spec()
    train, dev, codes, grams, vectors, _ = read_inputs()
    assert len(train) == 418 and len(dev) == 89 and len({r['group'] for r in train}) == 55
    assert read(ORIGINAL/'selection.json')['best'] == ['logistic_0.1', .45]
    assert read(CAL/'fitting/selection.json')['visual'] == 'nearest_9'
    src = read(ORIGINAL/'prediction_receipt.json')
    assert digest(ORIGINAL/'predictions.json') == src['sha256']
    assert digest(ORIGINAL/'selection.json') == src['selection_sha256']
    assert read(CAL/'fitting/selection.json')['source_sha256'] == digest(CAL/'fitting/protocol.json')
    assert next(r['name'] for r in read(MENU) if r['id']==0) == '米饭'
    n = len(train)
    model = fit_heads(vectors[:n], grams[:n], [r['group'] for r in train])
    model['codes'] = np.array(codes)
    original = read(ORIGINAL/'predictions.json')
    matches = 0
    for labels, old, row in zip(proposals(model,vectors[n:]), original, dev, strict=True):
        assert old['photo'] == row['photo']
        assert [{k:v for k,v in p.items() if k!='score'} for p in labels] == old['suggestions']['train_selected']
        matches += len(labels)
    paths = (Path(__file__), ORIGINAL/'selection.json', ORIGINAL/'predictions.json', ORIGINAL/'protocol.json',
             CAL/'fitting/selection.json', CAL/'fitting/protocol.json', CAL/'train.json', CAL/'protocol.json',
             CAL/'feature_receipt.json', FEATURES/'global_features.npz', ROOT/'scripts/replay_dfood_photo_to_meal.py',
             ROOT/'scripts/prepare_named_rgb_mass.py', ROOT/'scripts/study_named_rgb_mass.py',
             ROOT/'scripts/extract_dfood_nonrice_auto_rois.py', ROOT/'scripts/study_dfood_region_height_texture.py',
             ROOT/'scripts/prepare_dishseg_pilot.py', ROOT/'foodcal/context_mass.py', ROOT/'foodcal/detection.py',
             ROOT/'foodcal/chinese_portions.py', MENU, MEALS, COMPONENTS, SPLITS, WORK,
             *(p for p in sorted(DINO.iterdir()) if p.is_file()), *(p for p in sorted(LOCATOR.iterdir()) if p.is_file()))
    OUT.mkdir(exist_ok=False)
    with (OUT/'fixed_model.npz').open('xb') as fp:
        np.savez_compressed(fp, **model)
    write_new(OUT/'freeze.json', {'frozen_utc':stamp(),'scope':'Historical same-image replay of one frozen research pipeline. Plain rice is source ID 0. No menu, number of dishes, participant ID, photo ID, scale value, or stored market outputs enter either model.',
        'recognizer':'Logistic C=0.1, score >=0.45 from frozen development selection; 418 original training photos, inverse-participant-frequency weights.',
        'portion':'For each proposed dish, eligible training photos contain that dish. Rank full-plate CLS cosine similarity, select the first eligible photo from each of up to nine different training people, return median grams.',
        'input':'Full source RGB; original Grounding DINO Tiny plate/bowl detector and native-resolution ellipse-masked crop, LCD color redaction and normalized DINOv2-S class token at FP16 precision. No manual box or crop label.',
        'denominators':'All 36 worklist entries. Unlocated plates and absent rice yield no weight, evaluated as zero for positive-all and 36-photo MAE. Also report positive unique coverage and matched-only MAE, false positives on all true-zero controls, FPB historical coverage and direct common-case errors. No tuning, removal or retries based on accuracy.',
        'isolation':'Audit original full RGB and redacted crop dHash (Hamming <=5), participant, meal, foreground component, photo ID and source SHA. Report any exceptions, keep the registered 36; no independent-sample claim in case of overlap.',
        'training_people':55,'training_photos':n,'reconstructed_development_photos':len(dev),
        'exact_development_dish_id_order_and_grams':matches,'raw_rgb_sanity_sample':'first two training photos, fixed before market inference',
        'previous_photos':'These same market cases were previously scored under FPB. Fresh replay for this specific frozen research estimator only.',
        'model_sha256': digest(OUT/'fixed_model.npz'), 'sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in paths}})
    print('Frozen full-training coefficients and gallery; exactly reproduced prior development photos/proposals:',len(dev),matches,flush=True)


def image_for(row):
    with Image.open(ROOT/row['path']) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def visual(row, detector, encoder):
    image = image_for(row)
    box = plate_box(image, detector)
    if box is None:
        return None, None, None
    crop = rgb(row | {'plate_bbox':box}, 'dfood')
    vec = normalize(encoder(pixel_values=letterbox_tensor(crop)[None,:]).last_hidden_state[:,0],dim=-1)
    return box, vec[0].cpu().numpy().astype(np.float16).astype(np.float32), difference_hash(crop)


def hash_distances(rows, train_hashes, key):
    pairs, minimum = [], 65
    for row in rows:
        if row[key] is None:
            continue
        for photo,bits in train_hashes.items():
            d = (row[key]^bits).bit_count()
            minimum = min(minimum, d)
            if d <= 5:
                pairs.append({'worklist':row['case_id'],'train':photo,'hamming':d})
    return {'compared_pairs':len(train_hashes)*sum(r[key] is not None for r in rows),
            'minimum':None if minimum==65 else minimum, 'distance_le5':pairs}


@torch.inference_mode()
def predict():
    spec = read(OUT/'freeze.json')
    assert all(digest(ROOT/p)==sha for p,sha in spec['sources_sha256'].items())
    assert digest(OUT/'fixed_model.npz') == spec['model_sha256']
    assert not (OUT/'predictions.json').exists()
    started = stamp()
    train = read(CAL/'train.json')
    work = read(WORK)
    assert work['capture_route'] == 'existing_single_rgb_image' and len(work['cases']) == 36
    assert all(set(row)=={'case_id','image','image_sha256'} for row in work['cases'])
    meals = read(MEALS)
    component = {p:c for c,members in read(COMPONENTS).items() for p in members}
    split = read(SPLITS)
    held_ids, training_ids = set(split['held_out']), set(split['train'])
    rows = []
    for case in work['cases']:
        p = Path(case['image']).stem
        assert p in held_ids and digest(ROOT/case['image']) == case['image_sha256']
        rows.append({'case_id':case['case_id'],'photo':p,'path':case['image'],'image_sha256':case['image_sha256'],
                     'group':meals[p].split('-')[0],'meal':meals[p],'component':component[p]})
    for tr in train:
        assert tr['photo'] in training_ids and component[tr['photo']]==tr['component'] and meals[tr['photo']]==tr['meal']
        assert tr['meal'].split('-')[0]==tr['group'] and digest(ROOT/tr['path'])==tr['image_sha256']
    overlaps={key:sorted({r[key] for r in rows} & {r[key] for r in train})
              for key in ('photo','group','meal','component','image_sha256')}
    assert not any(overlaps.values()) and len({r['case_id'] for r in rows}) == len({r['meal'] for r in rows}) == 36
    raw_bits, crop_bits = {}, {}
    for r in train:
        raw_bits[r['photo']] = difference_hash(image_for(r))
        crop_bits[r['photo']] = difference_hash(rgb(r,'dfood'))
    torch.set_num_threads(3)
    detector = PlateLocator(model_dir=LOCATOR,device='cpu')
    encoder = AutoModel.from_pretrained(DINO,local_files_only=True).to('cpu').eval()
    model = np.load(OUT/'fixed_model.npz',allow_pickle=False)
    sanity=[]
    for i,row in enumerate(train[:2]):
        box, vec, _ = visual(row,detector,encoder)
        assert box is not None
        max_box_diff = float(np.max(np.abs(np.asarray(box)-row['plate_bbox'])))
        feature_cosine = float(np.dot(vec,model['gallery'][i])/(np.linalg.norm(vec)*np.linalg.norm(model['gallery'][i])))
        assert max_box_diff < .001 and feature_cosine > .999
        sanity.append({'training_photo':row['photo'],'max_bbox_delta_fraction':max_box_diff,'cls_cosine_with_archived':feature_cosine})
    features, located = [], []
    for i,row in enumerate(rows):
        box, vec, crop_hash = visual(row,detector,encoder)
        row.update({'plate_bbox':box,'plate_located':box is not None,'redacted_crop_dhash':crop_hash,
                    'original_rgb_dhash':difference_hash(image_for(row)),'suggestions':[],'rice_grams':None})
        if vec is not None:
            located.append(i)
            features.append(vec)
        if (i+1)%6 == 0:
            print('Processed full RGB',i+1,'/',len(rows),flush=True)
    if features:
        all_proposed = proposals(model,np.stack(features))
        for i,suggestions in zip(located,all_proposed,strict=True):
            rows[i]['suggestions'] = suggestions
            rows[i]['rice_grams'] = next((p['estimated_g'] for p in suggestions if p['food_id']==0),None)
    model.close()
    write_new(OUT/'predictions.json',rows)
    write_new(OUT/'isolation.json',{'train_photos':len(train),'train_people':len({r['group'] for r in train}),
        'worklist_photos':len(rows),'worklist_people':len({r['group'] for r in rows}),
        'worklist_distinct_meals':len({r['meal'] for r in rows}), 'worklist_distinct_components':len({r['component'] for r in rows}),'train_worklist_intersections':overlaps,
        'original_rgb_dhash':hash_distances(rows,raw_bits,'original_rgb_dhash'),
        'ellipse_lcd_redacted_crop_dhash':hash_distances(rows,crop_bits,'redacted_crop_dhash'),
        'sanity_from_original_training_rgb':sanity})
    write_new(OUT/'prediction_lock.json',{'started_utc':started,'locked_utc':stamp(),'case_count':len(rows),'located':len(located),
        'freeze_sha256':digest(OUT/'freeze.json'),'prediction_sha256':digest(OUT/'predictions.json'),
        'isolation_sha256':digest(OUT/'isolation.json'),'input_worklist_sha256':digest(WORK),'model_sha256':spec['model_sha256'],
        'market_answers_used_during_fitting_or_inference':False,'device':'cpu'})
    print('Locked 36 real predictions',flush=True)


def metrics(rows, key):
    pos=[r for r in rows if r['reference_g']>0]; neg=[r for r in rows if r['reference_g']==0]
    unique=[r for r in pos if len(r[key])==1]
    assert all(len(r[key])<=1 for r in rows), 'Multiple rice estimates need separate ambiguity handling.'
    err=lambda r:abs((r[key][0] if r[key] else 0)-r['reference_g'])
    return {'positive_planned':len(pos),'positive_with_one_rice_weight':len(unique),
            'positive_coverage_fraction':len(unique)/len(pos),'positive_matched_only_mae_g':mean(map(err,unique)) if unique else None,
            'positive_all_mae_g_including_missed':mean(map(err,pos)),'true_zero_planned':len(neg),
            'false_rice_on_true_zero':sum(bool(r[key]) for r in neg),'true_zero_mae_g':mean(map(err,neg)),
            'all_cases':len(rows),'all_cases_mae_g':mean(map(err,rows))}


def score():
    from score_market_photo_comparison import LOCAL, load_cases, local_predictions
    lock=read(OUT/'prediction_lock.json')
    assert lock['case_count']==36 and digest(OUT/'predictions.json')==lock['prediction_sha256']
    assert digest(OUT/'freeze.json')==lock['freeze_sha256'] and digest(WORK)==lock['input_worklist_sha256']
    assert not (OUT/'result.json').exists()
    opened=stamp()
    source=MARKET/'same_image_answer_key.json'
    cases=load_cases(WORK,source)
    original=local_predictions(cases,LOCAL)
    records=[]
    for row in read(OUT/'predictions.json'):
        key=row['case_id']; case=cases[key]
        assert case['image_sha256']==row['image_sha256']
        observed=[r['weights_g']['single_rgb_auto'] for r in original['observations'][key]['items']]
        records.append({'case_id':key,'photo':row['photo'],'participant':row['group'],'plate_located':row['plate_located'],
                        'reference_g':case['reference_rice_grams'],'frozen_research_rice_g':[] if row['rice_grams'] is None else [row['rice_grams']],
                        'original_fpb_rice_g':observed})
    arms=('frozen_research_rice_g','original_fpb_rice_g')
    results={a:metrics(records,a) for a in arms}
    pos=[r for r in records if r['reference_g']>0]
    assert len(pos)==len(records)-len(pos)==18
    cross={key:[] for key in ('both','only_research','only_original_FPB','neither')}
    for r in pos:
        a,b=(bool(r[k]) for k in arms)
        status='both' if a and b else 'only_research' if a else 'only_original_FPB' if b else 'neither'
        cross[status].append(r['case_id'])
    common=[r for r in pos if r['case_id'] in cross['both']]
    write_new(OUT/'scored_rows.json',records)
    write_new(OUT/'result.json',{'opened_utc':opened,'scored_utc':stamp(),'answer_key_sha256':digest(source),
        'fpb_journal_sha256':digest(LOCAL),'predictions_sha256':lock['prediction_sha256'],'scored_rows_sha256':digest(OUT/'scored_rows.json'),
        'target':'DFood food_id 0 plain white rice only; no dish names supplied at inference.',
        'zero_convention':'No emitted plain-rice mass, including plate detection failure, is zero for combined absolute gram error. Matched-only MAE requires a single positive rice weight.',
        'metrics':results, 'positive_paired_coverage':cross,
        'common_positive_mae_g':{k:mean(abs(r[k][0]-r['reference_g']) for r in common) if common else None for k in arms},
        'unlocated_worklist_photos':sum(not r['plate_located'] for r in records),'unlocated_positive_photos':sum(not r['plate_located'] for r in pos)})
    print(results,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','predict','score'))
    args=cli.parse_args()
    {'freeze':freeze,'predict':predict,'score':score}[args.stage]()
