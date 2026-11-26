"""Freeze existing HTTP and training-only median on untouched Cafe2 inputs; open reference only after challenge lock."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ingredient_photo_portion_v1/unseen_sessions'
META = ROOT / 'data/raw/nutrition5k/metadata'
TRAIN = ROOT / 'runs/named_rgb_grams_v1/nutrition5k/train.json'


def read(p): return json.loads(p.read_bytes())


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if p.exists() and p.read_text() != text: raise ValueError(f'Changed lock: {p}')
    if not p.exists(): p.write_text(text)


def get_inputs():
    lock = read(OUT / 'input_lock.json')
    if lock['query_manifest_sha256'] != sha(OUT / 'queries.json'): raise ValueError('changed blind inputs')
    return read(OUT / 'queries.json')


def medians(names):
    ids = {p['photo'] for p in read(TRAIN)}
    if len(ids) != 1873: raise ValueError('training data changed')
    observations = {n: [] for n in names}
    with (META / 'dish_metadata_cafe1.csv').open() as f:
        for row in csv.reader(f):
            if row[0] not in ids: continue
            sums = {}
            for i in range(6,len(row),7):
                n = row[i+1]; g = float(row[i+2]);
                if g > 0 and n in names: sums[n] = sums.get(n,0.) + g
            for n, g in sums.items(): observations[n].append(g)
    return {n: (len(vals), median(vals)) for n, vals in observations.items()}


def freeze_baselines(url):
    jobs = get_inputs(); prior = medians({q['target_name'] for q in jobs})
    info = read_info(url) if jobs else None
    results = []
    for q in jobs:
        p = ROOT / q['path']
        if sha(p) != q['image_sha256']: raise ValueError('image changed')
        body = json.dumps({'image':base64.b64encode(p.read_bytes()).decode('ascii'), 'class_name':q['class_name']}).encode()
        req = Request(url+'/api/ingredient-photo-portion',body,{'Content-Type':'application/json','X-Food-Token':info['token']})
        with urlopen(req,timeout=90) as response: result = json.load(response)
        if result['class_name'] != q['class_name'] or result['target_name'] != q['target_name'] or result['confirmation_required'] is not True:
            raise ValueError('wrong response')
        n, g = prior[q['target_name']]
        results.append({'query_id':q['query_id'],'image_sha256':q['image_sha256'],'source_training_positives':n,
                        'median_train_g':g,'web_g':result['estimated_g'],'response':result})
    save(OUT/'baseline_predictions.json',results)
    save(OUT/'baseline_lock.json',{'predictions_sha256':sha(OUT/'baseline_predictions.json'),
        'input_lock_sha256':sha(OUT/'input_lock.json'),'training_sha256':sha(TRAIN),'script_sha256':sha(Path(__file__)),
        'cafe1_metadata_sha256':sha(META/'dish_metadata_cafe1.csv'),'queries':len(jobs)})
    print('locked baseline responses',len(results),'source labels withheld')


def read_info(url):
    with urlopen(url+'/api/info',timeout=20) as r: info=json.load(r)
    if not info['ingredient_photo_portion']['ready']: raise ValueError('HTTP estimator unavailable')
    return info


def score(challenger, expected_sha, method):
    # Challenger input is a previously locked JSON list with query_id and grams, or an enclosing rows list.
    # Accept a key specific to the caller's published challenger, without guessing missing IDs or changing values.
    if sha(challenger) != expected_sha: raise ValueError('challenger prediction receipt mismatch')
    original = read(challenger); preds = original if isinstance(original,list) else original['rows']
    mapped = {r['query_id']:r[method] for r in preds}
    jobs = get_inputs(); all_ids={q['query_id'] for q in jobs}
    if set(mapped) != all_ids or len(mapped) != len(preds): raise ValueError('challenge coverage mismatch')
    base = read(OUT/'baseline_predictions.json')
    if sha(OUT/'baseline_predictions.json') != read(OUT/'baseline_lock.json')['predictions_sha256']: raise ValueError('baseline lock changed')
    baselines={r['query_id']:r for r in base}
    with (META/'ingredients_metadata.csv').open() as f: densities={int(r['id']):(r['ingr'],float(r['cal/g'])) for r in csv.DictReader(f)}
    targets={(q['photo'],q['target_name']):q for q in jobs}
    out=[]
    with (META/'dish_metadata_cafe2.csv').open() as stream:
        for row in csv.reader(stream):
            for i in range(6,len(row),7):
                n, density=densities[int(row[i].split('_')[-1])];key=(row[0],n)
                if key not in targets: continue
                q=targets[key]; qid=q['query_id']; grams=float(row[i+2]); energy=float(row[i+3]);
                if not (grams>0 and abs(energy-grams*density)<1e-6): raise ValueError('invalid official energy')
                vals={'web':baselines[qid]['web_g'],'training_median':baselines[qid]['median_train_g'],
                      'challenger':mapped[qid]}
                out.append({'query_id':qid,'photo':row[0],'name':n,'source_ingredient_id':row[i],
                    'reference_g':grams,'reference_kcal':energy,'source_kcal_per_g':density,
                    'predictions_g':vals,'absolute_gram_error':{m:abs(x-grams) for m,x in vals.items()},
                    'mass_induced_absolute_kcal_error':{m:abs(x-grams)*density for m,x in vals.items()}})
    if len(out)!=len(jobs): raise ValueError('eligible source row mismatch')
    save(OUT/'scored_once.json',{'input_lock_sha256':sha(OUT/'input_lock.json'),'baseline_lock_sha256':sha(OUT/'baseline_lock.json'),
        'challenger_sha256':expected_sha,'challenger_file':str(challenger),'challenger_value_field':method,
        'official_source_sha256':sha(META/'dish_metadata_cafe2.csv'),'rows':out,
        'scope':'One time session is at most one case. No standard errors, interval, generalization ranking or update of estimator from this run.'})
    print('scored frozen independent queries:',len(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('step',choices=['freeze','score'])
    parser.add_argument('--url',default='http://127.0.0.1:8802');parser.add_argument('--challenger',type=Path)
    parser.add_argument('--sha256');parser.add_argument('--value-field',default='grams');args=parser.parse_args()
    if args.step=='freeze': freeze_baselines(args.url)
    else: score(args.challenger,args.sha256,args.value_field)
