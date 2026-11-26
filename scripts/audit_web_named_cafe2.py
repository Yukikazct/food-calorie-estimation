"""Independently verify the known-name Cafe2 product comparison from publisher CSVs, original training head and RGBs."""
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import re
from statistics import mean, median
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'runs'
OUT = R / 'ingredient_photo_portion_v1/external'
RAW = ROOT / 'data/raw/nutrition5k'
TRAIN = R / 'named_rgb_grams_v1/nutrition5k/train.json'
TRAINING = R / 'nutrition5k_privileged_depth_v1'
OVER = R / 'nutrition5k_cafe2_external_v1/photos.json'
SIDE = R / 'nutrition5k_cafe2_paired_angle_v1/photos.json'
USDA = ROOT / 'data/raw/usda_sr_legacy_201804/fdc_sr_legacy_201804.zip'
METHODS = ('web', 'food_r1', 'median')
D = Decimal


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def lookup_usda(mapping):
    recipe = load(ROOT / 'data/recipe_ingredients.json')
    check(sha(USDA) == recipe['source_releases']['usda_fdc']['sha256'], 'USDA zip hash')
    by_id = {key.split('_')[-1]: key for key in mapping}
    result = {}
    with zipfile.ZipFile(USDA) as archive:
        def table(name):
            file = next(n for n in archive.namelist() if n.endswith('/' + name + '.csv'))
            return csv.DictReader(io.TextIOWrapper(archive.open(file), encoding='utf-8-sig'))
        labels = {r['fdc_id']: r['description'] for r in table('food') if r['fdc_id'] in by_id}
        for r in table('food_nutrient'):
            if r['fdc_id'] not in by_id or r['nutrient_id'] != '1008':
                continue
            key = by_id[r['fdc_id']]
            ref = recipe['entries'][key]['references'][0]
            kcal = D(r['amount'])
            check(key not in result and ref['energy_record_id'] == int(r['id']) and
                  ref['source_description'] == labels[r['fdc_id']] and kcal == D(str(ref['kcal_per_100g'])), key)
            result[key] = {'food_id': int(r['fdc_id']), 'description': labels[r['fdc_id']],
                           'usda_kcal_per_g': float(kcal / 100)}
    check(set(result) == set(mapping), 'USDA source cover')
    return result


def original(cafe, ids, target_names, density):
    all_plates, duplicate_names, source_ids = {}, [], defaultdict(set)
    with (RAW / 'metadata' / f'dish_metadata_{cafe}.csv').open() as f:
        for row in csv.reader(f):
            if row[0] not in ids:
                continue
            check(row[0] not in all_plates and (len(row) - 6) % 7 == 0, 'row shape/identity')
            d = {}
            for i in range(6, len(row), 7):
                iid, name, grams, energy = row[i:i + 4]
                if name not in target_names:
                    continue
                ident = int(iid.split('_')[-1]); g, e = D(grams), D(energy)
                check(g > 0 and name == density[ident][0], f'{cafe} positive name/ingredient ID')
                if cafe == 'cafe2':
                    check(e == density[ident][1] * g, f'{cafe} official kcal not consistent: {name}')
                if name in d:
                    duplicate_names.append([row[0], name])
                source_ids[name].add(ident)
                d[name] = (g, density[ident][1])
            all_plates[row[0]] = d
    check(set(all_plates) == ids and not duplicate_names and all(len(v) == 1 for v in source_ids.values()),
          f'{cafe} source did not have unique per-plate exact names')
    return all_plates


def report_stats(rows):
    if not rows:
        return {'n': 0, 'groups': 0}
    groups = sorted({r['group'] for r in rows})
    errors = {m: [r[m] - r['truth_g'] for r in rows] for m in METHODS}
    # Bootstrap paired differences aggregated over all resampled queries, with the entire time session resampled.
    counts = np.array([sum(r['group'] == g for r in rows) for g in groups])
    samples = np.random.default_rng(20261126).choice(len(groups), size=(10000, len(groups)), replace=True)
    ci = {}
    for m in ('food_r1', 'median'):
        differences = [abs(x) - abs(y) for x, y in zip(errors['web'], errors[m])]
        totals = np.array([sum(d for d, r in zip(differences, rows) if r['group'] == g) for g in groups])
        distribution = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
        ci[f'web_minus_{m}'] = np.percentile(distribution, [2.5, 97.5]).tolist()
    return {'n': len(rows), 'names': len({r['name'] for r in rows}), 'groups': len(groups),
            'mae_g': {m: mean(map(abs, es)) for m, es in errors.items()},
            'median_absolute_g': {m: median(map(abs, es)) for m, es in errors.items()},
            'signed_g': {m: mean(es) for m, es in errors.items()},
            'mass_induced_kcal_mae': {m: mean(abs(e) * r['kcal_per_g'] for e, r in zip(es, rows)) for m, es in errors.items()},
            'web_selected_usda_kcal_mae_to_source': mean(abs(r['web'] * r['usda_per_g'] - r['truth_g'] * r['kcal_per_g']) for r in rows),
            'paired_95_g': ci}


def close_tree(a, b):
    if isinstance(a, dict):
        check(set(a) == set(b), f'key mismatch {set(a) ^ set(b)}')
        for k in a:
            close_tree(a[k], b[k])
    elif isinstance(a, list):
        check(len(a) == len(b), 'length')
        for x, y in zip(a, b): close_tree(x, y)
    elif isinstance(a, (int, float)):
        check(math.isclose(a, b, abs_tol=1e-9, rel_tol=0), f'{a} vs {b}')
    else:
        check(a == b, f'{a} vs {b}')


def replay_head(jobs, arm):
    """Replay the original, unexported model with raw pixels, independent input and patch pooling."""
    from PIL import Image, ImageOps
    from safetensors.torch import load_file
    import torch
    from transformers import AutoModel
    sys.path.insert(0, str(ROOT))
    from study_nutrition5k_depth_teacher import GeometryPortions
    torch.set_num_threads(2)
    spec = load(TRAINING / 'model.json')
    weights = TRAINING / 'rgb_geometry.safetensors'
    check(sha(weights) == spec['weights']['rgb_geometry'] and spec['best'] == 'rgb_geometry_25', 'original model')
    original_head = GeometryPortions(np.ones(len(spec['names']), dtype=np.float32)).eval()
    original_head.load_state_dict(load_file(str(weights)))
    encoder = AutoModel.from_pretrained(ROOT / 'models/dinov2-small', local_files_only=True).eval()
    by_file = defaultdict(list)
    for job in jobs: by_file[job['path']].append(job)
    records = []
    mu = torch.tensor([.485, .456, .406]).reshape(3,1,1)
    sd = torch.tensor([.229, .224, .225]).reshape(3,1,1)
    with torch.inference_mode():
        for file, subset in sorted(by_file.items()):
            with Image.open(ROOT / file) as image:
                rgb = ImageOps.exif_transpose(image).convert('RGB')
            ratio = 224 / max(rgb.size)
            target = (max(1, round(rgb.width * ratio)), max(1, round(rgb.height * ratio)))
            img = Image.new('RGB', (224,224), (114,114,114))
            img.paste(rgb.resize(target, Image.Resampling.BILINEAR), tuple((224 - x) // 2 for x in target))
            pixels = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2,0,1) / 255
            full = encoder(pixel_values=((pixels - mu) / sd).unsqueeze(0)).last_hidden_state
            patch_grid = full[:,1:].reshape(1, 8, 2, 8, 2, 384)
            pooled = patch_grid.mean((2,4)).reshape(1,64,384)
            tokens = torch.cat([full[:,:1], pooled], dim=1)
            tokens = (tokens / tokens.norm(p=2,dim=-1,keepdim=True)).half().float()
            result = original_head(tokens)[0][0]
            for q in subset:
                g = float(result[spec['names'].index(q['target_name'])]); baseline = arm[q['query_id']]['grams']
                records.append({'query_id': q['query_id'], 'original_g': g,
                                'http_g': baseline, 'absolute_difference_g': abs(g - baseline)})
    max_diff = max(r['absolute_difference_g'] for r in records)
    check(max_diff <= .005, f'independent raw-to-head numeric divergence {max_diff} g')
    return {'unique_photo_views': len(by_file), 'queried_food_outputs': len(records), 'maximum_difference_g': max_diff,
            'all': records, 'comparison_atol_g': .005, 'original_safetensor_sha256': sha(weights)}


def main():
    protocol = load(OUT / 'protocol.json')
    for path, digest in protocol['hashes'].items(): check(sha(ROOT / path) == digest, f'protocol source: {path}')
    arms = {}
    for m in ('web', 'food_r1'):
        lock = load(OUT / f'{m}_lock.json'); p = OUT / f'{m}.jsonl'
        check(sha(p) == lock['sha256'] and sha(OUT / 'protocol.json') == lock['protocol'], m + ' prediction lock')
        lines = [json.loads(s) for s in p.read_text().splitlines()]
        arms[m] = {r['query_id']: r for r in lines}
        check(len(arms[m]) == len(lines) == lock['queries'] == 89, 'duplicate query IDs')
    mapping = protocol['mapping']; names = set(mapping.values())
    check(len(mapping) == len(names) == 16, 'mapping cardinality')
    usda = lookup_usda(mapping)
    with (RAW / 'metadata/ingredients_metadata.csv').open() as f:
        density = {int(r['id']): (r['ingr'], D(r['cal/g'])) for r in csv.DictReader(f)}
    train_ids = {r['photo'] for r in load(TRAIN)}
    check(len(train_ids) == 1873 and train_ids <= set((RAW / 'dish_ids/splits/depth_train_ids.txt').read_text().split()), 'official training split')
    tr = original('cafe1', train_ids, names, density)
    medians = {n: median([d[n][0] for d in tr.values() if n in d]) for n in names}
    photos = {'overhead': {r['photo']: r for r in load(OVER)}, 'camera_a': {r['photo']: r for r in load(SIDE)}}
    overhead = photos['overhead']; sides = photos['camera_a']
    check(len(overhead) == len({p['group'] for p in overhead.values()}) == 48 and len(sides) == 34 and
          set(sides) < set(overhead) and set(overhead).isdisjoint(train_ids), 'cross-view photo cohort')
    c2 = original('cafe2', set(overhead), names, density)
    wanted = {(view, p, n) for view, files in photos.items() for p in files for n in c2[p]}
    jobs = load(OUT / 'queries.json')
    triples = [(q['view'], q['photo'], q['target_name']) for q in jobs]
    check(len(wanted) == len(triples) == len(set(triples)) == 89 and set(triples) == wanted, 'query set')
    fmt = {q['prompt'].replace(q['target_name'], 'TARGET') for q in jobs}
    check(len(fmt) == 1 and 'TARGET' in next(iter(fmt)) and not re.search(r'\d+(?:\.\d+)?\s*g\b', next(iter(fmt))), 'prompt varies with amounts')
    for photo in sides:
        check(sides[photo]['group'] == overhead[photo]['group'], 'physical plate group mismatched')
    for v in photos.values():
        for meta in v.values(): check(sha(ROOT / meta['path']) == meta['image_sha256'], 'image changed')
    evidence = []
    for q in jobs:
        v, p, n = q['view'], q['photo'], q['target_name']
        k = q['class_name']; meta = photos[v][p]; qid = q['query_id']
        check(set(q) == {'class_name','group','image_sha256','path','photo','prompt','query_id','system','target_name','view'} and
              q['system'] == 'You are a cooking and nutrition assistant.' and mapping[k] == n and
              all(q[z] == meta[z] for z in ('image_sha256','path','group')), 'query fields')
        a, b = arms['web'][qid], arms['food_r1'][qid]
        check(a['image_sha256'] == b['image_sha256'] == q['image_sha256'], 'prediction photo')
        web = a['response']; check(web == {'class_name': k, 'target_name': n, 'estimated_g': a['grams'],
                                             'confirmation_required': True}, 'HTTP target and confirmation')
        answer = re.fullmatch(r'<answer>The ingredient is (.+?)\. It weighs (\d+(?:\.\d+)?) g and provides .*?</answer>\s*', b['response'], flags=re.I|re.S)
        check(answer and answer[1].lower() == n and float(answer[2]) == b['grams'] and 0 < a['grams'] <= 5000 and 0 < b['grams'] <= 5000, 'native response grams')
        grams, kd = c2[p][n]
        evidence.append({'photo':p,'query_id':qid,'group':meta['group'],'view':v,'name':n,'class_name':k,
                         'truth_g':float(grams),'kcal_per_g':float(kd),'usda_per_g':usda[k]['usda_kcal_per_g'],
                         'median':float(medians[n]),'web':a['grams'],'food_r1':b['grams']})
    # Compare only after independent extraction, baselines, scoring and group bootstrap.
    results = {}
    for domain, subset in [('overhead',[r for r in evidence if r['view'] == 'overhead']),
                           ('camera_a',[r for r in evidence if r['view'] == 'camera_a']),
                           ('paired_overhead',[r for r in evidence if r['view'] == 'overhead' and r['photo'] in sides])]:
        results[domain] = {'eligible':len(subset),'web_returned':len(subset),'public_returned':len(subset),
                           'common':report_stats(subset),'heavy':report_stats([r for r in subset if r['truth_g'] >= 100]),
                           'by_name':{n: report_stats([r for r in subset if r['name'] == n]) for n in {r['name'] for r in subset}}}
    close_tree(evidence, load(OUT / 'scored.json'))
    close_tree(results, load(OUT / 'metrics.json'))
    replay = replay_head(jobs, arms['web'])
    ref_rows = [r for r in evidence if r['view'] == 'overhead']
    for key, item in usda.items():
        n = mapping[key]; subset = [r for r in ref_rows if r['name'] == n]
        item.update({'name':n,'cafe1_train_n':sum(n in d for d in tr.values()), 'cafe1_median_g':float(medians[n]),
                     'n_overhead':len(subset),'source_kcal_per_g':next((float(v) for name,v in density.values() if name==n),None)})
    record = {'verified_inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__), OVER, SIDE, TRAIN, USDA,
        RAW/'metadata/ingredients_metadata.csv',RAW/'metadata/dish_metadata_cafe1.csv',RAW/'metadata/dish_metadata_cafe2.csv',
        OUT/'protocol.json',OUT/'web_lock.json',OUT/'food_r1_lock.json',OUT/'queries.json',OUT/'scored.json',OUT/'metrics.json']},
        'source_positive_names_only': True, 'independently_verified_visible_or_preparation_matches': False,
        'compared_exact_source_name_duplicates':0,'catalog':usda,'physical_overhead_plates':48,'physical_side_plates':34,
        'source_portion_range_overhead_g':[min(r['truth_g'] for r in ref_rows),max(r['truth_g'] for r in ref_rows)],
        'both_views_share_exact_physical_plate_and_name':True,'independent_aggregates':results,
        'original_training_definition_replay':replay, 'per_query_from_official_csv':evidence}
    out = OUT / 'independent_official_audit.json'
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'{len(evidence)} queries, 1873 train plates, 16 USDA entries, {replay["unique_photo_views"]} raw RGB replays, max {replay["maximum_difference_g"]} g. {sha(out)}')


if __name__ == '__main__':
    main()
