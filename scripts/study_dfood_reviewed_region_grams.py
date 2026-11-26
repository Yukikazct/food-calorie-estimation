"""Hold gram calibration fixed while replacing only the target's image region."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from extract_dfood_nonrice_auto_rois import plate_source
from prepare_dishseg_pilot import difference_hash
from study_dfood_nonrice_mask_portions import (
    HISTORY, MENU_LOCK, PHOTOS, ROOT, candidate_rows, digest, features, fit_menu, grouped_meals,
    metric, paired_interval, predict, read, shape, tabulate, train_adjustment, write_new,
)

RUN = ROOT / 'runs/dfood_reviewed_region_grams_v1'
CAL = ROOT / 'runs/dfood_adapted_mask_portions_v1'
LOC = ROOT / 'runs/dfood_reviewed_development_localization_v1'
ASSIGN = ROOT / 'runs/dfood_reviewed_development_assignment_v1'
GOLD = ROOT / 'runs/dfood_development_blind_binding_v1/reconciliation'
MENU = ROOT / 'data/processed/chinese_portions_v2/menu.json'
VIEWS = ('automatic', 'best_proposal', 'native_contour')


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Frozen source changed: {path}')
    return read(path)


def calibration():
    old = read(CAL / 'adapted/result.json')
    setup = checked(CAL / 'adapted/protocol.json', old['protocol_sha256'])
    arm = old['chosen']
    if arm != 'assigned_area':
        raise ValueError('Expected the previously selected area-only model')
    cache = CAL / 'adapted_candidates.jsonl'
    if digest(cache) != old['candidate_receipt_sha256']:
        raise ValueError('Calibration proposal cache changed')
    key = 'cohort_train.jsonl'
    training = HISTORY / key
    if digest(training) != read(HISTORY / 'cohort_receipt.json')['role_artifact_hashes'][key]:
        raise ValueError('Frozen training meals changed')
    excluded = set(setup['training_participants_reserved_for_localization'])
    train = [row for line in training.read_text().splitlines()
             if (row := json.loads(line))['person'] not in excluded]
    grams = grouped_meals(train)
    menu = fit_menu(grams, read(MENU_LOCK)['selected'])
    geometry = features(candidate_rows(cache, setup), setup)
    fit_rows = tabulate(grams, geometry, menu)
    if len(fit_rows) != old['training_supported']:
        raise ValueError('Different calibration denominator')
    params = train_adjustment(fit_rows, arm, old['penalty'][arm])
    # Check all original outputs from their recorded visual inputs, including fallbacks.
    previous = checked(CAL / 'adapted/predictions.json', old['predictions_sha256'])
    reproduced = predict(previous, {arm: params})
    if any(abs(a[arm] - b[arm]) > 1e-8 for a, b in zip(reproduced, previous, strict=True)):
        raise ValueError('Source weights or visual preprocessing failed exact replay')
    return train, menu, params, len(previous)


def isolation(train, sources, reference):
    refs = {r['photo']: r for r in reference}
    if set(refs) != set(sources):
        raise ValueError('Unexpected blind packet denominator')
    for field, target in [('person', 'participant'), ('meal', 'meal'), ('component', 'foreground_component')]:
        if {r[field] for r in train} & {r[target] for r in refs.values()}:
            raise ValueError(f'Training overlaps at {field}')
    hashes = {}
    for photo, row in refs.items():
        path = ROOT / row['image_path']
        if digest(path) != row['image_sha256'] or row['image_sha256'] != sources[photo]['image_sha256']:
            raise ValueError('Unexpected reviewed image digest')
        with Image.open(path) as image:
            hashes[photo] = difference_hash(image)
    blocked = set()
    for photo in sorted({r['id'] for r in train}):
        path = PHOTOS / f'{photo}.png'
        with Image.open(path) as image:
            bits = difference_hash(image)
        for target, other in hashes.items():
            if (bits ^ other).bit_count() <= 5:
                blocked.add(target)
    return blocked


def target_views(source, proposals, labels, outcome, receipt):
    photo = source['photo']
    _, ellipse, box, size = plate_source(source)
    packed = LOC / 'proposal_masks' / f'{photo}.npz'
    if digest(packed) != receipt['packed_region_sha256'][photo]:
        raise ValueError('Frozen proposal pixels changed')
    with np.load(packed, allow_pickle=False) as data:
        if tuple(data['shape']) != ellipse.shape or list(data['box']) != box:
            raise ValueError('Mask and plate coordinates differ')
        masks = [np.unpackbits(b, count=ellipse.size).reshape(ellipse.shape).astype(bool) for b in data['masks']]
    candidates = proposals['proposals']
    for mask, prop in zip(masks, candidates, strict=True):
        if int(mask.sum()) != prop['area_px'] or not np.isclose(mask.sum()/ellipse.sum(), prop['area_frac']):
            raise ValueError('Proposals and gram model use different area units')
    if [p['candidate_id'] for p in candidates] != list(range(len(masks))):
        raise ValueError('Proposal IDs no longer index this frozen mask pack')
    path = ROOT / labels[0]['mask_path']
    if any(digest(path) != r['mask_sha256'] for r in labels):
        raise ValueError('Source reference mask changed')
    with Image.open(path) as image:
        if image.mode != 'L' or image.size != tuple(size):
            raise ValueError('Source mask has a different pixel grid')
        gray = np.array(image)
    x0, y0, x1, y1 = box
    for label in labels:
        food = label['food_id']
        report = outcome[photo, food]
        target = gray == label['source_native_mask_index']
        full = int(target.sum())
        if full != label['source_native_pixels'] or full == 0:
            raise ValueError('Unexpected native pixel count')
        crop = target[y0:y1, x0:x1]
        inter = [int((m & crop).sum()) for m in masks]
        ious = [i/(full + c['area_px'] - i) for i, c in zip(inter, candidates, strict=True)]
        best = max(range(len(ious)), key=lambda i: (ious[i], -i), default=None)
        best_iou = ious[best] if best is not None else 0.
        chosen = report['selected_candidate']['one_to_one']
        if not np.isclose(best_iou, report['oracle_iou']) or not np.isclose(
                ious[chosen] if chosen is not None else 0., report['selected_iou']['one_to_one']):
            raise ValueError('IoU differs from original localization benchmark')
        clipped = crop & ellipse
        count = int(clipped.sum())
        native = None
        if count:
            ys, xs = np.nonzero(clipped)
            native = {'bbox_xyxy': [int(xs.min())+x0, int(ys.min())+y0, int(xs.max())+x0+1, int(ys.max())+y0+1],
                      'area_px': count, 'area_frac': count / int(ellipse.sum())}
        # An oracle may pick the best candidate only when a qualifying candidate exists.
        oracle = best if best_iou >= .50 else None
        views = dict(zip(VIEWS, (shape(candidates[chosen], box) if chosen is not None else None,
                                 shape(candidates[oracle], box) if oracle is not None else None, shape(native, box)), strict=True))
        yield label, views, {'automatic_id': chosen, 'best_qualifying_id': oracle, 'best_iou': best_iou,
                             'native_fraction_inside_plate': count/full, 'localization_outcome': report['outcome']['one_to_one']}


def generate(out):
    out.mkdir(exist_ok=False)
    sources = {r['photo']: r for r in read(LOC/'protocol.json')['inputs']}
    receipt = read(LOC/'prediction_receipt.json')
    pred = {r['photo']: r for r in checked(LOC/'predictions.json', receipt['prediction_sha256'])}
    reference = checked(GOLD/'confirmed_name_region_only.json', read(GOLD/'receipt.json')['confirmed_sha256'])
    scored = read(ASSIGN/'result.json')
    outcome = {(r['photo'], r['food_id']): r for r in scored['rows']}
    train, menu, params, old_targets = calibration()
    blocked = isolation(train, sources, reference)
    write_new(out/'protocol.json', {'scope': 'Reused development only, previously selected gram model and penalties. '
        'All arms receive the same complete menu. Reference regions are for diagnosis. The best-proposal arm requires IoU >=.50. '
        'Native mask area uses the same automatic plate ellipse. Missing visual support falls back to the identical menu prior. '
        'Unsupported menus and train-near duplicates are counted separately. MAE in kcal holds source energy per 100 g fixed.',
        'frozen_train_dishes': len(menu['foods']), 'calibration_reproduced_targets': old_targets,
        'train_people': len({r['person'] for r in train}), 'reviewed_targets': len(reference),
        'train_near_duplicate_dev_photos': sorted(blocked), 'area_beta': params[2].tolist(),
        'sources_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), CAL/'adapted/result.json',
            MENU_LOCK, LOC/'prediction_receipt.json', ASSIGN/'result.json', GOLD/'confirmed_name_region_only.json', MENU)}})
    rows, excluded = [], []
    for photo, source in sources.items():
        labels = [r for r in reference if r['photo'] == photo]
        meals = [{'id': photo, 'meal': labels[0]['meal'], 'person': labels[0]['participant'],
                  'grams': {f'dfood_{int(k):03d}': None for k in source['menu']}}]
        empty = {k: {} for k in ('assigned', 'assigned_ids', 'independent', 'independent_ids')}
        priors = {r['food_id']: r for r in tabulate(meals, {photo: empty}, menu)}
        for label, views, detail in target_views(source, pred[photo], labels, outcome, receipt):
            f = label['food_id']
            if f not in priors or photo in blocked:
                excluded.append({'photo': photo, 'food_id': f, 'reason': 'train_near_duplicate' if photo in blocked else 'no_train_menu_support'})
                continue
            base = priors[f]
            row = {k: base[k] for k in ('photo', 'person', 'meal', 'food_id', 'dish_median', 'menu_prior')}
            for name in VIEWS:
                res, = predict([base | {'assigned': views[name]}], {'assigned_area': params})
                row[name] = res['assigned_area']
                row[name+'_covered'] = res['covered']['assigned_area']
                row[name+'_area_fraction'] = float(np.exp(views[name][0])) if views[name] else None
            rows.append(row | detail)
    if len(reference) != len(rows) + len(excluded):
        raise ValueError('Incomplete review accounting')
    write_new(out/'predictions.json', rows)
    write_new(out/'coverage.json', excluded)
    write_new(out/'prediction_receipt.json', {p: digest(out/p) for p in ('predictions.json', 'coverage.json', 'protocol.json')})


def score(out):
    lock = read(out/'prediction_receipt.json')
    predictions = checked(out/'predictions.json', lock['predictions.json'])
    excluded = checked(out/'coverage.json', lock['coverage.json'])
    protocol = checked(out/'protocol.json', lock['protocol.json'])
    gold = checked(GOLD/'official_weighed_bindings.json', read(GOLD/'official_binding_receipt.json')['bindings_sha256'])
    lookup = {(r['photo'], r['food_id']): r for r in gold}
    if len(lookup) != len(gold) or len(gold) != protocol['reviewed_targets'] or {(r['photo'],r['food_id']) for r in predictions+excluded} != lookup.keys():
        raise ValueError('Gram labels and review targets differ')
    density = {r['id']: r['kcal_per_100g'] for r in checked(MENU, protocol['sources_sha256'][str(MENU.relative_to(ROOT))])}
    rows = [r | {'grams': lookup[r['photo'], r['food_id']]['observed_grams'], 'kcal_per_100g': density[r['food_id']]} for r in predictions]
    arms = ('dish_median', 'menu_prior', *VIEWS)
    def summarize(batch):
        return {a: metric(batch, a) | {'portion_only_mae_kcal': float(np.mean([abs(r[a]-r['grams'])*r['kcal_per_100g']/100 for r in batch]))} for a in arms}
    result = {'scored': len(rows), 'excluded': dict(Counter(r['reason'] for r in excluded)), 'metrics': summarize(rows),
              'covered': {a: sum(r[a+'_covered'] for r in rows) for a in VIEWS},
              'per_outcome': {k: summarize([r for r in rows if r['localization_outcome'] == k]) for k in sorted({r['localization_outcome'] for r in rows})},
              'per_participant': {p: summarize([r for r in rows if r['person'] == p]) for p in sorted({r['person'] for r in rows})},
              'cluster_interval_vs_automatic_g': {a: paired_interval(rows, a, 'automatic') for a in VIEWS[1:]},
              'truth_sha256': digest(GOLD/'official_weighed_bindings.json'), 'prediction_sha256': lock['predictions.json']}
    write_new(out/'result.json', result)
    print(json.dumps({k: result[k] for k in ('scored', 'excluded', 'metrics', 'covered')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('generate', 'score'))
    parser.add_argument('--output', type=Path, default=RUN)
    args = parser.parse_args()
    (generate if args.phase == 'generate' else score)(args.output)
