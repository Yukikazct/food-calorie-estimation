"""Measure WUR known-region portion estimation on grouped development sessions."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import eigh
import torch

from foodcal.chinese_portions import DINO_SHA
from foodcal.context_mass import letterbox_tensor
from prepare_nutrition5k_mass import capture_groups
from study_flic_portion_depth import masked_crop


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/new_rgb_portion_projects_audit_v1/wur_official_portion_index_v1'
IDS = ROOT / 'data/raw/nutrition5k/dish_ids/splits'
MODEL = ROOT / 'models/dinov2-small'
OUT = ROOT / 'runs/wur_masked_portions_strict_v1'
SEED = 27128
BATCH = 12
CV_FOLDS = 5
PCA_SIZE = 12
PENALTIES = (.01, .1, 1., 10.)
BOOTSTRAP = 10000
KINDS = ('individual_source_ingredient', 'weighted_source_components_sum', 'equal_share_mask_union')
ARMS = {'area': 1, 'geometry': 3, 'geometry_texture': 3 + PCA_SIZE}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def read(path):
    return json.loads(path.read_text())


def source_sessions():
    paths = {role: IDS / f'rgb_{role}_ids.txt' for role in ('train', 'test')}
    ids = {k: set(p.read_text().split()) for k, p in paths.items()}
    if ids['train'] & ids['test'] or len(ids['test']) != 709:
        raise ValueError('Unexpected official RGB role IDs')
    grouping = capture_groups(ids['train'] | ids['test'])
    touched = {grouping[p] for p in ids['test']}
    return ids, grouping, touched


def freeze(output, cohort, device):
    if output.exists():
        raise FileExistsError(output)
    if digest(MODEL / 'model.safetensors') != DINO_SHA:
        raise ValueError('Frozen DINOv2-S checkpoint changed')
    hashes = read(SOURCE / 'audit.json')['output_sha256']
    split_files = [SOURCE / f'{role}.jsonl' for role in ('train', 'development')]
    if any(digest(p) != hashes[p.name] for p in split_files):
        raise ValueError('Audited WUR index changed')
    paths = [Path(__file__), SOURCE / 'audit.json', SOURCE / 'protocol.json', *split_files,
             IDS / 'rgb_train_ids.txt', IDS / 'rgb_test_ids.txt', MODEL / 'config.json', MODEL / 'model.safetensors',
             ROOT / 'foodcal/context_mass.py', ROOT / 'scripts/prepare_nutrition5k_mass.py',
             ROOT / 'scripts/study_flic_portion_depth.py']
    output.mkdir(parents=True)
    write(output / 'protocol.json', {
        'cohort': cohort, 'device': device, 'features': ['log_frame_area_fraction', 'log_bbox_aspect', 'log_bbox_fill'],
        'texture': 'Frozen DINOv2-S unit CLS on foreground-only 224 letterbox. Neutral gray outside the region. '
                   'Centered by category in each fit; use 12 PCA axes computed on that training fold with session weights. '
                   'Crop retains visual appearance and mask shape.',
        'scope': 'Publisher foreground regions and supplied coarse ingredients are inference inputs. One fixed-camera '
                 'overhead RGB per dish. Source weights may include occluded food. No depth, other grams, total dish weight, '
                 'camera-session ID, stage/order or adjusted per-mask share as model inputs. No test images, labels or metrics opened.',
        'partitions': 'Use the released train/development target rows, both from official RGB train. Rebuild conservative '
                      'one-hour capture sessions from official RGB train/test IDs only. Strict cohort excludes test-touched '
                      'sessions under both the WUR flag and all 709 official test IDs. In exploratory mode source/dev rows may share '
                      'a capture session with official test, but official test data are never loaded.',
        'target_policy': 'Individual source ingredient keeps its original measured mass; matched multiple original ingredients '
                         'are summed in their single mask; publisher equal-share labels are used only as region unions with the '
                         'original summed grams. These three types are also scored separately.',
        'baseline': 'Within-category session-balanced weighted median in training, with global session-balanced median only for '
                    'unseen categories. Geometry and texture models leave the same baseline for categories with fewer than two '
                    'training sessions. Shrunk linear prediction of log grams divided by same-category training median; '
                    'fixed correction span [1/4, 4]. Pixel geometry and appearance are centered by category.',
        'fit': 'Session-balanced ridge with equal total weight for each training capture session. Use five folds formed by '
               'sorting training sessions on fixed SHA-256 and allocating round-robin. Select penalty per visual arm by '
               'session-balanced out-of-fold MAE, breaking ties toward stronger penalty. Train final models on all training sessions.',
        'metrics': 'Compare item MAE and mean of capture-session MAEs on the exact same targets. Paired percentile intervals '
                   'resample development sessions and retain all their targets. Also report same-category support and target types.',
        'cv_folds': CV_FOLDS, 'pca_dimensions': PCA_SIZE, 'penalties': list(PENALTIES), 'seed': SEED, 'bootstrap_reps': BOOTSTRAP,
        'files': {str(p.relative_to(ROOT)): digest(p) for p in paths},
    })


def frozen(output):
    protocol = read(output / 'protocol.json')
    if any(digest(ROOT / p) != h for p, h in protocol['files'].items()):
        raise ValueError('Frozen input or script changed')
    return protocol


def load_rows(role, cohort):
    ids, sessions, test_sessions = source_sessions()
    file = SOURCE / f'{role}.jsonl'
    expected_phase = 'val' if role == 'development' else 'train'
    rows, exclusions, unique_mask, unique_parts = [], Counter(), set(), set()
    with file.open() as stream:
        for line in stream:
            row = json.loads(line)
            p, k = row['dish_id'], row['target_kind']
            if row['split'] != expected_phase or row['official_split'] != 'train' or p not in ids['train']:
                raise ValueError('Official test source is outside the scope of this script')
            session = sessions[p]
            if cohort == 'strict' and row['capture_session_also_in_official_test']:
                exclusions['WUR_selected_official_test_session'] += 1
                continue
            if cohort == 'strict' and session in test_sessions:
                exclusions['additional_complete_official_RGB_test_session'] += 1
                continue
            masks = {(p, n) for n in row['mask_labels']}
            source = {(p, x['source_ingredient_row']) for x in row['source_components']}
            single = k == KINDS[0] and len(masks) == 1 and len(source) == 1
            combined = k == KINDS[1] and len(masks) == 1 and len(source) > 1
            union = k == KINDS[2] and len(masks) > 1 and len(source) > 0
            if (not (single or combined or union) or masks & unique_mask or source & unique_parts or
                    len(masks) != len(row['mask_labels']) or len(source) != len(row['source_components']) or
                    row['mask_pixels'] <= 0 or not math.isfinite(row['grams']) or row['grams'] <= 0 or
                    not math.isclose(sum(x['grams'] for x in row['source_components']), row['grams'], rel_tol=1e-8, abs_tol=1e-5)):
                raise ValueError('Dubious original weight, repeated supervision or target type')
            unique_mask.update(masks)
            unique_parts.update(source)
            identity = p + ':' + ','.join(map(str, sorted(row['mask_labels'])))
            rows.append(row | {'id': identity, 'model_session': session})
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate target ID')
    return rows, dict(exclusions)


def extract(rows, image_file, device):
    from transformers import Dinov2Model

    torch.set_num_threads(4)
    model = Dinov2Model.from_pretrained(MODEL, local_files_only=True).to(device).eval()
    items = defaultdict(list)
    for idx, r in enumerate(rows):
        items[r['dish_id']].append((idx, r))
    geometry = np.empty((len(rows), 3), dtype=np.float64)
    texture = np.empty((len(rows), model.config.hidden_size), dtype=np.float32)
    views, indices = [], []

    def embed():
        with torch.inference_mode():
            x = torch.stack(views).to(device)
            z = torch.nn.functional.normalize(model(pixel_values=x).last_hidden_state[:, 0], dim=1)
        texture[indices] = z.float().cpu().numpy()
        views.clear()
        indices.clear()

    for j, (dish, selected) in enumerate(items.items(), 1):
        row = selected[0][1]
        rgb_path, mask_path = ROOT / row['rgb_path'], ROOT / row['mask_path']
        if digest(rgb_path) != row['rgb_sha256'] or digest(mask_path) != row['mask_sha256']:
            raise ValueError(f'Original RGB or native region changed for {dish}')
        with Image.open(rgb_path) as r, Image.open(mask_path) as m:
            if r.size != m.size or m.mode != 'L':
                raise ValueError(f'Invalid original mask coordinates for {dish}')
            image, labels = r.convert('RGB'), np.array(m)
        width, height = image.size
        for idx, r in selected:
            if any(r[k] != row[k] for k in ('rgb_sha256', 'mask_sha256', 'rgb_path', 'mask_path')):
                raise ValueError('Tray target refers to another source RGB or geometry')
            mask = np.isin(labels, r['mask_labels'])
            area = int(mask.sum())
            if area != r['mask_pixels']:
                raise ValueError(f'Raw region pixel count changed: {r["id"]}')
            y, x = mask.nonzero()
            l, t, right, bottom = int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1
            w, h = right-l, bottom-t
            geometry[idx] = np.log([area/(width*height), w/h, area/(w*h)])
            views.append(letterbox_tensor(masked_crop(image, mask, (l, t, right, bottom))))
            indices.append(idx)
            if len(views) == BATCH:
                embed()
        if j % 50 == 0 or j == len(items):
            print('Decoded RGBs', j, '/', len(items), flush=True)
    if views:
        embed()
    if not np.isfinite(texture).all() or not np.isfinite(geometry).all() or not np.allclose(np.linalg.norm(texture, axis=1), 1., atol=1e-4):
        raise ValueError('Non-finite or degenerate masked features')
    with image_file.open('xb') as stream:
        np.savez_compressed(stream, ids=[r['id'] for r in rows], geometry=geometry, texture=texture)
    del model
    if device == 'mps':
        torch.mps.empty_cache()
    return geometry, texture


def features(rows, path, device):
    if not path.exists():
        return extract(rows, path, device)
    with np.load(path, allow_pickle=False) as data:
        if data['ids'].tolist() != [r['id'] for r in rows]:
            raise ValueError('Cached feature rows do not match admitted targets')
        return data['geometry'], data['texture']


def weighted(group):
    counts = Counter(group.tolist())
    w = np.array([1/counts[g] for g in group])
    return w / w.sum()


def weighted_median(values, weights):
    order = np.argsort(values, kind='stable')
    mass = np.cumsum(weights[order])
    pos = int(np.searchsorted(mass, .5))
    if pos + 1 < len(values) and math.isclose(float(mass[pos]), .5, abs_tol=1e-12):
        return float((values[order[pos]] + values[order[pos+1]]) / 2)
    return float(values[order[pos]])


def arrays(rows):
    return (np.array([r['coarse_category'] for r in rows]), np.array([r['model_session'] for r in rows]),
            np.array([r['grams'] for r in rows]))


def describe(rows, excluded):
    return {'targets': len(rows), 'photos': len({r['dish_id'] for r in rows}), 'sessions': len({r['model_session'] for r in rows}),
            'categories': len({r['coarse_category'] for r in rows}), 'target_kinds': dict(Counter(r['target_kind'] for r in rows)),
            'excluded_from_official_train_index': excluded}


def centers(label, group, grams, geometry, texture):
    result = {'global_g': weighted_median(grams, weighted(group)), 'category': {}}
    for category in sorted(set(label)):
        m = label == category
        w = weighted(group[m])
        result['category'][category] = {'g': weighted_median(grams[m], w), 'sessions': len(set(group[m])),
             'geometry': np.average(geometry[m], axis=0, weights=w), 'texture': np.average(texture[m], axis=0, weights=w)}
    return result


def recenter(label, geometry, texture, ref):
    g = np.array([ref['category'].get(c, {}).get('g', ref['global_g']) for c in label])
    use = np.array([ref['category'].get(c, {}).get('sessions', 0) >= 2 for c in label])
    delta_g = geometry[use] - np.stack([ref['category'][c]['geometry'] for c in label[use]]) if use.any() else geometry[use]
    delta_t = texture[use] - np.stack([ref['category'][c]['texture'] for c in label[use]]) if use.any() else texture[use]
    return g, use, delta_g, delta_t


def inputs(geo, tex, options):
    norm_g = (geo-options['geometry_center']) / options['geometry_scale']
    norm_t = ((tex-options['texture_center']) @ options['pca']) / options['pca_scale']
    return np.column_stack((norm_g, norm_t))


def fit_visual(label, group, grams, geo, tex):
    ref = centers(label, group, grams, geo, tex)
    prior, use, g, t = recenter(label, geo, tex, ref)
    w = weighted(group[use])
    gm, tm = np.average(g, axis=0, weights=w), np.average(t, axis=0, weights=w)
    gvar = ((g-gm)**2).T @ w
    tw = (t-tm) * np.sqrt(w)[:, None]
    eig, vectors = eigh(tw.T @ tw, subset_by_index=(t.shape[1]-PCA_SIZE, t.shape[1]-1), check_finite=True)
    opts = {'geometry_center': gm, 'geometry_scale': np.sqrt(np.maximum(gvar, 1e-12)), 'texture_center': tm,
            'pca': vectors[:, ::-1], 'pca_scale': np.sqrt(np.maximum(eig[::-1], 1e-12))}
    x = inputs(g, t, opts)
    y = np.log(grams[use] / prior[use])
    intercept = float(y @ w)
    betas = {}
    for name, size in ARMS.items():
        design = x[:, :size]
        xtwx = (design.T * w) @ design
        rhs = (design.T * w) @ (y-intercept)
        betas[name] = {str(p): np.linalg.solve(xtwx+p*np.eye(size), rhs) for p in PENALTIES}
    return ref, opts, intercept, betas


def predict(label, geo, tex, model, selections):
    ref, opts, intercept, betas = model
    prior, use, g, t = recenter(label, geo, tex, ref)
    x = inputs(g, t, opts)
    out = {'median': prior}
    for name, p in selections.items():
        coeff = betas[name][str(p)]
        arm = prior.copy()
        arm[use] = prior[use] * np.exp(np.clip(intercept+x[:, :len(coeff)] @ coeff, -math.log(4), math.log(4)))
        out[name] = arm
    return out


def metrics(truth, groups, predicted):
    return {name: {'item_mae_g': float(err.mean()), 'session_equal_mae_g': float(err @ weighted(groups))}
            for name, estimates in predicted.items() for err in (np.abs(truth-estimates),)}


def selection(rows, geo, tex):
    label, group, grams = arrays(rows)
    unique = sorted(set(group), key=lambda g: sha256(f'{SEED}/{g}'.encode()).digest())
    if len(unique) < CV_FOLDS:
        raise ValueError('Fewer training sessions than folds')
    fold = {g: i % CV_FOLDS for i, g in enumerate(unique)}
    oof = {(arm, p): np.full(len(rows), np.nan) for arm in ARMS for p in PENALTIES}
    baseline = np.full(len(rows), np.nan)
    for i in range(CV_FOLDS):
        val = np.array([fold[g] == i for g in group])
        train = ~val
        model = fit_visual(label[train], group[train], grams[train], geo[train], tex[train])
        for p in PENALTIES:
            pred = predict(label[val], geo[val], tex[val], model, dict.fromkeys(ARMS, p))
            baseline[val] = pred['median']
            for a in ARMS:
                oof[a, p][val] = pred[a]
    if not np.isfinite(baseline).all() or any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Incomplete training-only grouped cross-validation')
    trials = metrics(grams, group, {f'{a}/{p}': z for (a,p), z in oof.items()})
    best = {a: min(PENALTIES, key=lambda p: (trials[f'{a}/{p}']['session_equal_mae_g'], -p)) for a in ARMS}
    cv = metrics(grams, group, {'median': baseline} | {a: oof[a,p] for a,p in best.items()})
    return best, trials, cv, fold


def serialize(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: serialize(v) for k,v in obj.items()}
    return obj


def fit(output):
    plan = frozen(output)
    if (output / 'model.json').exists() or (output / 'fit.json').exists():
        raise FileExistsError('Training result already frozen')
    rows, excl = load_rows('train', plan['cohort'])
    print('Training rows:', describe(rows, excl), flush=True)
    path = output / 'train_features.npz'
    g, t = features(rows, path, plan['device'])
    selected, grid, oof, fold = selection(rows, g, t)
    model = fit_visual(*arrays(rows), g, t)
    ref, opts, intercept, betas = model
    chosen = {a: {str(p): betas[a][str(p)]} for a, p in selected.items()}
    model_path = output / 'model.json'
    write(model_path, {'ref': serialize(ref), 'features': serialize(opts), 'intercept': intercept,
                       'weights': serialize(chosen), 'selected_penalty': selected})
    training = describe(rows, excl)
    write(output / 'fit.json', {'training': training, 'penalties': selected, 'group_folds': fold, 'cv_trials': grid,
                               'cv_selected_metrics': oof, 'train_feature_sha256': digest(path), 'model_sha256': digest(model_path),
                               'protocol_sha256': digest(output / 'protocol.json')})
    print('Training-only chosen penalties and out-of-fold metrics:', selected, oof, flush=True)


def paired(truth, group, predictions):
    groups = [group == key for key in sorted(set(group))]
    n = np.array([m.sum() for m in groups])
    if len(groups) < 2:
        return {}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(groups), size=(BOOTSTRAP, len(groups)))
    output = {}
    comparisons = [(a, 'median') for a in ARMS] + [('geometry', 'area'), ('geometry_texture', 'geometry')]
    for a, b in comparisons:
        difference = np.abs(truth-predictions[a]) - np.abs(truth-predictions[b])
        per_group = np.array([difference[m].sum() for m in groups])
        means = per_group/n
        item = per_group[draws].sum(axis=1) / n[draws].sum(axis=1)
        sessions = means[draws].mean(axis=1)
        output[f'{a}_minus_{b}'] = {'item_mae_delta_g': float(difference.mean()), 'item_ci95_g': np.quantile(item,[.025,.975]).tolist(),
                                     'session_equal_mae_delta_g': float(means.mean()), 'session_equal_ci95_g': np.quantile(sessions,[.025,.975]).tolist()}
    return output


def evaluate(output):
    plan = frozen(output)
    fit_info, model_data = read(output/'fit.json'), read(output/'model.json')
    if fit_info['model_sha256'] != digest(output/'model.json') or fit_info['protocol_sha256'] != digest(output/'protocol.json'):
        raise ValueError('Model or experiment changed before development')
    train, _ = load_rows('train', plan['cohort'])
    rows, excl = load_rows('development', plan['cohort'])
    for field in ('dish_id', 'model_session', 'capture_session', 'rgb_sha256'):
        if {r[field] for r in train} & {r[field] for r in rows}:
            raise ValueError(f'Train–development source overlap by {field}')
    print('Development rows:', describe(rows, excl), flush=True)
    path = output / 'development_features.npz'
    g, t = features(rows, path, plan['device'])
    ref = model_data['ref']
    opts = {k: np.array(v) for k,v in model_data['features'].items()}
    betas = {a: {p: np.array(z) for p,z in values.items()} for a, values in model_data['weights'].items()}
    label, group, truth = arrays(rows)
    estimate = predict(label, g, t, (ref, opts, model_data['intercept'], betas), model_data['selected_penalty'])
    supported = np.array([ref['category'].get(c, {}).get('sessions', 0) >= 2 for c in label])
    target_kinds = np.array([r['target_kind'] for r in rows])
    cohorts = {'all': np.ones(len(rows), dtype=bool), 'same_class_at_least_two_training_sessions': supported,
               **{kind: target_kinds == kind for kind in KINDS}, 'any_original_combined_target': target_kinds != KINDS[0]}
    results = {name: {'targets': int(m.sum()), 'sessions': len(set(group[m])), 'photos': len({r['dish_id'] for r, keep in zip(rows, m) if keep}),
                      'metrics': metrics(truth[m], group[m], {a: z[m] for a,z in estimate.items()}),
                      'paired_capture_ci': paired(truth[m], group[m], {a: z[m] for a,z in estimate.items()})}
               for name,m in cohorts.items() if m.any()}
    fields = ('id', 'dish_id', 'capture_session', 'model_session', 'target_kind', 'grams', 'coarse_category', 'mask_labels',
              'source_components', 'source_csv', 'source_csv_row')
    detail = [{k: r[k] for k in fields} | {'prediction_g': {a: float(z[i]) for a,z in estimate.items()},
               'training_category_sessions': ref['category'].get(r['coarse_category'], {}).get('sessions', 0)} for i,r in enumerate(rows)]
    prediction = output / 'development_predictions.json'
    write(prediction, detail)
    write(output/'result.json', {'scope': plan['cohort'], 'training': fit_info['training'], 'development': describe(rows, excl),
        'exposure': {'development_unseen_category_targets': sum(c not in ref['category'] for c in label),
                     'development_single_training_session_targets': sum(ref['category'].get(c, {}).get('sessions') == 1 for c in label),
                     'test_images_or_weights_read': False, 'official_RGB_test_id_metadata_only': True},
        'groups': results, 'penalties': fit_info['penalties'], 'fit_sha256': digest(output/'fit.json'),
        'development_feature_sha256': digest(path), 'predictions_sha256': digest(prediction)})
    print('Development metrics:', results['all']['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'fit', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--cohort', choices=('strict', 'exploratory'), default='strict')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze(args.output, args.cohort, args.device)
    else:
        {'fit': fit, 'evaluate': evaluate}[args.stage](args.output)
