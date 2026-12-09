"""Train a frozen DINOv2-Base linear classifier on the official VIREO Food-172 splits."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.chinese import ChineseFoodClassifier, LABELS, WEIGHTS_SHA256
from foodcal.context_mass import letterbox_tensor
from foodcal.metrics import classification_metrics
from foodcal.runtime import file_sha256


ENCODER = ROOT / 'models/dinov2-base'
ENCODER_HASH = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
N_CLASSES = 172
SPLITS = {'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}
SEED = 1209172
CHUNK = 512


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path, data):
    scratch = path.with_suffix('.json.part')
    scratch.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    scratch.replace(path)


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def select_rows(splits, limits, val_from_train=0.0):
    if any(limit < 0 for limit in limits) or not 0 <= val_from_train < 1:
        raise ValueError('Expected nonnegative caps and validation fraction in [0, 1)')
    groups, paths = {}, set()
    for role, filename in SPLITS.items():
        by_class = defaultdict(list)
        inferred = []
        for line in (splits / filename).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            key = PurePosixPath(line.strip().lstrip('/'))
            if len(key.parts) != 2 or not key.parts[0].isdigit() or key.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                raise ValueError(f'Expected a class-number/image path in {filename}: {line}')
            cid = int(key.parts[0]) - 1
            if key in paths or not 0 <= cid < N_CLASSES:
                raise ValueError(f'Duplicate path or invalid class in official lists: {key}')
            paths.add(key)
            inferred.append(cid)
            by_class[cid].append(str(key))
        split_labels = splits / f'{role}_lbls_d.txt'
        if split_labels.exists():
            declared = [int(s) for s in split_labels.read_text(encoding='utf-8-sig').splitlines()]
            if inferred != declared:
                raise ValueError(f'{filename} and {split_labels.name} disagree')
        if set(by_class) != set(range(N_CLASSES)):
            raise ValueError(f'{filename} does not cover all {N_CLASSES} dishes')
        groups[role] = by_class
    if val_from_train:
        # Some research archives contain the train and test photos only. Do not add official validation paths.
        for cid, keys in groups['train'].items():
            ordered = sorted(keys, key=lambda key: fingerprint([SEED, 'internal-validation', key]))
            n = max(1, round(val_from_train * len(ordered)))
            groups['val'][cid] = ordered[:n]
            groups['train'][cid] = ordered[n:]
    rows = {role: [] for role in SPLITS}
    for (role, by_class), limit in zip(groups.items(), limits, strict=True):
        for cid, keys in sorted(by_class.items()):
            ordered = sorted(keys, key=lambda key: fingerprint([SEED, role, key]))
            rows[role].extend((key, cid) for key in (ordered[:limit] if limit else ordered))
    return rows


def image_hashes(path):
    rgb = read_rgb(path)
    pixels = hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode())
    pixels.update(rgb.tobytes())
    thumb = np.asarray(rgb.resize((16, 16), Image.Resampling.LANCZOS)).copy()
    gray = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
    return file_sha256(path), pixels.hexdigest(), dhash, thumb


def prepare(splits, images, limits, workers, val_from_train):
    candidates = select_rows(splits, limits, val_from_train)
    records, parents, seen, buckets, views = [], [], {}, defaultdict(list), []

    def representative(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    # Test first, then validation, then training. A component's smallest index has the highest priority.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for role in ('test', 'val', 'train'):
            for offset in range(0, len(candidates[role]), CHUNK):
                chunk = candidates[role][offset:offset + CHUNK]
                hashes = pool.map(image_hashes, [images / key for key, _ in chunk])
                for (key, cid), (digest, pixels, dhash, thumb) in zip(chunk, hashes, strict=True):
                    index = len(records)
                    records.append((role, key, cid, digest))
                    parents.append(index)
                    # Up to three flipped bits leave at least one of four 16-bit segments unchanged.
                    parts = [(i, (dhash >> (16*i)) & 0xffff) for i in range(4)]
                    hits = set().union(*(buckets[part] for part in parts))
                    thumb = thumb.astype(np.int16)
                    matches = [j for j in hits if (dhash ^ views[j][0]).bit_count() <= 3
                               and np.abs(thumb - views[j][1]).mean() <= 2.0]
                    if pixels in seen:
                        matches.append(seen[pixels])
                    roots = [representative(j) for j in matches] + [index]
                    first = min(roots)
                    for root in roots:
                        parents[root] = first
                    seen[pixels] = index
                    views.append((dhash, thumb))
                    for part in parts:
                        buckets[part].append(index)
            print(f'{role}: inspected {len(candidates[role])} photos', flush=True)
    labels = defaultdict(set)
    for i, (_, _, cid, _) in enumerate(records):
        labels[representative(i)].add(cid)
    rows, removed = {role: [] for role in SPLITS}, []
    for i, (role, key, cid, digest) in enumerate(records):
        group = representative(i)
        conflict = len(labels[group]) > 1
        if conflict or i != group:
            removed.append({'role': role, 'path': key, 'class_id': cid + 1, 'group_first': records[group][1],
                            'conflicting_labels': conflict})
        else:
            rows[role].append((key, cid, digest))
    for role in SPLITS:
        if {r[1] for r in rows[role]} != set(range(N_CLASSES)):
            raise ValueError(f'Empty class after duplicate removal in {role}')
    return rows, removed


@torch.inference_mode()
def extract(encoder, images, rows, role, out, batch, device, workers):
    fragments = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(rows), CHUNK):
            chunk = rows[offset:offset + CHUNK]
            file = out / f'{role}-{offset:06d}.safetensors'
            if not file.exists():
                parts = []
                for at in range(0, len(chunk), batch):
                    keys = [images / key for key, _, _ in chunk[at:at + batch]]
                    pixels = torch.stack(list(pool.map(lambda path: letterbox_tensor(read_rgb(path)), keys))).to(device)
                    with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'):
                        tokens = encoder(pixel_values=pixels).last_hidden_state
                    parts.append(F.normalize(tokens[:, 0].float(), dim=1).cpu().half())
                vectors = torch.cat(parts)
                if vectors.shape != (len(chunk), 768) or not torch.isfinite(vectors).all():
                    raise ValueError('Invalid DINOv2-Base CLS embedding')
                scratch = file.with_suffix('.part')
                save_file({'cls': vectors}, scratch)
                scratch.replace(file)
                print(f'{role} embeddings {offset + len(chunk)}/{len(rows)}', flush=True)
            fragments.append(load_file(file)['cls'])
    joined = torch.cat(fragments)
    if joined.shape != (len(rows), 768) or not torch.isfinite(joined).all():
        raise ValueError(f'Invalid cached features for {role}')
    return joined.float().to(device), torch.tensor([r[1] for r in rows], device=device)


def metrics(ranked, labels):
    if not len(labels):
        return {'n': 0, 'top1': None, 'top3': None}
    hits = np.asarray(ranked) == np.asarray(labels)[:, None]
    return {'n': len(labels), 'top1': float(hits[:, 0].mean()), 'top3': float(hits.any(1).mean())}


def fit(train, val, epochs, out):
    features, labels = train
    torch.manual_seed(SEED)
    head = nn.Linear(features.shape[1], N_CLASSES).to(features.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    generator = torch.Generator().manual_seed(SEED)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(labels), generator=generator).split(256):
            optimizer.zero_grad()
            idx = batch.to(features.device)
            F.cross_entropy(head(features[idx]), labels[idx]).backward()
            optimizer.step()
        with torch.inference_mode():
            top = head(val[0]).topk(3).indices.cpu().numpy()
            score = metrics(top, val[1].cpu().numpy())
        history.append({'epoch': epoch, **score})
        if score['top1'] > best:
            best = score['top1']
            scratch = out / 'head.safetensors.part'
            save_file({k: v.cpu().contiguous() for k, v in head.state_dict().items()}, scratch)
            scratch.replace(out / 'head.safetensors')
    head.load_state_dict(load_file(out / 'head.safetensors'))
    return head.eval(), history


def normalized(text):
    text = unicodedata.normalize('NFKC', text).lower()
    return ''.join(char for char in text if char.isalnum())


def class_names(path):
    names = path.read_text(encoding='utf-8-sig').splitlines()
    if len(names) != N_CLASSES or any(not line.strip() for line in names):
        raise ValueError(f'Expected one dish name per line in source class order ({N_CLASSES} lines)')
    return {cid: [name] for cid, name in enumerate(names)}


def paired_scores(images, rows, new_top, names, device, explicit_pairs):
    # Unambiguous source-name equivalence only. Neither classifier is restricted to the intersection.
    legacy_names = defaultdict(set)
    for i, variants in enumerate(LABELS):
        for name in variants:
            legacy_names[normalized(name)].add(i)
    pairs = {}
    for cid, variants in names.items():
        possible = set().union(*(legacy_names.get(normalized(name), set()) for name in variants))
        if len(possible) == 1:
            pairs[cid] = possible.pop()
    if explicit_pairs:
        with explicit_pairs.open(encoding='utf-8-sig', newline='') as source:
            for entry in csv.DictReader(source, delimiter='\t'):
                cid, legacy = int(entry['vireo_id']) - 1, int(entry['legacy_index'])
                if cid not in names or not 0 <= legacy < len(LABELS) or (cid in pairs and pairs[cid] != legacy):
                    raise ValueError('Ambiguous or out-of-range reviewed class mapping')
                pairs[cid] = legacy
    counts = Counter(pairs.values())
    pairs = {cid: legacy for cid, legacy in pairs.items() if counts[legacy] == 1}
    indices = [index for index, (_, cid, _) in enumerate(rows) if cid in pairs]
    sampled = []
    legacy_top = []
    classifier = ChineseFoodClassifier(ROOT / 'models/chinese-food-resnet50', device)
    for start in range(0, len(indices), 12):
        chunk = indices[start:start+12]
        predictions = classifier.predict([read_rgb(images / rows[i][0]) for i in chunk])
        for i, pred in zip(chunk, predictions, strict=True):
            top = [int(p['class_name'].rsplit('_', 1)[1]) for p in pred]
            legacy_top.append(top)
            sampled.append({'path': rows[i][0], 'vireo_truth': rows[i][1] + 1,
                            'legacy_truth_index': pairs[rows[i][1]], 'legacy_top3_indices': top,
                            'vireo_top3': (new_top[i] + 1).tolist()})
    truth = [rows[i][1] for i in indices]
    new_correct = [s['vireo_top3'][0] == s['vireo_truth'] for s in sampled]
    old_correct = [s['legacy_top3_indices'][0] == s['legacy_truth_index'] for s in sampled]
    paired_top1 = Counter(zip(new_correct, old_correct))
    return {'mapping': [{'vireo_id': cid + 1, 'vireo_names': names[cid], 'legacy_index': legacy,
                         'legacy_names': LABELS[legacy]} for cid, legacy in sorted(pairs.items())],
            'vireo': metrics(new_top[indices], truth), 'legacy': metrics(legacy_top, [pairs[cid] for cid in truth]),
            'top1_pairs': {'both_correct': paired_top1[True,True], 'both_wrong': paired_top1[False,False],
                           'only_vireo_correct': paired_top1[True,False], 'only_legacy_correct': paired_top1[False,True]},
            'legacy_model_sha256': WEIGHTS_SHA256}, sampled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, type=Path, help='Image root containing class directories 1 through 172')
    parser.add_argument('--splits', required=True, type=Path)
    parser.add_argument('--names', required=True, type=Path)
    parser.add_argument('--reviewed-pairs', type=Path)
    parser.add_argument('--val-from-train', type=float, default=0, metavar='FRACTION',
                        help='Hold out a deterministic class-stratified fraction of official train (default: use official validation)')
    parser.add_argument('--source', required=True, help='Photo archive/release, including any publisher-applied augmentation')
    parser.add_argument('--archive', action='append', type=Path, default=[], help='Record each source archive digest')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--per-class', nargs=3, type=int, default=(0, 0, 0), metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if min(args.batch_size, args.workers, args.epochs) < 1:
        parser.error('Positive batch size, worker count and epoch count are required')
    if any(not path.is_file() for path in args.archive):
        parser.error('All specified source archives must exist')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu only for an explicit CPU experiment')
    if file_sha256(ENCODER / 'model.safetensors') != ENCODER_HASH:
        raise ValueError('Unexpected DINOv2-Base weights')
    names = class_names(args.names)
    rows, removed = prepare(args.splits, args.images, args.per_class, args.workers, args.val_from_train)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    protocol = {'encoder': 'facebook/dinov2-base', 'encoder_sha256': ENCODER_HASH,
                'config_sha256': file_sha256(ENCODER / 'config.json'), 'code_sha256': file_sha256(Path(__file__)),
                'preprocessing_sha256': file_sha256(ROOT / 'foodcal/context_mass.py'),
                'seed': SEED, 'epochs': args.epochs, 'per_class_train_val_test': list(args.per_class),
                'optimizer': 'AdamW(lr=0.002, weight_decay=0.01), cross entropy, batch size 256',
                'selection': 'Highest validation top-1, earliest tied epoch. Frozen encoder; train head only.',
                'validation_from_official_train_fraction': args.val_from_train,
                'photo_source': args.source, 'source_archives': {path.name: file_sha256(path) for path in args.archive},
                'deduplication': 'Group identical oriented RGB or dHash Hamming <= 3 and 16x16 RGB mean absolute difference <= 2/255 by transitive closure. Drop all conflicting-label components. For others keep test, then validation, then train.',
                'names_sha256': file_sha256(args.names), 'reviewed_pairs_sha256': file_sha256(args.reviewed_pairs) if args.reviewed_pairs else None,
                'feature': '224px centered letterbox, ImageNet normalization; L2-normalized CLS',
                'split_sha256': {r: file_sha256(args.splits / n) for r, n in SPLITS.items()},
                'source_ready_sha256': file_sha256(args.images.parent / 'READY.json'),
                'input_cleaning_protocol_sha256': file_sha256(args.splits / 'protocol.json'),
                'selected_sha256': fingerprint(rows), 'counts': {r: len(v) for r, v in rows.items()},
                'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
                'feature_batch': args.batch_size, 'torch': str(torch.__version__)}
    spec = out / 'protocol.json'
    if spec.exists() and json.loads(spec.read_text(encoding='utf8')) != protocol:
        raise ValueError('Run configuration changed; select a new output directory')
    write_json(spec, protocol)
    write_json(out / 'selected_rows.json', rows)
    write_json(out / 'exact_duplicates.json', removed)
    write_json(out / 'classes.json', {str(cid + 1): vs for cid, vs in names.items()})
    feature_dir = out / 'features'
    feature_dir.mkdir(exist_ok=True)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)
    encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True, use_safetensors=True).to(args.device).eval()
    encoder.requires_grad_(False)
    def role_features(role):
        return extract(encoder, args.images, rows[role], role, feature_dir, args.batch_size, args.device, args.workers)
    train, val = role_features('train'), role_features('val')
    head, history = fit(train, val, args.epochs, out)
    del train, val
    write_json(out / 'validation.json', history)
    selected = max(history, key=lambda r: r['top1'])
    head_hash = file_sha256(out / 'head.safetensors')
    write_json(out / 'selection.json', {'epoch': selected['epoch'], 'val': selected, 'head_sha256': head_hash})
    test, y_test = role_features('test')
    del encoder
    with torch.inference_mode():
        ranked = head(test).topk(3).indices.cpu().numpy()
    truth = y_test.cpu().numpy()
    identifiers = [f'vireo_{i + 1:03d}' for i in range(N_CLASSES)]
    details = classification_metrics(truth, ranked[:, 0], identifiers)
    write_json(out / 'per_class_test.json', [{'vireo_id': i + 1, 'name': names[i][0], **details['per_class'][key]}
                                              for i, key in enumerate(identifiers)])
    report = {'counts': protocol['counts'], 'removed_duplicates': len(removed), 'n_classes': N_CLASSES,
              'encoder_frozen': True, 'device': protocol['device'], 'selected_epoch': selected,
              'test': {**metrics(ranked, truth), 'macro_f1': details['macro_f1']}, 'head_sha256': head_hash}
    paired, samples = paired_scores(args.images, rows['test'], ranked, names, args.device, args.reviewed_pairs)
    report['same_photos_in_both_vocabularies'] = paired
    report['baseline_scope'] = 'Frozen externally supervised ChineseFoodNet-labelled checkpoint. Its training photos cannot be independently checked for overlap with VIREO.'
    write_json(out / 'test_predictions.json', [{'path': path, 'truth': cid + 1, 'top3': (pred + 1).tolist()}
                                                for (path, cid, _), pred in zip(rows['test'], ranked, strict=True)])
    write_json(out / 'paired_predictions.json', samples)
    write_json(out / 'results.json', report)
    print(json.dumps({k: report[k] for k in ('counts', 'selected_epoch', 'test')}, ensure_ascii=False), flush=True)
    print('Same-photo test:', {k: paired[k] for k in ('vireo', 'legacy')}, flush=True)


if __name__ == '__main__':
    main()
