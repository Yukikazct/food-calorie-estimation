"""Independently recount saved predictions with integer/Fraction arithmetic."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--config', default='configs/default.json')
    parser.add_argument('--runs-template', default='runs/food10_seed{seed}')
    parser.add_argument('--plan', default='runs/food10_repeats/fixed_plan.json')
    parser.add_argument('--deployment', default='models/food10/best.pt')
    parser.add_argument('--output', default='reports/food10/verification.json')
    args = parser.parse_args()
    os.chdir(ROOT)
    config = read(args.config)
    classes = config['classes']
    index = {name: i for i, name in enumerate(classes)}
    manifest = Path(config['data']['manifest'])
    data = rows(manifest)
    expected = {split: {r['sample_id']: r for r in data if r['split'] == split} for split in ['train', 'val', 'test']}
    hashes = {}
    for row in data:
        assert hashes.setdefault(row['sha256'], row['split']) == row['split'], 'Cross-split duplicate hash'
        assert sha(manifest.parent / row['image_path']) == row['sha256'], 'Source image changed'
        assert row['source_split'] == ('test' if row['split'] == 'test' else 'train')
    checks = []
    for seed in args.seeds:
        suite = Path(args.runs_template.format(seed=seed))
        assert read(suite / 'status.json')['state'] == 'completed', f'Seed {seed} not complete'
        protocol = read(suite / 'suite_protocol.json')
        assert protocol['manifest_sha256'] == sha(manifest)
        val_scores, conditions = {}, [c[0] for c in protocol['conditions']]
        for condition in conditions:
            run = suite / condition
            training_protocol = read(run / 'protocol.json')
            assert training_protocol['training_settings']['seed'] == seed
            assert training_protocol['config']['data']['seed'] == 42
            assert training_protocol['pretrained_sha256'] == sha(config['model']['pretrained_weights'])
            for name, digest in training_protocol['implementation_sha256'].items():
                assert sha(Path('foodcal') / name) == digest
            for split, directory in [('val', run), ('test', suite / (condition + '_test'))]:
                predictions = rows(directory / 'predictions.csv')
                assert len(predictions) == len(expected[split])
                assert len({r['sample_id'] for r in predictions}) == len(predictions)
                assert {r['sample_id'] for r in predictions} == set(expected[split])
                matrix = [[0] * len(classes) for _ in classes]
                for row in predictions:
                    assert row['reference'] == expected[split][row['sample_id']]['class_name']
                    probabilities = [float(row['p_' + name]) for name in classes]
                    assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                    assert abs(sum(probabilities) - 1) < 1e-5
                    assert classes[max(range(len(classes)), key=lambda i: probabilities[i])] == row['prediction']
                    assert abs(float(row['confidence']) - max(probabilities)) < 1e-12
                    matrix[index[row['reference']]][index[row['prediction']]] += 1
                support = [sum(row) for row in matrix]
                predicted = [sum(row[i] for row in matrix) for i in range(len(classes))]
                accuracy = float(Fraction(sum(matrix[i][i] for i in range(len(classes))), len(predictions)))
                macro_f1 = float(sum((Fraction(2 * matrix[i][i], support[i] + predicted[i])
                                     if support[i] + predicted[i] else Fraction(0)
                                     for i in range(len(classes))), Fraction(0)) / len(classes))
                recalls = [float(Fraction(matrix[i][i], support[i])) for i in range(len(classes))]
                metrics = read(directory / 'metrics.json')
                assert metrics['class_names'] == classes and metrics['split'] == split
                assert metrics['sample_count'] == len(predictions) and metrics['support'] == support
                assert metrics['confusion_matrix'] == matrix
                assert abs(metrics['accuracy'] - accuracy) < 1e-12
                assert abs(metrics['macro_f1'] - macro_f1) < 1e-12
                assert all(abs(a - b) < 1e-12 for a, b in zip(recalls, metrics['per_class_recall']))
                if split == 'val':
                    val_scores[condition] = macro_f1
                    summary = read(run / 'summary.json')
                    assert abs(summary['macro_f1'] - macro_f1) < 1e-12
                else:
                    assert metrics['checkpoint_sha256'] == sha(run / 'checkpoint.pt')
                    assert metrics['manifest_sha256'] == sha(manifest)
                    for name, digest in read(directory / 'completion.json').items():
                        assert sha(directory / name) == digest
                checks.append({'seed': seed, 'condition': condition, 'split': split,
                               'samples': len(predictions), 'accuracy': accuracy, 'macro_f1': macro_f1,
                               'predictions_sha256': sha(directory / 'predictions.csv')})
        selection = read(suite / 'selection.json')
        assert selection['condition'] == max(conditions, key=lambda c: val_scores[c])
        assert selection['test_used_for_selection'] is False
        assert selection['checkpoint_sha256'] == sha(suite / selection['condition'] / 'checkpoint.pt')
    plan = Path(args.plan)
    if plan.exists():
        plan_data = read(plan)
        preserved = plan_data.get('preserved_artifacts_sha256') or plan_data.get('deployment', {}).get('preserved', {})
        for name, digest in preserved.items():
            assert sha(name) == digest, f'Fixed artifact changed: {name}'
    result = {'passed': True, 'seeds': args.seeds, 'verified_prediction_files': len(checks),
              'verified_prediction_rows': sum(row['samples'] for row in checks),
              'source_images_verified': len(data), 'counts': dict(Counter(row['split'] for row in data)),
              'manifest_sha256': sha(manifest), 'deployment_sha256': sha(args.deployment),
              'config': str(Path(args.config)), 'runs_template': args.runs_template, 'plan': str(Path(args.plan)),
              'method': 'Independent Python integer confusion counts and Fraction arithmetic, without project metric functions',
              'scope': 'Saved prediction/source/protocol consistency, not inference replay or cross-domain validation',
              'checks': checks, 'verifier_sha256': sha(__file__)}
    destination = Path(args.output); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'checks'}, indent=2))


if __name__ == '__main__':
    main()