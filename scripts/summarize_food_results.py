"""Export completed controls, real curves and held-out results for the report."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONDITIONS = ['A_frozen', 'B_last_block', 'C_last_block_color']
LABELS = ['Frozen backbone', 'Last-block tuning', 'Tuning + color']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--output', default='reports/food10')
    args = parser.parse_args()
    os.chdir(ROOT)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    import numpy as np
    from foodcal.data import file_hash

    output = Path(args.output)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    rows, completed = [], []
    manifests = set()
    for seed in args.seeds:
        suite = Path(f'runs/food10_seed{seed}')
        status_path = suite / 'status.json'
        if not status_path.is_file() or json.loads(status_path.read_text())['state'] != 'completed':
            continue
        comparison = json.loads((suite / 'comparison.json').read_text())
        for result in comparison['results']:
            condition = result['condition']
            protocol = json.loads((suite / condition / 'protocol.json').read_text())
            assert protocol['training_settings']['seed'] == seed
            manifests.add(protocol['manifest_sha256'])
            metrics = suite / (condition + '_test') / 'metrics.json'
            rows.append({'seed': seed, **result, 'manifest_sha256': protocol['manifest_sha256'],
                         'checkpoint_sha256': file_hash(suite / condition / 'checkpoint.pt'),
                         'test_metrics_sha256': file_hash(metrics)})
        completed.append(seed)
    if not rows or len(manifests) != 1:
        raise ValueError('Need completed runs from one fixed data manifest')
    with (output / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    grouped = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row['condition'] == condition]
        grouped[condition] = {'seeds': [row['seed'] for row in selected]}
        for metric in ['validation_accuracy', 'validation_macro_f1', 'test_accuracy', 'test_macro_f1']:
            values = [row[metric] for row in selected]
            grouped[condition][metric] = {'mean': statistics.mean(values),
                                        'sample_std': statistics.stdev(values) if len(values) > 1 else None}
    report = {'completed_seeds': completed, 'manifest_sha256': next(iter(manifests)),
              'aggregation': 'Arithmetic mean and sample standard deviation across training seeds; fixed image split',
              'deployment': json.loads(Path('models/food10/best.json').read_text()),
              'groups': grouped, 'rows': rows,
              'scope': 'Food-101 selected 10-class official test; no claim of real cafeteria performance or measured calorie accuracy'}
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ['#496f59', '#537c9c', '#ae7b4d']
    for axis, metric, title in zip(axes, ['test_accuracy', 'test_macro_f1'], ['Test accuracy (%)', 'Test Macro-F1 (%)']):
        means = [grouped[c][metric]['mean'] * 100 for c in CONDITIONS]
        stds = [(grouped[c][metric]['sample_std'] or 0) * 100 for c in CONDITIONS]
        axis.bar(range(3), means, yerr=stds, color=colors, capsize=5)
        axis.set_xticks(range(3), LABELS, rotation=12, fontsize=9)
        axis.set_ylabel(title); axis.set_ylim(0, 100)
        for i, (mean, std) in enumerate(zip(means, stds)):
            axis.text(i, mean + std + 1, f'{mean:.2f}', ha='center', fontsize=9)
        axis.grid(axis='y', alpha=.2); axis.set_axisbelow(True)
    fig.suptitle(f'Fixed Food-101 split; {len(completed)} training seed(s); error bars = sample SD')
    fig.tight_layout(); fig.savefig(figures / 'controls.png', dpi=180); plt.close(fig)

    deployed = json.loads(Path('models/food10/best.json').read_text())
    deployment_suite = Path(deployed['suite'])
    metrics = json.loads((deployment_suite / (deployed['condition'] + '_test') / 'metrics.json').read_text())
    names = [name.replace('_', '\n') for name in metrics['class_names']]
    matrix = np.asarray(metrics['confusion_matrix'])
    fig, axis = plt.subplots(figsize=(10, 9))
    picture = axis.imshow(matrix, cmap='Blues', vmin=0, vmax=max(metrics['support']))
    fig.colorbar(picture, ax=axis, label='Images')
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=7,
                      color='white' if matrix[i, j] > 125 else '#1f3346')
    axis.set_xlabel('Predicted class'); axis.set_ylabel('Reference class')
    axis.set_title('Deployed model: held-out Food-101 test (250 images/class)')
    fig.tight_layout(); fig.savefig(figures / 'deployed_confusion.png', dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for axis, condition, label in zip(axes, CONDITIONS, LABELS):
        with (Path('runs/food10_seed42') / condition / 'history.csv').open() as handle:
            history = list(csv.DictReader(handle))
        epoch = [int(row['epoch']) for row in history]
        for metric in ['train_accuracy', 'val_accuracy', 'val_macro_f1']:
            axis.plot(epoch, [float(row[metric]) for row in history], label=metric)
        axis.set_title(label); axis.set_xlabel('Epoch'); axis.set_ylim(0, 1)
        axis.grid(alpha=.2); axis.legend(fontsize=7)
    fig.suptitle('Seed42 development curves; no test metric used for early stopping')
    fig.tight_layout(); fig.savefig(figures / 'seed42_curves.png', dpi=180); plt.close(fig)

    # Examples include successes and high-confidence failures; not a new metric.
    from PIL import Image, ImageOps
    with (deployment_suite / (deployed['condition'] + '_test') / 'predictions.csv').open() as handle:
        predictions = list(csv.DictReader(handle))
    correct = sorted((r for r in predictions if r['reference'] == r['prediction']), key=lambda r: r['sample_id'])[:4]
    errors = sorted((r for r in predictions if r['reference'] != r['prediction']),
                    key=lambda r: (-float(r['confidence']), r['sample_id']))[:4]
    manifest = Path('data/processed/food101_10/manifest.csv')
    with manifest.open() as handle:
        sources = {r['sample_id']: r for r in csv.DictReader(handle)}
    examples = correct + errors
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.5))
    for axis, item in zip(axes.flat, examples):
        row = sources[item['sample_id']]
        with Image.open(manifest.parent / row['image_path']) as original:
            axis.imshow(ImageOps.pad(ImageOps.exif_transpose(original).convert('RGB'), (320, 240), color='white'))
        axis.set_title(f"{item['sample_id']}\nTrue: {item['reference']}\nPred: {item['prediction']} ({float(item['confidence']):.1%})", fontsize=8)
        axis.axis('off')
    fig.suptitle('First 4 correct by ID; 4 highest-confidence mistakes (held-out test)')
    fig.tight_layout(rect=(0, 0, 1, .93), h_pad=4)
    local = Path('reports/build'); local.mkdir(parents=True, exist_ok=True)
    fig.savefig(local / 'food10_prediction_examples.png', dpi=150); plt.close(fig)
    (output / 'example_selection.json').write_text(json.dumps({
        'policy': 'First 4 correct sample IDs, then 4 highest-confidence mistakes, tie break by sample ID',
        'examples': examples, 'image_figure': 'reports/build/food10_prediction_examples.png',
        'scope': 'Diagnostic examples selected after frozen-model test evaluation; not a new accuracy estimate'
    }, indent=2) + '\n')

    benchmark = deployment_suite / 'deployment_benchmark.json'
    if benchmark.is_file():
        shutil.copyfile(benchmark, output / 'deployment_benchmark.json')
    print(json.dumps({'completed_seeds': completed, 'rows': len(rows), 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()
