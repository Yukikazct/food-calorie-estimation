"""Profile the deployed food checkpoint on real validation images."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='models/food10/best.pt')
    parser.add_argument('--manifest', default='data/processed/food101_10/manifest.csv')
    parser.add_argument('--output', default='runs/food10_seed42/deployment_benchmark.json')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    os.chdir(ROOT)
    from PIL import Image
    import torch
    from torch import nn
    from foodcal.data import file_hash
    from foodcal.model import load_classifier, image_transform, resolve_device

    device = resolve_device(args.device)
    model, metadata = load_classifier(args.checkpoint, 'cpu')
    transform = image_transform(metadata['input_size'])
    manifest = Path(args.manifest)
    with manifest.open() as handle:
        validation = [row for row in csv.DictReader(handle) if row['split'] == 'val']
    rows = [row for name in metadata['class_names'] for row in
            [item for item in validation if item['class_name'] == name][:2]]
    if len(rows) < 2:
        raise ValueError('Need at least two real validation images for timing')
    tensors = []
    for row in rows:
        path = manifest.parent / row['image_path']
        if file_hash(path) != row['sha256']:
            raise ValueError('Image hash changed')
        with Image.open(path) as image:
            tensors.append(transform(image).unsqueeze(0))
    macs = [0]
    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            macs[0] += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        elif isinstance(module, nn.Linear):
            macs[0] += output.numel() * module.in_features
    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(tensors[0])
    for hook in hooks:
        hook.remove()
    model.to(device).eval()
    device_tensors = [tensor.to(device) for tensor in tensors]
    def sync():
        if device.type == 'mps': torch.mps.synchronize()
        elif device.type == 'cuda': torch.cuda.synchronize()
    forward, end_to_end = [], []
    with torch.inference_mode():
        for _ in range(5):
            model(device_tensors[0]); sync()
        for tensor in device_tensors:
            sync(); started = time.perf_counter()
            model(tensor); sync()
            forward.append((time.perf_counter() - started) * 1000)
        for row in rows:
            sync(); started = time.perf_counter()
            with Image.open(manifest.parent / row['image_path']) as image:
                tensor = transform(image).unsqueeze(0).to(device)
            scores = model(tensor).softmax(1).cpu()
            scores.topk(3)
            sync()
            end_to_end.append((time.perf_counter() - started) * 1000)
    def summary(values):
        return {'mean_ms': statistics.mean(values), 'median_ms': statistics.median(values),
                'min_ms': min(values), 'max_ms': max(values), 'samples': len(values)}
    result = {'checkpoint_sha256': file_hash(args.checkpoint), 'manifest_sha256': file_hash(manifest),
              'architecture': metadata['architecture'], 'input_shape': [1, 3, metadata['input_size'], metadata['input_size']],
              'total_parameters': sum(p.numel() for p in model.parameters()), 'conv_linear_macs': macs[0],
              'mac_scope': 'Conv2d and Linear only, one multiply-accumulate counts as one MAC; excludes bias/BN/activation/pooling/other elementwise operations',
              'device': str(device), 'cpu_threads': torch.get_num_threads(), 'warmup_iterations': 5,
              'timing_sample_ids': [row['sample_id'] for row in rows], 'timing_split': 'val',
              'pure_forward': summary(forward),
              'pure_forward_scope': 'Synchronized batch1 model forward on preloaded device tensors; excludes decode/transforms/transfer/softmax/HTTP',
              'image_to_top3': summary(end_to_end),
              'image_to_top3_scope': 'Warm filesystem image decode, preprocessing, host-device transfer, model, softmax and CPU top3; excludes HTTP/browser/cold loading',
              'scope': 'Timing and complexity of a trained checkpoint, not an accuracy evaluation; no browser FPS or peak-memory claim'}
    if device.type == 'mps':
        result.update(mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),
                      memory_scope='End-of-benchmark allocation snapshot, not peak memory')
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
