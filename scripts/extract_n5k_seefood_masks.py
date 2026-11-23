"""Extract original SeeFood class IDs for the Nutrition5k official-training cohort."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.core.protobuf.saved_model_pb2 import SavedModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/nutrition5k_rgbd_v1/volume_audit'
SOURCE = ROOT / 'data/raw/nutrition5k_rgbd_v1/official_seefood_v1'
COHORT = OUT.parent / 'cohort.json'
MODEL_HASH = 'e3c23c800d35e403698c7b0396ebac12c8ddf5535c511393103652ebb89e51d1'
LABELMAP_HASH = '134c1149cd51975915ce1b87742047b64a55ef8aaf91fbe160af889c0f79906d'
NORMALIZATION = (
    'RGB in [0,1], as graph multiplies inputs by 255; 513px square then back to source coordinates. '
    'Semantic argmax saved as original integer class IDs. Apply producer label map downstream.'
)


def extract(output_dir):
    model_bytes = (SOURCE / 'saved_model.pb').read_bytes()
    if sha256(model_bytes).hexdigest() != MODEL_HASH:
        raise ValueError('SeeFood model digest mismatch')
    if sha256((SOURCE / 'labelmap.csv').read_bytes()).hexdigest() != LABELMAP_HASH:
        raise ValueError('SeeFood class map digest mismatch')

    specs = json.loads(COHORT.read_text())['rows']
    assert len({row['group_id'] for row in specs}) == len(specs)
    assert all(row['official_split'] == 'train' and row['split'] in ('train', 'val') for row in specs)
    directory = output_dir / 'masks'
    directory.mkdir(exist_ok=True, parents=True)
    manifest = output_dir / 'model.json'
    old = json.loads(manifest.read_text()) if manifest.exists() else {}
    if old and old['model_sha256'] != MODEL_HASH:
        raise ValueError('Existing masks were generated from a different model')
    old_rows = {row['id']: row for row in old.get('rows', [])}

    model = SavedModel()
    model.ParseFromString(model_bytes)
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(model.meta_graphs[0].graph_def, name='')
    inputs = graph.get_tensor_by_name('hub_input/images:0')
    outputs = graph.get_tensor_by_name('SemanticPredictions:0')
    config = tf.compat.v1.ConfigProto(inter_op_parallelism_threads=2, intra_op_parallelism_threads=4)
    records = []
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        for row in specs:
            name = row['dish_id']
            image_file = ROOT / row['rgb_path']
            if sha256(image_file.read_bytes()).hexdigest() != row['rgb_sha256']:
                raise ValueError(f'RGB digest mismatch for {name}')
            mask_file = directory / (name + '.png')
            cached = old_rows.get(name)
            if mask_file.exists() and cached:
                if cached['rgb_sha256'] != row['rgb_sha256'] or sha256(mask_file.read_bytes()).hexdigest() != cached['mask_sha256']:
                    raise ValueError(f'Mask provenance mismatch for {name}')
                records.append(cached)
                continue
            with Image.open(image_file) as source:
                size = source.size
                resized = source.convert('RGB').resize((513, 513), Image.Resampling.BILINEAR)
                image = np.asarray(resized, dtype=np.float32) / 255.
            pred = session.run(outputs, {inputs: image[None]})[0].astype(np.uint8)
            mask = Image.fromarray(pred).resize(size, Image.Resampling.NEAREST)
            temporary = mask_file.with_suffix('.part')
            mask.save(temporary, format='PNG')
            if cached and sha256(temporary.read_bytes()).hexdigest() != cached['mask_sha256']:
                temporary.unlink()
                raise ValueError(f'Regenerated mask differs from the frozen manifest for {name}')
            temporary.replace(mask_file)
            records.append({'id': name, 'rgb_sha256': row['rgb_sha256'], 'mask_sha256': sha256(mask_file.read_bytes()).hexdigest()})
    meta = {
        'official_hub': 'https://tfhub.dev/google/seefood/segmenter/mobile_food_segmenter_V1/1',
        'model_sha256': MODEL_HASH,
        'tf_version': old.get('tf_version', tf.__version__),
        'normalization': NORMALIZATION,
        'rows': records,
        'card_url': 'https://www.kaggle.com/models/google/mobile-food-segmenter-v1',
        'labelmap_url': 'https://www.gstatic.com/aihub/tfhub/labelmaps/seefood_mobile_food_segmenter_V1_labelmap.csv',
    }
    if old != meta:
        temporary = manifest.with_suffix('.part')
        temporary.write_text(json.dumps(meta, indent=2) + '\n')
        temporary.replace(manifest)
    print(f'Verified {len(records)} food class masks in {directory}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT, help='Directory for masks and their digest manifest')
    extract(parser.parse_args().output)
