"""Export the original 418-image training gallery for known-dish local reference lookup."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT/'runs/named_rgb_grams_v1/dfood'
TRAIN_SHA = '91734869ac6b670b23420e8b2e46b5bc44059f8a9b93d3d694edb08bdb13c3df'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def export(path):
    spec=read(TRAIN/'protocol.json')
    assert spec['train_sha256']==digest(TRAIN/'train.json')==TRAIN_SHA
    selected=TRAIN/'fitting/selection.json'
    upstream=read(ROOT/'runs/dfood_photo_to_meal_v1/protocol.json')['sources_sha256']
    assert read(selected)['visual']=='nearest_9' and digest(selected)==upstream[str(selected.relative_to(ROOT))]
    receipts=read(TRAIN/'feature_receipt.json')
    assert receipts['protocol_sha256']==digest(TRAIN/'protocol.json')
    menu=ROOT/'data/processed/chinese_portions_v2/menu.json'
    assert spec['source_sha256'][str(menu.relative_to(ROOT))]==digest(menu)
    ids={r['name']:r['id'] for r in read(menu)}
    rows=read(TRAIN/'train.json')
    codes=sorted({ids[name] for r in rows for name in r['grams']})
    grams=np.zeros((len(rows),len(codes)),np.float32)
    columns={code:i for i,code in enumerate(codes)}
    vectors=[]
    for i,row in enumerate(rows):
        token=TRAIN/'tokens'/f"{row['photo']}.npz"
        assert digest(token)==receipts['sha256'][row['photo']]
        with np.load(token,allow_pickle=False) as record:
            assert str(record['source_sha256'])==row['image_sha256']
            vectors.append(record['tokens'][0].astype(np.float16))
        for name,g in row['grams'].items():
            assert np.isfinite(g) and g>0
            grams[i,columns[ids[name]]]=g
    assert len(rows)==418 and len({r['group'] for r in rows})==55
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False,suffix='.part') as tmp:
        tmp_path=Path(tmp.name)
    try:
        with tmp_path.open('wb') as fp:
            np.savez_compressed(fp,vectors=np.stack(vectors),grams=grams,codes=np.array(codes,dtype=np.int16),
                groups=np.array([r['group'] for r in rows]),photos=np.array([r['photo'] for r in rows]),
                source_train_sha256=TRAIN_SHA,feature_receipt_sha256=digest(TRAIN/'feature_receipt.json'),
                selection_sha256=digest(selected))
        generated=digest(tmp_path)
        if path.exists() and digest(path)!=generated:
            raise ValueError('Existing gallery differs from the fixed training-only export')
        os.replace(tmp_path,path)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f'{path}: {generated}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'models/named-portion-reference/gallery.npz')
    export(parser.parse_args().output)
