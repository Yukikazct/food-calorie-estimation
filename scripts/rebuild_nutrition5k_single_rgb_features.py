"""Rebuild Nutrition5k features with independently verified per-image 2x2 patch means."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from foodcal.dino_patch_features import encode_single_rgb_batch
from prepare_named_rgb_mass import DINO, ROOT, digest, read, rgb, write_new
from study_nutrition5k_named_mass_share import OUT as HISTORY, SRC

OUT = ROOT / "runs/nutrition5k_named_mass_single_rgb_v2"


def stamp():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def rebuild(device):
    from transformers import AutoModel
    spec = read(OUT / "protocol.json")
    assert digest(Path(__file__)) == spec["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))]
    inputs = read(SRC / "train.json"), read(SRC / "query.json")["photos"]
    encoder = AutoModel.from_pretrained(DINO, local_files_only=True).to(device).eval()
    checks = {}
    for role, records in zip(("train", "query"), inputs, strict=True):
        features = []
        batch_independence = []
        for start in range(0,len(records),8):
            block = records[start:start+8]
            images = [rgb(r,"nutrition5k") for r in block]
            matrix = encode_single_rgb_batch(images, encoder, device, validate=True)
            features.append(matrix)
            # Every held-out photo and all eight positions in the first training batch
            # are independently encoded as true singletons, with no adjacent photos in memory.
            if role == "query" or start == 0:
                for delta, image in enumerate(images):
                    alone = encode_single_rgb_batch([image], encoder, device, validate=True)[0]
                    difference = np.max(np.abs(matrix[delta].astype(np.float32)-alone.astype(np.float32)))
                    np.testing.assert_allclose(matrix[delta], alone, rtol=0, atol=.00025)
                    batch_independence.append(float(difference))
            if start % 256 == 0:
                print(role,start,len(records),flush=True)
        file = OUT / f"{role}_tokens.npy"
        with file.open("xb") as stream:
            np.save(stream,np.concatenate(features,axis=0), allow_pickle=False)
        checks[role] = {"photos":len(records),"manual_cpu_patch_reference_checks":len(records),
                        "individual_inference_checks":len(batch_independence),
                        "max_absolute_singleton_token_difference":max(batch_independence),"features_sha256":digest(file)}
    write_new(OUT / "features.json",{"utc":stamp(),"device":device,"verified":checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    rebuild(args.device)
