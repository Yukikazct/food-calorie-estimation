"""Export the Cafe1-selected portion head for single-image CPU use by the local app."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.runtime import file_sha256
from study_nutrition5k_depth_teacher import GeometryPortions, OUT, BASE


class GramsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        grams, _, _ = self.model(tokens)
        return grams


def export(folder):
    spec = json.loads((OUT/"model.json").read_text())
    selection = json.loads((OUT/"selection.json").read_text())
    weights = OUT/"rgb_geometry.safetensors"
    if (file_sha256(weights) != spec["weights"]["rgb_geometry"]
            or file_sha256(OUT/"selection.json") != spec["selection_sha256"]
            or spec["best"] != selection["best"] or selection["best"] != "rgb_geometry_25"):
        raise ValueError("Unexpected training selection or weights")
    head = GeometryPortions(np.ones(len(spec["names"]), np.float32))
    head.load_state_dict(load_file(str(weights)))
    model = GramsOnly(head).eval()
    training = np.load(BASE/"train_tokens.npy", mmap_mode="r", allow_pickle=False)
    if training.shape != (1873,65,384):
        raise ValueError("Training visual features changed shape")
    samples = [torch.from_numpy(np.array(training[i:i+1], dtype=np.float32)) for i in (0, 100, 500, 1000)]
    with torch.inference_mode():
        exported = torch.jit.trace(model, samples[0], check_inputs=[(s,) for s in samples[1:]], strict=True)
        buffer = io.BytesIO()
        torch.jit.save(exported, buffer)
        buffer.seek(0)
        loaded = torch.jit.load(buffer, map_location="cpu").eval()
        for sample in samples:
            torch.testing.assert_close(loaded(sample), model(sample), rtol=0, atol=0)
    raw = buffer.getvalue()
    manifest = {"model":"rgb_geometry_25", "names":spec["names"], "sha256":sha256(raw).hexdigest(),
                "training_manifest_sha256":file_sha256(OUT/"model.json"),
                "original_weights_sha256":file_sha256(weights)}
    folder.mkdir(parents=True,exist_ok=True)
    for name, data in (("head.pt", raw), ("config.json", (json.dumps(manifest, indent=2)+"\n").encode())):
        path = folder/name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Existing export differs: {path}")
        else:
            with path.open("xb") as out:
                out.write(data)
    print(manifest["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"models/ingredient-photo-portion")
    torch.set_num_threads(2)
    export(parser.parse_args().output)
