"""Report held-out top-k menu recall for the deployed presence head without refitting."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_chinese_portion_menu import STUDY, chosen, load_split, predict  # noqa: E402


def main():
    torch.set_num_threads(5)
    checkpoint, model = chosen(STUDY, "presence")
    data = load_split(STUDY, "held_out", checkpoint["encoder"])
    logits = predict(model, data)[2]
    truth = data["y"].numpy() > 0
    rows = []
    for k in (1, 2, 3, 4, 5, 6, 8):
        top = np.argsort(-logits, axis=1, kind="stable")[:, :k]
        hit = np.take_along_axis(truth, top, axis=1)
        rows.append({"k": k, "recall": float(hit.sum() / truth.sum()),
                     "precision": float(hit.sum() / top.size),
                     "photos_any_hit": float(hit.any(axis=1).mean()),
                     "photos_all_hit": float(hit.all(axis=1).mean())})
    output = {"checkpoint": {"encoder": checkpoint["encoder"], "spatial": checkpoint["spatial"],
                             "epoch": checkpoint["epoch"], "task": checkpoint["task"]},
              "split": "held_out", "photos": len(truth), "targets": int(truth.sum()),
              "topk": rows,
              "note": "Ranking only; no threshold or probability calibration. Photos contain multiple dishes, so all-hit falls quickly as k grows."}
    (STUDY / "presence_topk.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
