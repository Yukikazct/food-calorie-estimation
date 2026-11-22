"""Probe whether a closed DFood menu prompt improves local VLM dish naming.

Development split only; no training, no held-out, no web-app change.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from PIL import Image, ImageOps

MENU = Path("data/processed/chinese_portions_v2/menu.json")
PHOTOS = Path("data/processed/chinese_portions_v2/photos.json")
SPLITS = Path("runs/chinese_portion_study_v1/menu/splits.json")
IMAGES = Path("data/raw/dfood_tj_v3/portion_food_v1/photos")

OPEN_PROMPT = (
    "请识别图片中所有菜品和主食，只输出菜名，每行一个。"
    "不要输出编号、标点、解释、重量、热量或置信度。同一道菜只输出一次。"
)
MENU_PROMPT = (
    "请识别图片餐盘中的所有菜品和主食。只能从下面的食堂菜单里选择名称，每行输出一个菜名，"
    "不要输出编号、标点、解释、重量或热量。看不清时选择最接近的菜单名称，不要编造菜单以外的名字。"
    "同一道菜只输出一次。\n菜单：" + "、".join(json.loads(MENU.read_text())[i]["name"] for i in range(94))
)


def norm(text):
    text = re.sub(r"[\s\d.、,，。;；:：\-—_/()（）\[\]【】]+", "", str(text)).strip()
    return text


def split_lines(raw):
    lines = []
    for line in str(raw).splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.、)]?)\s*", "", line).strip()
        line = line.strip(" \t\"'“”‘’")
        if not line or len(line) > 40:
            continue
        for part in re.split(r"[、,，;；]", line):
            part = norm(part)
            if part and not part.startswith(("菜单", "答案", "输出")):
                lines.append(part)
    out, seen = [], set()
    for name in lines:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def hit(pred, truth):
    a, b = norm(pred), norm(truth)
    return a == b or (len(a) >= 2 and len(b) >= 2 and (a in b or b in a))


def score(pred, truths):
    remaining = list(truths)
    matched = 0
    for name in pred:
        for truth in list(remaining):
            if hit(name, truth):
                remaining.remove(truth)
                matched += 1
                break
    if not truths:
        return None
    recall = matched / len(truths)
    precision = matched / len(pred) if pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"matched": matched, "truth": len(truths), "predicted": len(pred),
            "precision": precision, "recall": recall, "f1": f1,
            "top1_hit": bool(pred and hit(pred[0], truths[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", type=int, default=24)
    ap.add_argument("--multi", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--output", default="runs/dfood_menu_naming_v1")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    menu = json.loads(MENU.read_text())
    photos = {p["id"]: p for p in json.loads(PHOTOS.read_text())}
    splits = json.loads(SPLITS.read_text())
    dev = splits["development"]
    single = sorted([i for i in dev if len({p["food_id"] for p in photos[i]["portions"]}) == 1],
                    key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:args.single]
    multi = sorted([i for i in dev if len({p["food_id"] for p in photos[i]["portions"]}) >= 2],
                   key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:args.multi]
    sample = [("single", i) for i in single] + [("multi", i) for i in multi]

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load("models/chinese-vlm-qwen3-2b", local_files_only=True,
                            trust_remote_code=False)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 262144}

    records = []
    for n, (kind, pid) in enumerate(sample, 1):
        truth = [menu[p["food_id"]]["name"] for p in photos[pid]["portions"]]
        truth = list(dict.fromkeys(truth))
        image = ImageOps.exif_transpose(Image.open(IMAGES / f"{pid}.png")).convert("RGB")
        row = {"id": pid, "kind": kind, "truth": truth}
        for arm, prompt in (("open", OPEN_PROMPT), ("menu", MENU_PROMPT)):
            started = time.time()
            rendered = apply_chat_template(processor, model.config, prompt, num_images=1)
            result = generate(model, processor, rendered, image=[image], temperature=0.,
                              max_tokens=args.max_tokens, verbose=False)
            raw = result.text
            pred = split_lines(raw)
            row[arm] = {"raw": raw, "pred": pred, "seconds": round(time.time() - started, 3),
                        "score": score(pred, truth)}
        records.append(row)
        print(json.dumps({"n": n, "id": pid, "kind": kind, "truth": truth,
                          "open": row["open"]["pred"], "menu": row["menu"]["pred"]},
                         ensure_ascii=False), flush=True)

    summary = {}
    for kind in ("single", "multi"):
        subset = [r for r in records if r["kind"] == kind]
        summary[kind] = {}
        for arm in ("open", "menu"):
            scores = [r[arm]["score"] for r in subset]
            summary[kind][arm] = {
                "n": len(scores),
                "exact_set_rate": sum(1 for s in scores if s["matched"] == s["truth"] and s["predicted"] == s["truth"]) / len(scores),
                "mean_precision": sum(s["precision"] for s in scores) / len(scores),
                "mean_recall": sum(s["recall"] for s in scores) / len(scores),
                "mean_f1": sum(s["f1"] for s in scores) / len(scores),
                "top1_accuracy": sum(1 for s in scores if s["top1_hit"]) / len(scores),
                "empty": sum(1 for s in scores if s["predicted"] == 0),
                "mean_seconds": sum(r[arm]["seconds"] for r in subset) / len(subset),
            }
    report = {"protocol": "development only; deterministic sha256 sample; no held_out; no training",
              "sample": {"single": len(single), "multi": len(multi)},
              "prompts": {"open": OPEN_PROMPT, "menu_prefix": MENU_PROMPT[:200] + "..."},
              "summary": summary, "records": records}
    (out / "probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
