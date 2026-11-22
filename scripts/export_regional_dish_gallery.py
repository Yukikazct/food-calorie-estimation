"""Export the validated regional gallery and independently replay its locked decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from foodcal.regional import CLIP, GRAPH, LABEL_SHA, MENU, RegionalScorer, read
from foodcal.regional_gallery import CONFIG, CONTROL_GAP, GALLERY_WEIGHT, RegionalGallery, TAIWAN_WEIGHT
from foodcal.regional_lookup import CONFIG as BASE
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from study_regional_dish_fusion import DESCRIPTIONS, OOD_LABELS, OUT, collection, projection, protocol


def record_metrics(expected, decisions, labels):
    menu = [i for i, name in enumerate(labels) if name is not None]
    controls = len(labels) - len(menu)
    hits = sum(labels[i] in decisions[i] for i in menu)
    offered = sum(bool(row) for row in decisions)
    bad_controls = sum(bool(row) and label is None for row, label in zip(decisions, labels, strict=True))
    accepted_menu = sum(bool(decisions[i]) for i in menu)
    if (hits != expected["correct_suggestions"] or offered != expected["suggested"]
            or len(menu) != expected["in_menu"] or controls != expected["controls"]
            or expected["photos"] != len(labels) or len({labels[i] for i in menu}) != expected["dishes"]
            or not np.isclose(hits / offered, expected["precision3_given_suggestion"])
            or not np.isclose(hits / len(menu), expected["recall3"])
            or not np.isclose(accepted_menu / len(menu), expected["coverage"])
            or not np.isclose(bad_controls / controls, expected["out_of_menu_accept"])):
        raise ValueError("Gallery package does not reproduce the frozen evaluation")


def candidate_rows(features, model, names):
    output = []
    for vec, clip, specialist, text_scores in zip(features["clip_image"], features["clip"], features["tw"],
                                                  features["desc"], strict=True):
        text_control = float((100 * vec[None,:] @ model.controls.T).max())
        if abs(text_control - float(text_scores[len(names):].max())) > 1e-3:
            raise ValueError("Exported negative text vectors mismatch the research scores")
        fused = clip + TAIWAN_WEIGHT * np.log1p(10 * specialist) + GALLERY_WEIGHT * model.scores(vec[None,:])
        order = np.argsort(-fused, kind="stable")[:3]
        output.append([names[i] for i in order] if fused[order[0]] - text_control >= CONTROL_GAP else [])
    return output


def selected_package(path, device):
    names = [r["name"] for r in read(MENU)]
    roles = collection()
    lock, result = read(OUT/"locked.json"), read(OUT/"prospective.json")
    plan = OUT/"protocol.json"
    if (read(plan) != protocol() or lock["protocol"] != digest_file(plan)
            or result["lock_sha256"] != digest_file(OUT/"locked.json") or not result["accepted"] or not lock["qualified"]
            or lock["ranking"] != ["clip", 0., 0., GALLERY_WEIGHT, 0.]
            or lock["margin"] != 0 or lock["gap"] != CONTROL_GAP or lock["device"] != device):
        raise ValueError("Current release does not match the selected and confirmed gallery")
    if read(BASE)["strength"] != TAIWAN_WEIGHT:
        raise ValueError("The original Taiwanese fusion strength changed")
    if path.exists():
        raise ValueError("Choose a new model directory")
    datasets = {}
    for role, rows in roles.items():
        with np.load(OUT/(role+"_features.npz"), allow_pickle=False) as features:
            if (features["protocol"].item() != digest_file(plan) or features["device"].item()!=device
                    or list(features["pages"])!=[r["page"] for r in rows]):
                raise ValueError("Feature cache does not match the frozen photos or device")
            datasets[role]=dict(features)
        for row in rows:
            if digest_file(ROOT/row["path"]) != row["sha256"]:
                raise ValueError("Photo changed after validated fitting or evaluation")
    support = roles["support"]
    positive = np.array([r["dish"] is not None for r in support])
    labels = np.array([names.index(r["dish"]) for r in support if r["dish"] is not None])
    _, authors = np.unique([r["artist_group"] for r in support if r["dish"] is not None], return_inverse=True)
    vectors = datasets["support"]["clip_image"][positive]
    base = RegionalScorer(device, specialist=False)
    control_names = [*OOD_LABELS.values(), "一张无食物的照片", "饮料", "一张普通白米饭的照片"]
    text = projection(base.model, base.tokenizer, [
        *(f"一张{DESCRIPTIONS[name]}的食物照片。" for name in names),
        *(f"一张{name}的照片。" for name in control_names)
    ])[len(names):].float().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".regional-menu-", dir=path.parent) as workspace:
        package = Path(workspace)/"release"
        package.mkdir()
        np.savez_compressed(package/"gallery.npz", embeddings=vectors, labels=labels, authors=authors, controls=text)
        config = {
            "version":2, "passed":True, "validation":result["selected"], "weight":GALLERY_WEIGHT,
            "control_gap":CONTROL_GAP, "menu_sha256":digest_file(MENU), "baseline_sha256":digest_file(BASE),
            "implementation_sha256":digest_file(ROOT/"foodcal/regional_gallery.py"),
            "architecture_sha256":digest_file(ROOT/"foodcal/regional.py"), "vocab_sha256":digest_file(CLIP/"vocab.txt"),
            "graph_sha256":GRAPH, "labels_sha256":LABEL_SHA, "gallery_sha256":digest_file(package/"gallery.npz"),
            "research_protocol_sha256":digest_file(plan), "research_release_sha256":digest_file(OUT/"prospective.json"),
            "support_photos":len(vectors), "gallery_dishes":len({int(c) for c,n in Counter(labels).items()
                            if len(set(authors[labels==c]))>=2}),
            "source":"Wikimedia Commons, cited in data/processed/regional_dishes_commons_v2/photos.json and the original development manifest",
        }
        write_json(package/"config.json", config)
        model=RegionalGallery(package/"config.json", BASE)
        checked={}
        for role, expected in (("development",lock["metrics"]),("prospective",result["selected"])):
            predictions=candidate_rows(datasets[role],model,names)
            source=roles[role]
            record_metrics(expected,predictions,[r["dish"] for r in source])
            if role=="prospective":
                if [r["page"] for r in source]!=[r["page"] for r in result["photos"]]:
                    raise ValueError("Prospective source pages changed")
                if predictions!=[r["selected"] for r in result["photos"]]:
                    raise ValueError("Gallery decisions differ from the recorded prospective names")
            checked[role]=[{"page":r["page"],"path":r["path"], "sha256":r["sha256"],
                            "truth":r["dish"],"candidates":v,
                            "source_url":r["source_url"],"license":r["license"]}
                           for r,v in zip(source,predictions,strict=True)]
        package.replace(path)
    return {"package":str(path.relative_to(ROOT)), "model_sha256":digest_file(path/"config.json"),
            "support_by_class":dict(Counter(names[i] for i in labels)),
            "checked":checked}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=CONFIG.parent)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    torch.set_num_threads(4)
    report=selected_package(args.output.resolve(),args.device)
    write_json(OUT/"export_verification.json",report)
    print(json.dumps({r:len(rows) for r, rows in report["checked"].items()}))
