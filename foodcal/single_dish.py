"""Rank candidates from the frozen course and VIREO single-dish classifiers."""
import json
import math
from functools import lru_cache
from pathlib import Path

GATE = Path(__file__).with_name("single_dish_gate.json")
PROFILES = ("food101", "chinese")
# Source label equivalences. A specific fried rice recipe remains a separate candidate.
SHARED = {"vireo_128": "gyoza", "vireo_169": "spaghetti_bolognese"}


def dish_key(class_name):
    return SHARED.get(class_name, class_name)


def gate_features(course, chinese):
    """Log odds and top-two margins come from each classifier's own vocabulary."""
    result = []
    for first, second in (course, chinese):
        p = min(1 - 1e-7, max(1e-7, first))
        result.extend((math.log(p / (1 - p)), math.log(p / max(1e-7, second))))
    return result


@lru_cache(maxsize=1)
def load_gate():
    return json.loads(GATE.read_text(encoding="utf8"))


def rank_branches(features, gate, agreement):
    """Estimate each branch's own top-one correctness under a balanced source prior."""
    scores = {}
    for key in PROFILES:
        params = gate["calibrators"][key]
        z = params["bias"] + sum(w * x for w, x in zip(params["coefficients"], features, strict=True))
        scores[key] = 1 / (1 + math.exp(-max(-50, min(50, z))))
    ranked = sorted(PROFILES, key=scores.get, reverse=True)
    best = ranked[0]
    decisive = scores[best] >= gate["minimum_correctness"] and (
        agreement or scores[best] - scores[ranked[1]] >= gate["minimum_margin"])
    return ranked, decisive, scores


def combine(branches, checkpoint_sha, chinese_sha=None):
    branch_names = [key for key in PROFILES if branches.get(key)]
    if not branch_names:
        raise ValueError("没有可用于排序的单菜候选。")
    groups = branch_names
    status, preferred = "uncertain", None
    if len(groups) == 1:
        preferred, status = groups[0], "partial"
    else:
        gate = load_gate()
        if (gate.get("model") == "vireo-course-correctness-v2"
                and checkpoint_sha == gate["checkpoint_sha256"] and chinese_sha == gate["chinese_sha256"]
                and all(len(branches[key]) >= 2 for key in groups)):
            features = gate_features(*([r["probability"] for r in branches[key][:2]] for key in PROFILES))
            first, second = (branches[key][0] for key in PROFILES)
            agreement = dish_key(first["class_name"]) == dish_key(second["class_name"])
            groups, decisive, _ = rank_branches(features, gate, agreement)
            if decisive:
                preferred, status = groups[0], "selected"
    if preferred:
        ordered = ((key, row) for key in groups for row in branches[key])
    else:
        ordered = ((key, branches[key][rank]) for rank in range(max(len(branches[k]) for k in groups))
                   for key in groups if rank < len(branches[key]))
    predictions, seen_ids, seen_names = [], set(), set()
    for key, row in ordered:
        ident = dish_key(row["class_name"])
        if ident not in seen_ids and row["name_zh"] not in seen_names:
            predictions.append({**row, "model_profile": key})
            seen_ids.add(ident)
            seen_names.add(row["name_zh"])
    note = {"selected": "已按两个模型在验证照片上的识别表现排列候选，请核对实际菜品。",
            "uncertain": "首选候选需要复核，已列出两组模型的结果。",
            "partial": "当前仅一个单菜分类模型可用，请核对其候选。"}[status]
    return {"predictions": predictions, "needs_review": True, "routing": {
            "preferred_profile": preferred, "available_profiles": branch_names, "status": status},
            "note": note + " 显示的分数为各模型内部的候选分数。"}
