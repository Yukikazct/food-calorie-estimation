"""Freeze the closed- and unseen-ingredient comparisons before generating any estimates."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/clip_named_portions_v1"
TRAIN = ROOT / "runs/named_rgb_grams_v1/nutrition5k"
RGB = ROOT / "runs/nutrition5k_named_mass_single_rgb_v2"
CLIP = ROOT / "runs/direct_mass_models_v1/foodlmm/clip"
TOKENIZER = OUT / "assets/tokenizer.json"
TOKENIZER_SHA = "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4"
CLIP_SHA = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
INVALID_NAMES = {"deprecated", "plate only"}

# Group readily identifiable variants before assigning folds, using names alone.
RELATED = [
    "chicken|chicken apple sausage|chicken breast|chicken salad|chicken thighs|grilled chicken|sausage",
    "bacon|turkey bacon|ground turkey", "beef|steak", "eggs|scrambled eggs|egg whites",
    "blue cheese|cheese|cottage cheese|cream cheese|feta cheese|goat cheese|mozzarella cheese|parmesan cheese",
    "brown rice|country rice|fried rice|rice noodles|white rice|wild rice",
    "corn|corn on the cob|hominy", "spinach (cooked)|spinach (raw)",
    "tomatoes|cherry tomatoes|sun dried tomatoes", "frozen yogurt|greek yogurt|yogurt",
    "berries|blackberries|blueberries|cranberries|raspberries|strawberries", "grapes|raisins",
    "buttermilk|milk", "cream|sour cream", "black beans|green beans|white beans",
    "bell peppers|jalapenos|pepper", "onions|green onions|shallots", "cream cheese|cream",
    "pizza|cheese pizza|pepperoni pizza|pepperoni", "potatoes|roasted potatoes|hash browns",
    "sweet potato|yam", "squash|chayote squash|zucchini", "chicken salad|garden salad|caesar salad|greek salad|pasta salad",
    "pasta|pasta salad", "caesar dressing|caesar salad", "sugar|brown sugar", "cod|fish|salmon|tuna",
    "orange|orange juice|orange with peel", "olive oil|olives", "wine|white wine",
    "tortilla|tortilla chips", "toast|wheat bread", "celery|celery root", "mustard|mustard greens",
]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    path.with_suffix(".partial").write_text(content)
    path.with_suffix(".partial").replace(path)


def family_folds(names):
    groups = {name:{name} for name in names}
    for text in RELATED:
        items = set(text.split("|"))
        if not items <= set(names):
            raise ValueError("Unexpected ingredient in family specification")
        cluster = set().union(*(groups[item] for item in items))
        for item in cluster:
            groups[item]=cluster
    families = sorted({tuple(sorted(v)) for v in groups.values()}, key=lambda row:(-len(row), row))
    folds = [[] for _ in range(4)]
    for family in families:
        folds[min(range(4), key=lambda k:len(folds[k]))].extend(family)
    return [sorted(f) for f in folds], families


def freeze():
    spec = read(TRAIN/"protocol.json")
    rgb = read(RGB/"features.json")["verified"]
    assert digest(TRAIN/"train.json")==spec["train_sha256"] and digest(TRAIN/"query.json")==spec["query_sha256"]
    assert digest(RGB/"train_tokens.npy")==rgb["train"]["features_sha256"]
    assert digest(RGB/"query_tokens.npy")==rgb["query"]["features_sha256"]
    metadata=read(CLIP/"metadata.json")
    assert metadata["id"]=="openai/clip-vit-large-patch14" and digest(CLIP/"model.safetensors")==CLIP_SHA
    assert next(x for x in metadata["siblings"] if x["rfilename"]=="model.safetensors")["lfs"]["sha256"]==CLIP_SHA
    content=TOKENIZER.read_bytes()
    from hashlib import sha1
    blob=sha1(f"blob {len(content)}\0".encode()+content).hexdigest()
    assert blob==next(x for x in metadata["siblings"] if x["rfilename"]=="tokenizer.json")["blobId"]
    assert digest(TOKENIZER)==TOKENIZER_SHA
    records=read(TRAIN/"train.json")
    names=sorted({name for r in records for name in r["grams"]}-INVALID_NAMES)
    folded,families=family_folds(names)
    paths=[TRAIN/"train.json",TRAIN/"query.json",TRAIN/"protocol.json",RGB/"train_tokens.npy",
           RGB/"query_tokens.npy",RGB/"features.json",CLIP/"config.json",CLIP/"metadata.json",TOKENIZER,
           ROOT/"models/dinov2-small/model.safetensors",ROOT/"foodcal/dino_patch_features.py",Path(__file__).resolve()]
    plan={
        "task":"One RGB overhead meal image plus one supplied English ingredient name, presupposed to be present. Predict grams. "
               "Do not use other ingredients, ranks, totals, segmentation, scene ID or depth as query inputs.",
        "clip":{"model":metadata["id"],"revision":metadata["sha"],"weights_sha256":CLIP_SHA,
                "tokenizer_git_blob":blob,"tokenizer_sha256":TOKENIZER_SHA,
                "prompt":"a photo of {name} on a plate of food","vectors":"unit-normalized projected text EOS; CPU"},
        "input_hashes":{str(p.relative_to(ROOT)):digest(p) for p in paths},
        "exclude_nonfoods":sorted(INVALID_NAMES),"vocabulary":names,"lexical_families":families,
        "name_folds":folded,"photo_folds":spec["folds"],
        "split":"Use all eligible labels of 1873 official training scenes. Four pre-existing photograph folds link "
                 "capture sessions through dHash<=5; never use a held fold image to fit a model. Ordinary OOF answers "
                 "are supplied names, including rare names absent from that fold. Run the four disjoint "
                 "ingredient-family folds crossed with the four scene folds. Every name/record belongs to one "
                 "unseen-family fold: remove all labels of the entire family fold from all training, including anchors, "
                 "PCA text names and all weights and totals. Other approved names on those training scenes are allowed. "
                 "Names/family split determined by spelling only, no frequency or mass used to select families.",
        "methods":{"global_median":"Equal weight per training session-name combination.",
                   "closed_name_median":"Same-name equal-session median, abstain for an unseen name.",
                   "semantic_prior":"Exact training name if known, else 4 most cosine-similar CLIP names, softmax T=.07. "
                                    "Weighted median of 1 to 3 chronologically formed portion anchors per training session-name; equal session vote within each name.",
                   "image_neighbors":"Same semantic pool and weights as prior, multiply anchor weights by exp(cosine RGB/.08). "
                                     "Freeze per-image signature from DINO CLS and four normalized quadrant means of the corrected 8x8 patches.",
                   "shared_ridge":"Predict log1p grams with session-name-balanced weighted ridge, intercept, per-fold centered "
                                  "32-D text and 32-D scene PCA, and 12x12 text-scene products. All coordinates standardized on training only, "
                                  "clip standardized dimensions at ±5; ridge=2% of total fit weight. Clamp predicted grams to [0.01,5000].",
                   "fixed_blend":"Predesignated candidate: arithmetic mean of image_neighbors and shared_ridge, all settings fixed before scoring.",
                   "legacy":"Compare the frozen old closed-name pool/direct predictions on the matching previous OOF top-three records "
                            "and the historical 90. Closed-vocabulary heads have no trained channel for a genuinely unseen family. "
                            "Do not use their full-vocabulary output in the strict whole-family benchmark."},
        "evaluation":"Publish every method, all positive items, upper-three, group-macro MAE, name-macro MAE, signed bias, "
                     "P90, coverage and session-cluster paired intervals. Keep unknown and excluded entity counts. "
                     "Generate one within-vocabulary known-absent control per held photo from exhaustive ingredient records, "
                     "report how many still get positive estimates; this task alone does not detect presence. Frozen historical 90 for "
                     "secondary descriptive replay only, after locking predictions. No side-view or Café2 models, labels or answers.",
        "selection":"No hyperparameter selection or early stopping on this dataset. Report losses and gains including baselines.",
    }
    path=OUT/"protocol.json"
    if not path.exists():
        plan["created_utc"]=datetime.now(timezone.utc).isoformat()
    else:
        plan["created_utc"]=read(path)["created_utc"]
    write(path,plan)
    print("Frozen",len(records),"photos",len(names),"eligible names",list(map(len,folded)),digest(path))


if __name__=="__main__":
    freeze()
