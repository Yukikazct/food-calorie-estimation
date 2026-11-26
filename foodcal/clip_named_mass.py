"""CPU-only experimental mass estimates for a supplied English ingredient name and one RGB photograph."""
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/"runs/direct_mass_models_v1/foodlmm/clip"
TOKENIZER = ROOT/"runs/clip_named_portions_v1/assets/tokenizer.json"
TEXT_WEIGHTS_SHA = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
TOKENIZER_SHA = "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4"
PROMPT = "a photo of {} on a plate of food"


def normalize_name(name):
    if not isinstance(name, str):
        raise ValueError("Provide an English name for an ingredient already known to be present.")
    name = " ".join(unicodedata.normalize("NFKC", name).casefold().split())
    if not name or len(name) > 120 or not any(c.isalpha() for c in name) or not name.isascii():
        raise ValueError("Provide an English ingredient name of 1 to 120 characters.")
    if name in {"deprecated", "plate only"}:
        raise ValueError("The name is a dataset marker rather than an edible ingredient.")
    return name


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-10)


def encode_names(names):
    """Read only the reviewed text encoder and text projection from the published CLIP checkpoint."""
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection

    names = [normalize_name(n) for n in names]
    if not names:
        raise ValueError("No ingredient names supplied.")
    checkpoint=WEIGHTS/"model.safetensors"
    if file_digest(checkpoint)!=TEXT_WEIGHTS_SHA or file_digest(TOKENIZER)!=TOKENIZER_SHA:
        raise ValueError("CLIP text checkpoint or tokenizer differs from the frozen source.")
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    config=CLIPTextConfig.from_pretrained(WEIGHTS, local_files_only=True)
    encoder=CLIPTextModelWithProjection(config).eval()
    expected=set(encoder.state_dict())
    with safe_open(checkpoint,framework="pt",device="cpu") as file:
        keys={k for k in file.keys() if k.startswith(("text_model.","text_projection."))}
        ids_key="text_model.embeddings.position_ids"
        if keys != expected | {ids_key} or not torch.equal(file.get_tensor(ids_key),torch.arange(77).unsqueeze(0)):
            raise ValueError("Unexpected CLIP text parameter names or positions.")
        encoder.load_state_dict({k:file.get_tensor(k) for k in expected},strict=True)
    outputs=[]
    for start in range(0,len(names),16):
        encoded=tokenizer.encode_batch([PROMPT.format(n) for n in names[start:start+16]])
        width=max(len(e.ids) for e in encoded)
        if width>config.max_position_embeddings:
            raise ValueError("Ingredient name exceeds the text encoder's token capacity.")
        ids=torch.full((len(encoded),width),49407,dtype=torch.long)
        mask=torch.zeros_like(ids)
        for i,e in enumerate(encoded):
            if e.ids[0]!=49406 or e.ids[-1]!=49407:
                raise ValueError("Unexpected CLIP text boundary tokens.")
            ids[i,:len(e.ids)]=torch.tensor(e.ids)
            mask[i,:len(e.ids)]=1
        with torch.inference_mode():
            outputs.append(encoder(input_ids=ids,attention_mask=mask).text_embeds.numpy())
    return unit(np.concatenate(outputs))


def scene_signature(tokens):
    """Keep the class embedding and four equally weighted quadrants of corrected 8x8 patch tokens."""
    tokens=np.asarray(tokens,dtype=np.float32)
    if tokens.ndim!=3 or tokens.shape[1:]!=(65,384) or not np.isfinite(tokens).all():
        raise ValueError("Expected verified single-image DINOv2 tokens.")
    n=len(tokens)
    quadrants=tokens[:,1:].reshape(n,2,4,2,4,384).mean(axis=(2,4)).reshape(n,4,384)
    return unit(np.concatenate([unit(tokens[:,:1]),unit(quadrants)],axis=1).reshape(n,-1))


def scene_from_image(image):
    import torch
    from transformers import AutoModel
    from .chinese_portions import DINO_SHA
    from .dino_patch_features import encode_single_rgb_batch

    model_dir=ROOT/"models/dinov2-small"
    if file_digest(model_dir/"model.safetensors")!=DINO_SHA:
        raise ValueError("Unexpected DINOv2 weights.")
    encoder=AutoModel.from_pretrained(model_dir,local_files_only=True).eval()
    with torch.inference_mode():
        return scene_signature(encode_single_rgb_batch([image],encoder,"cpu",validate=True))[0]


def fit_pca(values):
    from scipy.linalg import qr, svd
    center=np.mean(values,axis=0)
    dim=min(32,len(values)-1,values.shape[1])
    if dim<12:
        raise ValueError("Insufficient independent training observations.")
    centered=values-center
    rng=np.random.default_rng(217)
    projection=rng.standard_normal((values.shape[1],min(dim+8,len(values))),dtype=np.float32)
    q=qr(centered@projection,mode="economic",check_finite=False)[0]
    for _ in range(3):
        r=qr(centered.T@q,mode="economic",check_finite=False)[0]
        q=qr(centered@r,mode="economic",check_finite=False)[0]
    _,s,basis=svd(q.T@centered,full_matrices=False,check_finite=False)
    s,basis=s[:dim],basis[:dim]
    scale=np.maximum(s/math.sqrt(len(values)-1),1e-5)
    return center,basis,scale


def reduce(values, model, key):
    coords=(values-model[key+"_center"])@model[key+"_basis"].T
    return np.clip(coords/model[key+"_scale"],-5.,5.)


def design(text,scene):
    interactions=(text[:,:12,None]*scene[:,None,:12]).reshape(len(scene),144)
    return np.hstack([text,scene,interactions])


def build_model(scenes, all_names, embeddings, observations, sessions, photo_ids):
    """Fit with explicit allowed (photo index, ingredient name, grams) triples only."""
    from scipy.linalg import solve
    names=sorted({name for _,name,_ in observations})
    index={name:i for i,name in enumerate(names)}
    text=np.stack([embeddings[all_names.index(n)] for n in names])
    by=defaultdict(list)
    for i,name,grams in observations:
        if not np.isfinite(grams) or grams<=0:
            raise ValueError("Expected positive measured grams.")
        by[(name,sessions[i])].append((i,grams))
    medians=defaultdict(list)
    anchor_images,anchor_ids,anchor_mass,anchor_sizes=[],[],[],[]
    for (name,_),items in sorted(by.items()):
        ordered=sorted(items,key=lambda item:photo_ids[item[0]])
        ix=np.array([item[0] for item in ordered])
        grams=np.array([item[1] for item in ordered])
        medians[name].append(float(np.median(grams)))
        parts=np.array_split(np.arange(len(ordered)),min(3,len(ordered)))
        for part in parts:
            anchor_images.append(unit(scenes[ix[part]].mean(axis=0)))
            anchor_mass.append(np.median(grams[part]))
            anchor_ids.append(index[name])
            anchor_sizes.append(1./len(parts))
    mass=np.asarray(anchor_mass,dtype=np.float32)
    anchor_names=np.asarray(anchor_ids)
    within=np.asarray(anchor_sizes)/np.asarray([len(medians[names[k]]) for k in anchor_names])
    model={"names":np.asarray(names),"text":text,"anchor_scenes":np.asarray(anchor_images),
           "anchor_names":anchor_names,"anchor_mass":mass,"within":within,
           "global_median":np.median([g for v in medians.values() for g in v]),
           "name_medians":np.array([np.median(medians[n]) for n in names])}

    rows=np.array([o[0] for o in observations])
    name_ids=np.array([index[o[1]] for o in observations])
    y=np.log1p([o[2] for o in observations])
    w=np.array([1./len(by[(n,sessions[i])]) for i,n,_ in observations])
    for key, data in (("scene",scenes[np.unique(rows)]),("text",text)):
        model[key+"_center"],model[key+"_basis"],model[key+"_scale"]=fit_pca(data)
    x=design(reduce(text,model,"text")[name_ids],reduce(scenes,model,"scene")[rows]).astype(np.float64)
    center=np.average(x,axis=0,weights=w)
    std=np.sqrt(np.maximum(np.average((x-center)**2,axis=0,weights=w),1e-7))
    x=np.clip((x-center)/std,-5.,5.)
    centered_x=np.average(x,axis=0,weights=w)
    x-=centered_x
    intercept=np.average(y,weights=w)
    scale=np.sqrt(w/w.sum())
    weighted=x*scale[:,None]
    covariance=weighted.T@weighted
    covariance.flat[::len(covariance)+1]+=.02
    beta=solve(covariance,weighted.T@((y-intercept)*scale),assume_a="pos")
    model.update(x_center=center,x_scale=std,x_offset=centered_x,intercept=intercept,beta=beta)
    return model


def neighbors_for(name, encoded, model):
    similarity=model["text"]@encoded
    exact=np.flatnonzero(model["names"]==name)
    ids=exact if len(exact) else np.argsort(-similarity,kind="stable")[:4]
    weights=np.exp((similarity[ids]-np.max(similarity[ids]))/.07)
    weights/=weights.sum()
    return ids,weights,similarity[ids]


def predict_batch(model, scenes, names, embeddings, assignments):
    """Each (image index, name index) request is scored independently of all other requests."""
    rows=np.asarray([p for p,_ in assignments],dtype=int)
    ni=np.asarray([n for _,n in assignments],dtype=int)
    coordinates=design(reduce(embeddings,model,"text")[ni],reduce(scenes,model,"scene")[rows])
    standardized=np.clip((coordinates-model["x_center"])/model["x_scale"],-5,5)-model["x_offset"]
    log_prediction=np.clip(model["intercept"]+standardized@model["beta"],np.log1p(.01),np.log1p(5000.))
    result={"global_median":np.full(len(rows),float(model["global_median"])),
            "closed_name_median":np.full(len(rows),np.nan),"semantic_prior":np.zeros(len(rows)),
            "image_neighbors":np.zeros(len(rows)),"shared_ridge":np.expm1(log_prediction)}
    similarity=scenes@model["anchor_scenes"].T
    for i in np.unique(ni):
        jobs=np.flatnonzero(ni==i)
        name=names[i]
        closest,weight,_=neighbors_for(name,embeddings[i],model)
        if model["names"][closest[0]]==name:
            result["closed_name_median"][jobs]=model["name_medians"][closest[0]]
        prior=np.zeros(len(model["names"]))
        prior[closest]=weight
        anchor_w=model["within"]*prior[model["anchor_names"]]
        eligible=np.flatnonzero(anchor_w)
        order=eligible[np.argsort(model["anchor_mass"][eligible],kind="stable")]
        base=anchor_w[order]
        mass=model["anchor_mass"][order]
        result["semantic_prior"][jobs]=mass[np.searchsorted(base.cumsum(),base.sum()/2)]
        rgb=similarity[rows[jobs]][:,order]
        conditional=base[None,:]*np.exp((rgb-rgb.max(axis=1,keepdims=True))/.08)
        medians=np.argmax(conditional.cumsum(axis=1)>=conditional.sum(axis=1,keepdims=True)*.5,axis=1)
        result["image_neighbors"][jobs]=mass[medians]
    result["fixed_blend"]=(result["image_neighbors"]+result["shared_ridge"])*.5
    return result
