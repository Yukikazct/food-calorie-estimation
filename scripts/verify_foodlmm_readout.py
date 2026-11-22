"""Independently replay FoodLMM's Q3 marker readout using unquantized FP16 language layers."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/direct_mass_models_v1/foodlmm"
SOURCE = OUT.parent / "external/foodlmm-src"
VERIFICATION = OUT / "original_fp16"
WEIGHTS = OUT / "weights"
SOURCE_COMMIT = "b1c52d8ea94ef19e4801dbb5a13673732bafce27"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def author_fn(relative_file, name, namespace):
    """Load only one reviewed function, avoiding the original repo's training/CUDA imports."""
    path = SOURCE / relative_file
    tree = ast.parse(path.read_text())
    target, = [node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name==name]
    code = ast.Module(body=[target], type_ignores=[])
    exec(compile(code, str(path), "exec"), namespace)
    return namespace[name]


def templates():
    path = SOURCE / "utils/nutrition5k_dataset.py"
    strings = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key = node.targets[0].id
            if key in ("INGREDIENT_DETAILS_NUTRITION", "Q3"):
                strings[key] = ast.literal_eval(node.value)[0]
    return strings


def upstream_conversation():
    spec = importlib.util.spec_from_file_location("foodlmm_original_conversation", SOURCE/"utils/conversation.py")
    sys.modules[spec.name] = mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.conv_templates["conv_food_assistant"].copy()


def get_inputs(tok):
    literals = templates()
    conv = upstream_conversation()
    question = literals["Q3"].format(ing_names="rice")
    answer = literals["INGREDIENT_DETAILS_NUTRITION"].format(
        ing_name="rice",ing_weight="[MASS1]",ing_calories="[CAL1]",
        weight_fat="[FAT1]",weight_carbo="[CARB1]",weight_protein="[PRO1]")
    conv.append_message(conv.roles[0], "<image>\n" + question)
    conv.append_message(conv.roles[1], answer)
    prompt = conv.get_prompt().replace("<image>", "<im_start><image><im_end>")
    tokenize = author_fn("model/llava/mm_utils.py","tokenizer_image_token",{"IMAGE_TOKEN_INDEX":-200, "torch":torch})
    tokens = tokenize(prompt, tok, return_tensors="pt")
    special = {"seg":"SEG","mass":"MASS","calorie":"CAL","fat":"FAT","carbohydrate":"CARB","protein":"PRO"}
    state = SimpleNamespace(max_seg_num=20)
    for kind,label in special.items():
        total = "[SEG]" if kind=="seg" else f"[{label}_TOTAL]"
        setattr(state,kind+"_token_idx",tok.convert_tokens_to_ids(total))
        for i in range(1,21):
            setattr(state,f"{kind}_token_idx_{i}",tok.convert_tokens_to_ids(f"[{label}{i}]"))
    mask_fn = author_fn("model/LISA.py", "get_token_mask", {"torch":torch})
    target_mask = mask_fn(state, tokens[None], "cpu", is_train=True)[6][0]
    (marker,) = torch.where(tokens == state.mass_token_idx_1)[0].tolist()
    (source_pos,) = torch.where(target_mask)[0].tolist()
    (picture,) = torch.where(tokens==-200)[0].tolist()
    assert source_pos == marker-1+255
    assert tokens[picture-1] == tok.convert_tokens_to_ids("<im_start>")
    assert tokens[picture+1] == tok.convert_tokens_to_ids("<im_end>")
    return {"question":question,"prompt":prompt,"ids":tokens.tolist(),"mass_token_id":state.mass_token_idx_1,
            "token_before_marker":int(tokens[marker-1]),"image_index":picture,"readout_index_with_256_patches":source_pos}


def prepare():
    from transformers import LlamaTokenizer, CLIPVisionModel, CLIPImageProcessor
    git = ["git","-C",str(SOURCE)]
    assert subprocess.check_output([*git,"rev-parse","HEAD"],text=True).strip()==SOURCE_COMMIT
    subprocess.run([*git,"diff","--exit-code","HEAD","--","utils","model","online_demo.py"],check=True)
    VERIFICATION.mkdir(exist_ok=True)
    samples = [r for r in read(OUT/"protocol.json")["samples"] if r["dataset"]=="dfood"][:2]
    assert [x["id"] for x in samples] == ["000287","000470"]
    tok = LlamaTokenizer.from_pretrained(WEIGHTS,local_files_only=True,legacy=True)
    inputs = get_inputs(tok)
    clip = OUT/"clip"
    model = CLIPVisionModel.from_pretrained(clip,local_files_only=True,dtype=torch.float16).eval().to("mps")
    proc = CLIPImageProcessor.from_pretrained(clip,local_files_only=True)
    for r in samples:
        original = ROOT/r["path"]
        assert digest(original)==r["sha256"]
        template = upstream_conversation()
        with Image.open(original) as img:
            image=ImageOps.exif_transpose(img).convert("RGB")
        template.append_message(template.roles[0],("question",image,"Default"))
        same = template.get_images(return_pil=True)[0]
        tensor = proc.preprocess(np.array(same),return_tensors="pt")["pixel_values"].half().to("mps")
        with torch.inference_mode():
            patches = model(tensor,output_hidden_states=True).hidden_states[-2][0,1:].cpu().numpy()
        path = VERIFICATION/(r["id"]+".npy")
        np.save(path, patches)
        first = np.load(OUT/"clip_features"/(r["sha256"]+"-original.npy"),allow_pickle=False)
        diff = float(np.max(np.abs(patches.astype("float32")-first[0].astype("float32"))))
        if diff > 0.002:
            raise ValueError("Independent original-image preprocessing yields different CLIP patches")
        r["independent_clip_max_abs_delta"] = diff
    write(VERIFICATION/"inputs.json", {"source_revision":SOURCE_COMMIT,"upstream_inputs":inputs,"samples":samples,
          "protocol":"First 2 fixed-order DFood images, original whole photo. Unquantized original checkpoint BF16 tensors converted to FP16, 1 layer resident on accelerator at a time. PyTorch/Transformers decoder and author marker mask independent of the MLX conversion. No segmentation graph or scalar target used."})


def source_state():
    meta = read(OUT.parent/"external/Yueha0--FoodLMM-Chat/metadata.json")
    assert meta["sha"]=="a349a7fb973a6064bb096406ec95bb1a2584759a"
    shards = {}
    for s in meta["siblings"]:
        if s["rfilename"].endswith(".bin"):
            p = WEIGHTS/s["rfilename"]
            if digest(p) != s["lfs"]["sha256"]:raise ValueError("Original FoodLMM shard hash differs")
            shards[p.name]=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
    index = read(WEIGHTS/"pytorch_model.bin.index.json")["weight_map"]
    def get(key):
        return shards[index[key]][key]
    return get


def forward():
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding, LlamaRMSNorm
    prepared = read(VERIFICATION/"inputs.json")
    inp = prepared["upstream_inputs"]
    cfg = LlamaConfig.from_dict(read(WEIGHTS/"config.json"))
    cfg._attn_implementation = "eager"
    get = source_state()
    device = torch.device("mps")
    def half(key):
        return get(key).to(device=device,dtype=torch.float16)
    def linear(x, name):
        return F.linear(x,half(name+".weight"),half(name+".bias"))
    ids = torch.tensor(inp["ids"])
    marker = int(torch.where(ids==inp["mass_token_id"])[0].item())
    pic = inp["image_index"]
    embed = get("model.embed_tokens.weight")
    def words(chunk):
        return F.embedding(chunk,embed).to(device=device,dtype=torch.float16)
    with torch.inference_mode():
        patch = torch.from_numpy(np.stack([np.load(VERIFICATION/(r["id"]+".npy")) for r in prepared["samples"]])).to(device)
        proj = linear(patch,"model.mm_projector")
        n = len(patch)
        hidden = torch.cat((words(ids[:pic]).expand(n,-1,-1),proj,words(ids[pic+1:marker]).expand(n,-1,-1)),dim=1)
        assert hidden.shape[1] == inp["readout_index_with_256_patches"]+1
        length = hidden.shape[1]
        pos = torch.arange(length,device=device).expand(n,-1)
        mask = torch.triu(torch.full((length,length),float("-inf"),device=device,dtype=torch.float16),diagonal=1)[None,None]
        rotary = LlamaRotaryEmbedding(cfg,device=device)
        cos_sin = rotary(hidden,pos)
        for i in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                layer = LlamaDecoderLayer(cfg,i)
            values = {name:half(f"model.layers.{i}.{name}") for name in layer.state_dict()}
            layer.load_state_dict(values,strict=True,assign=True)
            layer.eval()
            hidden = layer(hidden,attention_mask=mask,position_ids=pos,position_embeddings=cos_sin,use_cache=False)
            torch.mps.synchronize()
            del values,layer
            torch.mps.empty_cache()
            if (i+1)%8==0:print("FP16 layers",i+1,flush=True)
        norm = LlamaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=device,dtype=torch.float16)
        norm.weight.copy_(half("model.norm.weight"))
        last = norm(hidden[:,-1])
        vectors = linear(torch.relu(linear(last,"model.text_hidden_fcs.0.0")),"model.text_hidden_fcs.0.2")
        grams = linear(vectors,"mass_head").flatten()
        logits = F.linear(last, half("lm_head.weight"))
        ids = logits.argmax(dim=-1).cpu().tolist()
        scores = torch.topk(logits.float(),2,dim=-1).values.cpu().tolist()
        rows = [{"id":r["id"],"next_token":t,"grams":g,"top2_logit_margin":float(s[0]-s[1])}
                for r,t,g,s in zip(prepared["samples"],ids,grams.cpu().tolist(),scores,strict=True)]
    write(VERIFICATION/"readout.json",{"torch":torch.__version__,"device":str(device),"rows":rows,
                                        "inputs_sha256":digest(VERIFICATION/"inputs.json")})


def compare():
    from transformers import LlamaTokenizer
    tokenizer = LlamaTokenizer.from_pretrained(WEIGHTS, local_files_only=True, legacy=True)
    original = read(VERIFICATION/"readout.json")["rows"]
    other = [json.loads(s) for s in (OUT/"predictions.jsonl").read_text().splitlines()]
    results = []
    for row in original:
        q, = [s for s in other if s["dataset"]=="dfood" and s["id"]==row["id"] and s["view"]=="original"]
        word = tokenizer.convert_ids_to_tokens(row["next_token"])
        results.append({"id":row["id"], "original_fp16":row, "next_token_string_fp16":word,
                        "mlx8":q, "same_next_token":word == q["next_token"],
                        "absolute_gram_difference":abs(row["grams"] - q["grams"])})
    write(VERIFICATION/"comparison.json",{"rows":results, "same_next_tokens":sum(x["same_next_token"] for x in results),
                                          "max_gram_difference":max(x["absolute_gram_difference"] for x in results)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","forward","compare"))
    args=parser.parse_args()
    torch.set_num_threads(3)
    {"prepare":prepare,"forward":forward,"compare":compare}[args.stage]()
