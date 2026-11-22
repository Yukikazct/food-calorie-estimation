"""Run the released FoodLMM ingredient mass head on a confirmed food name on Apple Silicon.

The language portion uses MLX Llama, with 8-bit weights for this research replay.
Segmentation and other nutrient heads are independent of the gram readout.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/direct_mass_models_v1/foodlmm'
HUB = 'Yueha0/FoodLMM-Chat'
REVISION = 'a349a7fb973a6064bb096406ec95bb1a2584759a'
VISION_REVISION = '32bd64288804d66eefd0ccbe215aa642df71cc41'
LANGUAGE_FILES = {
    'added_tokens.json':'d5d04280d5f318d40f6ce29bd336c771d83620193fbfd19b6fa30b95600534bc',
    'config.json':'1f8d6a06d4728b3ef74ff3d6cb85cb8cef52119906f45130a94515f86455d5f0',
    'pytorch_model.bin.index.json':'6aea2f474bc0d346498641d6734e5d1b8a14c0de3008abbd8f8399b92328f7a2',
    'pytorch_model-00001-of-00002.bin':'4a21b52bc2a40020471fc763db9dfd04c70cc7139dc51f9b9b6ff038f60d688e',
    'pytorch_model-00002-of-00002.bin':'43b740fdc9e2687663133e47c95ec36cf7bb189e9042c11851772bad28c735b9',
    'special_tokens_map.json':'2ea88203b955648951a454e73a73967ff77ba4e79ae8ceb4400d4ab2cb040777',
    'tokenizer.model':'9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347',
    'tokenizer_config.json':'3adce06dac8ad53daf11d04b497d995b82a84c355b802ef4e425b1fba1cd3b21',
}
VISION_FILES = {
    'config.json':'8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a',
    'preprocessor_config.json':'910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd',
    'model.safetensors':'a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb',
}
SYSTEM = ("A chat between a curious human and an artificial intelligence assistant specialized in food and nutrition topics. "
          "The assistant gives helpful, detailed, and polite answers to the human's questions.")
QUESTION = "For the {name} in this dish, can you detail the calorie, fat, carbohydrate, and protein content?"
ANSWER = "\n\t{name} (about [MASS1] grams):"
PROBE = "From the image, what are the ingredients and the weight of each ingredient in this dish?"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def store(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def prepare(endpoint):
    from huggingface_hub import hf_hub_download
    for repo, revision, folder, files in (
        (HUB, REVISION, OUT/'weights', LANGUAGE_FILES),
        ('openai/clip-vit-large-patch14', VISION_REVISION, OUT/'clip', VISION_FILES),
    ):
        for name, expected in files.items():
            path = folder/name
            if path.exists() and digest(path) == expected:
                continue
            hf_hub_download(repo, name, revision=revision, local_dir=folder, endpoint=endpoint, force_download=True)
            if digest(path) != expected:
                raise ValueError('Downloaded checkpoint file does not match its pinned digest: '+name)
    print('Verified the published language and vision assets.')


def freeze():
    rice = read(ROOT/'runs/open_rice_weighed_v1/protocol.json')
    qwen = read(OUT.parent/'vlm/protocol.json')
    rows = []
    english = {v:k for k,v in qwen['ecust_names'].items()}
    english.update({'麻花':'fried dough twist','猕猴桃':'kiwi fruit'})
    for r in rice['sample']:
        if r['rice_grams'] <= 0:
            continue
        rows.append({'id':r['image'], 'dataset':'dfood', 'partition':r['role'], 'group':r['participant'],
                     'meal':r['meal'], 'path':'data/raw/dfood_tj_v3/portion_food_v1/photos/'+r['image']+'.png',
                     'sha256':r['image_sha256'], 'target':'rice','known_dish':'米饭'})
    for r in qwen['sample']:
        if r['source'] != 'ecust':
            continue
        for name in r['names']:
            rows.append({'id':r['id'],'dataset':'ecust','partition':'test','group':r['cluster'],
                         'meal':r['group'], 'path':r['path'], 'sha256':r['image_sha256'],
                         'target':english[name], 'known_dish':name})
    protocol = {'upstream_model':HUB,'revision':REVISION,'clip_revision':VISION_REVISION,
                'implementation':'FP16 CLIP-L/14 penultimate patches, linear projector, MLX Llama with 8-bit group-64 language matrices; original projected mass regression head. No target fitting.',
                'system':SYSTEM,'question':QUESTION,'assistant_prefix':ANSWER,'free_prompt':PROBE,
                'method':'Conditioned arm provides one true food name, teacher-forces the first mass marker in the author training answer format and reads its preceding hidden state. It does not test detection. Greedy unconditioned transcripts are stored on a fixed subset as an additional end-to-end probe.',
                'views':'Ordinary image, author demo default resize then CLIP mean/std and center crop. For DFood also run the frozen located plate ellipse (removes peripheral scale readouts); never read scale values or give weights to the language model.',
                'sampling':'All positive meals of the fixed 130-meal DFood audit; one frame per meal. All distinct target items from the frozen ECUST VLM cohort. Same independent groups and training-only baseline. No tuning on any of these rows.',
                'metrics':'Coverage, dish and group-balanced MAE, P90 absolute error, true and predicted means, signed bias. Compare same rows with same-food training median and available local estimates. No default deployment without independent evidence beating the simple baseline.',
                'samples':rows}
    path = OUT/'protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Experiment protocol changed')
    store(path, protocol)
    return rows


def convert(wait_minutes=0):
    import mlx.core as mx
    import torch
    from safetensors.torch import save_file
    weights = OUT/'weights'
    dest = OUT/'mlx8'
    dest.mkdir(exist_ok=True)
    index = read(weights/'pytorch_model.bin.index.json')['weight_map']
    config = read(weights/'config.json')
    full = {}
    used = set()
    for n, source in enumerate(sorted(set(index.values()))):
        path = weights/source
        deadline = time.monotonic() + wait_minutes * 60
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        if digest(path) != LANGUAGE_FILES[source]:
            raise ValueError('Unexpected checkpoint SHA-256')
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        chunk, part, size = {}, 0, 0
        def flush():
            nonlocal part, size
            if chunk:
                mx.save_safetensors(str(dest/f'model-{n+1}-{part:02d}.safetensors'), chunk)
                chunk.clear()
                part += 1
                size = 0
        for k, tensor in state.items():
            if index.get(k) != source:
                raise ValueError('Shard index mismatch')
            if k.startswith(('model.visual_model.', 'calorie_head.', 'fat_head.', 'protein_head.', 'carb_head.',
                             'total_calorie_head.', 'total_fat_head.', 'total_protein_head.', 'total_carb_head.')):
                continue
            if k.startswith(('model.mm_projector.', 'model.text_hidden_fcs.', 'mass_head.', 'total_mass_head.')):
                full[k] = tensor.detach().clone()
                continue
            if k.endswith('rotary_emb.inv_freq'):
                continue
            if not k.startswith(('model.layers.', 'model.norm.', 'model.embed_tokens.', 'lm_head.')):
                raise ValueError('Unexpected language tensor '+k)
            a = mx.array(tensor.to(torch.float16).numpy())
            if a.ndim == 2:
                q, s, b = mx.quantize(a, group_size=64, bits=8)
                mx.eval(q, s, b)
                chunk[k] = q
                chunk[k.removesuffix('weight')+'scales'] = s
                chunk[k.removesuffix('weight')+'biases'] = b
                size += q.nbytes+s.nbytes+b.nbytes
            else:
                chunk[k] = a
                size += a.nbytes
            used.add(k)
            if size >= 500_000_000: flush()
        flush()
        print('Converted verified shard', source, flush=True)
    if len(used) != 32*9+3 or len(full)!=10:
        raise ValueError(f'Unexpected weight coverage {len(used)} language, {len(full)} projector/readout')
    save_file(full, str(OUT/'projections.safetensors'))
    config.update(model_type='llama', quantization={'group_size':64, 'bits':8})
    store(dest/'config.json',config)
    print('Verified and converted',len(used),'language tensors and',len(full),'readout tensors',flush=True)


def feature_path(row, view):
    key = row['sha256'] + '-' + view
    return OUT/'clip_features'/(key+'.npy')


def reference_image(image, view, row):
    if view == 'plate':
        from foodcal.chinese_portions import plate_image
        cache = ROOT/'runs/chinese_portion_study_v1/features'/(row['id']+'.npz')
        with np.load(cache,allow_pickle=False) as f:
            if str(f['source_sha']) != row['sha256']: raise ValueError('Plate/source mismatch')
            box = f['plate']
        return plate_image(image,box) if len(box)==4 else None
    width, height = image.size
    ratio = max(width,height)/min(width,height)
    shorter = int(min(800/ratio,400,min(width,height)))
    longer = int(shorter*ratio)
    return image.resize((shorter,longer) if height>width else (longer,shorter))


def load_vision():
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModel
    clip = OUT/'clip'
    if any(digest(clip/name) != expected for name, expected in VISION_FILES.items()):
        raise ValueError('CLIP source mismatch')
    model, load_info = CLIPVisionModel.from_pretrained(clip,local_files_only=True,dtype=torch.float16,output_loading_info=True)
    if load_info['missing_keys'] or load_info['mismatched_keys']:
        raise ValueError('Incomplete CLIP state')
    return model.eval().to('mps'), CLIPImageProcessor.from_pretrained(clip, local_files_only=True)


def image_patches(image, model, processor):
    import torch
    pixels = processor(images=image, return_tensors='pt').pixel_values
    with torch.inference_mode():
        patches = model(pixel_values=pixels.to('mps', dtype=torch.float16),
                        output_hidden_states=True).hidden_states[-2][:, 1:]
    result = patches.cpu().float().numpy().astype('float16')
    if result.shape != (1, 256, 1024) or not np.isfinite(result).all():
        raise ValueError('Invalid CLIP grid')
    return result


def features(rows):
    model, processor = load_vision()
    (OUT/'clip_features').mkdir(exist_ok=True)
    for r in rows:
        path = ROOT/r['path']
        if digest(path) != r['sha256']: raise ValueError('Source image changed')
        for view in views(r):
            dst = feature_path(r,view)
            if dst.exists(): continue
            with Image.open(path) as image:
                photo = reference_image(ImageOps.exif_transpose(image).convert('RGB'),view,r)
            if photo is None: continue
            np.save(dst,image_patches(photo, model, processor))
    print('CLIP features available',len(list((OUT/'clip_features').glob('*.npy'))),flush=True)


def views(row):
    return ('original','plate') if row['dataset']=='dfood' else ('original',)


def external_rows():
    path = OUT.parent/'vlm/nutrition5k_new_side/shared_rows.json'
    source = read(path)
    rows = [{'id':r['id'], 'dataset':'nutrition5k_side', 'partition':'official_test', 'group':r['group'],
             'meal':r['id'], 'path':r['path'], 'sha256':r['image_sha256'], 'target':r['source_food'],
             'known_dish':r['name_zh']} for r in source]
    doc = {'cohort_sha256':digest(path),'sample':rows, 'conditions':'Same prompt and language weights as the main replay. A single named ingredient on these official held-out side frames. Nutrition5k was a FoodLMM training source.'}
    frozen = OUT/'side_protocol.json'
    if frozen.exists() and read(frozen)!=doc: raise ValueError('Side-view cohort changed')
    store(frozen,doc)
    return rows


class Readout:
    def __init__(self):
        import mlx.core as mx
        import torch
        from mlx_lm.utils import load_model
        from safetensors.torch import load_file
        from transformers import LlamaTokenizer
        self.lm, _ = load_model(OUT/'mlx8',lazy=True)
        self.tokenizer = LlamaTokenizer.from_pretrained(OUT/'weights',local_files_only=True,legacy=True)
        self.marker = self.tokenizer.convert_tokens_to_ids('[MASS1]')
        self.mass_tokens = {self.tokenizer.convert_tokens_to_ids(f'[MASS{i}]') for i in range(1,21)}
        self.weights = {k:mx.array(v.to(torch.float16).numpy()) for k,v in load_file(str(OUT/'projections.safetensors')).items()}
        if self.marker < 32000: raise ValueError('Missing mass marker')
        self.mx = mx

    def linear(self,x,stem):
        return x @ self.weights[stem+'.weight'].T + self.weights[stem+'.bias']

    def grams(self, h, head='mass_head'):
        z = self.mx.maximum(self.linear(h,'model.text_hidden_fcs.0.0'),0)
        z = self.linear(z,'model.text_hidden_fcs.0.2')
        return float(self.linear(z,head).item())

    def inputs(self, clip, question, answer=''):
        mx = self.mx
        # The upstream evaluation collator wraps the image token. The interactive
        # demo tokenizes its conversation directly and omits these two markers.
        before = self.tokenizer(SYSTEM+' USER: '+('<im_start>' if answer else '')).input_ids
        text = ('<im_end>' if answer else '')+'\n'+question+' ASSISTANT:'+(' '+answer if answer else '')
        after = self.tokenizer(text).input_ids[1:]
        if answer:
            marker_index = after.index(self.marker)
            after = after[:marker_index]
        project = self.linear(mx.array(clip),'model.mm_projector')
        return mx.concatenate([self.lm.model.embed_tokens(mx.array([before])),project,
                               self.lm.model.embed_tokens(mx.array([after]))],axis=1)

    def conditioned(self, clip, name):
        h = self.lm.model(None,input_embeddings=self.inputs(clip,QUESTION.format(name=name),ANSWER.format(name=name)))[:,-1]
        logits = self.lm.lm_head(h)
        return self.grams(h), int(self.mx.argmax(logits,axis=-1).item())

    def free(self, clip, max_tokens):
        mx = self.mx
        cache = self.lm.make_cache()
        h = self.lm.model(None,cache=cache,input_embeddings=self.inputs(clip,PROBE))[:,-1]
        tokens, predictions = [], []
        for i in range(max_tokens):
            tok=int(mx.argmax(self.lm.lm_head(h),axis=-1).item())
            if tok in self.mass_tokens:
                predictions.append({'token_position':i, 'marker':self.tokenizer.convert_ids_to_tokens(tok),'grams':self.grams(h)})
            tokens.append(tok)
            if tok==self.tokenizer.eos_token_id: break
            h = self.lm.model(mx.array([[tok]]),cache=cache)[:,-1]
        return {'text':self.tokenizer.decode(tokens,skip_special_tokens=False),'mass_tokens':predictions,
                'generated_tokens':len(tokens),'ended_at_eos':tokens[-1] == self.tokenizer.eos_token_id}


def predict_photo(path, name):
    import torch
    if name is not None and (not name.strip() or len(name) > 100 or any(c in name for c in '[]<>\r\n')):
        raise ValueError('请输入照片中已确认的一道菜的英文名称。')
    with Image.open(path) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError('请选择不超过 2000 万像素的照片。')
        image = reference_image(ImageOps.exif_transpose(source).convert('RGB'), 'original', None)
    model, processor = load_vision()
    patches = image_patches(image, model, processor)
    del model, processor
    torch.mps.empty_cache()
    reader = Readout()
    if name is None:
        result = reader.free(patches, 128)
        generated = iter(result['mass_tokens'])
        def fill_marker(match):
            token = next(generated)
            if match.group() != token['marker']:
                raise ValueError('Generated text and regression markers disagree.')
            return f"{token['grams']:.1f}"
        transcript = re.sub(r'\[MASS\d+\]', fill_marker, result['text'])
        if next(generated, None) is not None:
            raise ValueError('Missing regression marker in decoded transcript.')
        print(json.dumps({'model':HUB,'revision':REVISION,'transcript_with_model_grams':transcript,
                          **result,'mass_is_measured':False,
                          'note':'食物名称由模型生成，克数取自对应的质量回归头。请核对菜名；回答最多生成 128 个 token。'},
                         ensure_ascii=False, indent=2, allow_nan=False))
        return
    grams, token = reader.conditioned(patches, name.strip())
    if not np.isfinite(grams):
        raise ValueError('FoodLMM 未给出有限的质量头输出。')
    print(json.dumps({'model':HUB, 'revision':REVISION, 'food_name':name.strip(),
                      'forced_prefix_head_grams':grams,
                      'next_token':reader.tokenizer.convert_ids_to_tokens(token),
                      'marker_would_be_generated':token in reader.mass_tokens,
                      'mass_is_measured':False,
                      'note':'已给定菜名及回答前缀。这是质量回归头的研究读数，准确度需结合来源核对。'},
                     ensure_ascii=False, indent=2))


def replay(rows):
    reader = Readout()
    journal = OUT/'predictions.jsonl'
    completed = {(r['dataset'],r['id'],r['target'],r['view']) for r in
                 (json.loads(l) for l in journal.read_text().splitlines())} if journal.exists() else set()
    with journal.open('a') as stream:
        for i,r in enumerate(rows):
            for view in views(r):
                if (r['dataset'],r['id'],r['target'],view) in completed:continue
                path = feature_path(r,view)
                if not path.exists(): raise ValueError('Image descriptor absent: '+str(path))
                clip = np.load(path,allow_pickle=False)
                g, token = reader.conditioned(clip,r['target'])
                public={'dataset':r['dataset'],'id':r['id'],'target':r['target'],'view':view,
                        'grams':g,'next_token':reader.tokenizer.convert_ids_to_tokens(token),'marker_would_be_generated':token in reader.mass_tokens}
                stream.write(json.dumps(public,ensure_ascii=False,allow_nan=False)+'\n')
                stream.flush()
            if i%15==0: print(i+1,'/',len(rows),flush=True)
    sample = [r for r in rows if r['dataset']=='dfood' and r['partition']=='held_out']
    picked = sorted(sample,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:8]
    responses=[]
    for r in picked:
        responses.append({'id':r['id'],**reader.free(np.load(feature_path(r,'original')),128)})
        store(OUT/'free_generation.json',responses)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','plan','convert','features','replay','predict'])
    p.add_argument('--with-side',action='store_true')
    p.add_argument('--wait-minutes', type=int, default=0, help='Allow a pending upstream shard to finish downloading during conversion.')
    p.add_argument('--image', type=Path, help='A meal photograph for single-image research inference.')
    food = p.add_mutually_exclusive_group()
    food.add_argument('--food-name', help='One confirmed English food name in the photograph.')
    food.add_argument('--auto-ingredients', action='store_true', help='Generate ingredient names and read their predicted mass markers.')
    p.add_argument('--endpoint', choices=('https://huggingface.co','https://hf-mirror.com'), default='https://huggingface.co')
    args=p.parse_args()
    if args.stage == 'prepare':
        prepare(args.endpoint)
    elif args.stage == 'predict':
        if not args.image or not (args.food_name or args.auto_ingredients):
            p.error('predict requires --image and either --food-name or --auto-ingredients')
        predict_photo(args.image, args.food_name)
    elif args.stage == 'convert':
        convert(args.wait_minutes)
    else:
        planned=freeze()
        if args.with_side: planned=planned+external_rows()
        if args.stage=='features': features(planned)
        if args.stage=='replay': replay(planned)
