"""Evaluate few-shot regional dish retrieval and explicit open-set rejection."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as vision

from evaluate_regional_dishes import summarize
from foodcal.chinese_portions import DINO_SHA
from foodcal.regional import CLIP, MENU, RegionalScorer, read, rank
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_regional_dishes_v2 import CONTROLS, DATA, LEGACY

OUT = ROOT / "runs/regional_dishes_v2"
DESCRIPTIONS = {
    "虾饺": "半透明虾饺，蒸点心，水晶饺皮包虾仁",
    "烧卖": "烧卖，开放口的皱皮蒸饺，顶部露出肉馅或糯米",
    "叉烧包": "叉烧包，白色松软蒸面包中包着红色叉烧猪肉馅",
    "奶黄包": "奶黄包，奶皇包，白色圆形蒸包含黄色蛋奶馅",
    "糯米鸡": "荷叶糯米鸡，打开荷叶可见糯米饭与鸡肉",
    "小笼包": "小笼汤包，蒸笼里的包子形薄皮汤包，顶部有褶皱",
    "生煎包": "上海生煎馒头，底面金黄焦脆的圆形包子，表面有芝麻葱花",
    "肠粉": "广式蒸肠粉，光滑的白色米浆卷，常有深色酱汁",
    "萝卜糕": "萝卜糕，方形白色咸糕，常见切片煎至金黄",
    "芋头糕": "芋头糕，芋泥和小芋头块的浅灰紫色方形咸糕",
    "马蹄糕": "马蹄糕，半透明琥珀色荸荠糕，常呈方块",
    "蛋挞": "蛋挞，酥皮小圆杯里有光亮黄色奶蛋馅",
    "菠萝包": "港式菠萝包，圆形甜面包的金黄酥皮表面有龟裂纹",
    "咖喱鱼蛋": "咖喱鱼蛋，黄色咖喱汁中的圆鱼丸，街边串串",
    "干炒牛河": "干炒牛河，深色油亮的宽扁河粉与片状牛肉、豆芽炒在一起",
    "云吞面": "云吞面，碗里的细蛋面配小馄饨，广东竹升面",
    "皮蛋瘦肉粥": "皮蛋瘦肉粥，稠米粥中有深色皮蛋块和细瘦肉",
    "扬州炒饭": "扬州炒饭，粒粒分明的米饭、蛋碎、彩色丁料与虾仁",
    "麻婆豆腐": "麻婆豆腐，白嫩豆腐切小方块浸在红辣油酱汁里，边上有肉末",
    "宫保鸡丁": "宫保鸡丁，小块鸡肉与干红辣椒和整颗花生炒在一起",
    "回锅肉": "川菜回锅肉，带肥瘦层次的片状猪肉与青蒜辣椒同炒",
    "鱼香肉丝": "鱼香肉丝，红棕色浆汁炒细肉丝、木耳和笋丝",
    "西红柿炒鸡蛋": "番茄炒鸡蛋，红色番茄块和金黄色打散炒鸡蛋块",
    "肉圆（台湾小吃）": "台湾肉圆，淀粉糊做成半透明大圆团，露出肉馅，通常淋甜咸酱",
    "牛肉面": "牛肉面，有牛肉块或牛肉片的面条和面汤",
    "卤肉饭": "台湾卤肉饭，白米饭上盖着深褐色卤猪肉碎和卤汁",
    "火鸡肉饭": "嘉义火鸡肉饭，白米饭上铺浅色火鸡肉丝，淋油葱汁",
    "蚵仔煎": "蚵仔煎，薄蛋饼夹牡蛎和青菜，常有粉色蘸酱",
    "臭豆腐": "臭豆腐，粗糙多孔的油炸豆腐块配酸泡菜，或卤制臭豆腐",
    "三杯鸡": "台湾三杯鸡，深棕色酱汁裹鸡肉块，蒜头和九层塔",
    "盐酥鸡": "台湾盐酥鸡，香酥的小块炸鸡和炸九层塔，常装在纸袋",
    "棺材板": "台南棺材板，厚片吐司炸成金黄色盒子，内有白酱馅",
    "胡椒饼": "台湾胡椒饼，表皮金黄圆形炉烤肉包，上有芝麻",
    "大肠包小肠": "大肠包小肠，白色糯米肠切开夹一根红棕色烤香肠",
    "刈包": "台湾刈包，白色半月形蒸面皮夹大片卤肉与花生粉",
    "铁蛋": "台湾铁蛋，表面深褐发黑的紧实小颗卤蛋",
    "葱油饼": "葱油饼，有葱花的圆形金黄煎面饼，薄而有层次",
    "锅贴": "锅贴，细长的煎饺，底面金黄，侧面是浅色褶皱饺皮",
    "春卷": "春卷，长条状薄皮食物卷，常油炸呈金黄色",
    "粽子": "粽子，绿色或褐色粽叶包裹三角形糯米团",
    "珍珠奶茶": "珍珠奶茶，杯装浅棕色奶茶，杯底有黑色圆形粉圆",
    "凤梨酥": "台湾凤梨酥，小块方形金黄糕点，掰开可见果馅",
    "太阳饼": "台中太阳饼，多层酥皮的白黄色扁圆甜饼",
    "车轮饼": "车轮饼，圆柱形厚烤面饼，夹红豆或奶油",
    "蛋黄酥": "蛋黄酥，圆形烤酥皮内有红豆馅包橙色咸蛋黄",
    "芋圆": "芋圆，糯弹的紫灰色小块或橙色番薯圆，搭配甜汤",
    "汤圆": "汤圆，甜汤中的圆形软糯团，常为白色，内含甜馅",
    "冰糖葫芦": "冰糖葫芦，红色山楂果在竹签上成串，外层糖壳透明",
    "芒果刨冰": "芒果刨冰，碗里冰屑上堆着黄色芒果块和芒果酱",
    "麻糬": "麻糬，光滑或裹粉的软糯米团，可包红豆、花生馅",
    "北京烤鸭": "北京烤鸭，亮棕色脆鸭皮和切片鸭肉，可配薄面皮",
    "糖醋排骨": "糖醋排骨，切成小节的猪肋排和红棕色糖醋酱",
}
LEGACY_CONTROLS = {
    "Mashed potatoes":"土豆泥","French fries":"炸薯条","Tiramisu":"提拉米苏",
    "Chocolate cakes":"巧克力蛋糕","Fish and chips":"炸鱼薯条","Hot dogs":"热狗",
    "Macarons":"马卡龙","Spaghetti alla carbonara":"奶油意大利面",
}
OOD_LABELS = CONTROLS | LEGACY_CONTROLS
# Ranking weights for named description, image crop and image-only few-shot similarities.
RANKING = (
    ("old", 0., 0., 0., 0.),
    ("description", .55, 0., 0., 0.),
    ("desc_crop", .55, .5, 0., 0.),
    ("desc_clip", .55, .5, .35, 0.),
    ("desc_dino", .55, .5, 0., .35),
    ("desc_both", .55, .5, .2, .2),
    ("dino", 0., 0., 0., .45),
    ("clip", 0., 0., .45, 0.),
)
MARGINS = (0., 1., 2., 3., 4.)
OOD_GAPS = (None, -2., 0., 2., 4.)


@torch.inference_mode()
def projection(model, tokenizer, texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    vectors = model.text_model(**inputs).last_hidden_state
    return F.normalize(model.text_projection(vectors[:,0]), dim=-1)


def center_crop(image):
    w,h=image.size
    return image.crop((round(w*.10),round(h*.10),round(w*.90),round(h*.90)))


class Encoders:
    def __init__(self, device):
        import cv2
        from transformers import Dinov2Model
        cv2.setNumThreads(3)
        self.scorer=RegionalScorer(device)
        names=[r["name"] for r in self.scorer.dishes]
        if set(names)!=set(DESCRIPTIONS):
            raise ValueError("Visual descriptions do not cover the menu exactly")
        self.dinodir=ROOT/"models/dinov2-small"
        if digest_file(self.dinodir/"model.safetensors")!=DINO_SHA:
            raise ValueError("Incorrect DINOv2 weights")
        self.dino=Dinov2Model.from_pretrained(self.dinodir,local_files_only=True).to(device).eval()
        self.device=device
        control_names=list(OOD_LABELS.values()) + ["一张无食物的照片","饮料","一张普通白米饭的照片"]
        self.text=projection(self.scorer.model,self.scorer.tokenizer,[
            *(f"一张{DESCRIPTIONS[name]}的食物照片。" for name in names),
            *(f"一张{name}的照片。" for name in control_names)])

    @torch.inference_mode()
    def images(self, images):
        model, device = self.scorer.model, self.device
        small=[image.resize((224,224),Image.Resampling.BICUBIC) for image in images]
        crops=[center_crop(image).resize((224,224),Image.Resampling.BICUBIC) for image in images]
        tensor=torch.stack([vision.to_tensor(x) for x in small+crops]).to(device)
        pixels=vision.normalize(tensor,[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
        pooled=model.vision_model(pixel_values=pixels).pooler_output
        projection=F.normalize(model.visual_projection(pooled),dim=-1)
        full,crop=projection.chunk(2)
        clip=100*(full @ self.scorer.text.T)
        desc=100*(projection @ self.text.T)
        dino=vision.normalize(tensor[:len(small)],[.485,.456,.406],[.229,.224,.225]).contiguous()
        dino=F.normalize(self.dino(pixel_values=dino).last_hidden_state[:,0],dim=-1)
        tw=[]
        for image in images:
            rgb=np.asarray(image.resize((299,299),Image.Resampling.BILINEAR),dtype=np.float32)/255
            self.scorer.net.setInput(rgb.transpose(2,0,1)[None])
            probs=self.scorer.net.forward().reshape(-1)
            if probs.shape!=(202,) or not np.isfinite(probs).all() or not np.isclose(probs.sum(),1,atol=1e-4):
                raise ValueError("Taiwanese model output does not match its graph")
            tw.append([float(probs[columns].sum()) for columns in self.scorer.columns])
        out = [clip, *desc.chunk(2), full, crop, dino]
        output={k:v.float().cpu().numpy() for k,v in zip(("clip","desc","crop","clip_image","clip_crop","dino_image"),out,strict=True)}
        output["tw"]=np.asarray(tw,dtype=np.float32)
        if not all(np.isfinite(v).all() for v in output.values()):
            raise ValueError("An encoder returned invalid values")
        return output


def collection():
    manifest=DATA/"photos.json"
    if read(DATA/"source.json")["manifest_sha256"]!=digest_file(manifest):
        raise ValueError("Second study manifest changed")
    legacy=read(LEGACY/"photos.json")
    new=read(manifest)
    for key in ("page","original_sha1"):
        if {r[key] for r in new}&{r[key] for r in legacy}:
            raise ValueError("A previous photo appears in the prospective source")
    splits = {
        "support": [r for r in new if r["split"]=="support"] + [
            {**r,"artist_group":"legacy/"+r["artist"].casefold()} for r in legacy if r["split"]=="development"],
        "development":[r for r in new if r["split"]=="development"],
        "prospective":[r for r in new if r["split"]=="prospective"],
    }
    identifiers=lambda rows:{r[k].casefold() for r in rows for k in ("artist","uploaded_by")}
    if identifiers(legacy)&identifiers(new):
        raise ValueError("A previous photographer appears in the second study")
    for a,b in (("support","development"),("support","prospective"),("development","prospective")):
        if identifiers(splits[a])&identifiers(splits[b]):
            raise ValueError("Photographer crosses second study groups")
    return splits


def protocol():
    return {
        "version":2,"manifest":digest_file(DATA/"photos.json"),"collection":digest_file(DATA/"source.json"),
        "legacy":digest_file(LEGACY/"photos.json"),"menu":digest_file(MENU),"code":digest_file(Path(__file__)),
        "architecture":digest_file(ROOT/"foodcal/regional.py"),"clip_vocab":digest_file(CLIP/"vocab.txt"),
        "ranking":[list(r) for r in RANKING],"margins":list(MARGINS),"ood_gaps":list(OOD_GAPS),
        "description":"Single dominant dish among the 52-menu vocabulary. Exact baseline uses the old deployed model with "
                      "strength 3 and margin 2. Frozen visual encoders compare recipe descriptions, a central crop and image retrieval. "
                      "Similarities are normalized relative to other adequately supported classes. No prior held-out data used.",
        "decision":"Select on development only. Require >=40 in-menu, >=12 dishes, >=25 controls in both roles. Top-3 accepted precision "
                   "at least 70%, in-menu recall increase >=5 percentage points, dish-balanced recall no lower than baseline, "
                   "false acceptance <= min(30%, baseline+3 percentage points) on both. Pick eligible arm by macro and then pooled recall. "
                   "Confirm the single locked arm on prospective photographers. Results reported with group bootstrap intervals, no tuning on prospective.",
    }


def encode(roles,splits,device):
    model=None
    for role in roles:
        out=OUT/(role+"_features.npz")
        rows=splits[role]
        if out.exists():
            with np.load(out) as prior:
                if prior["protocol"].item()!=digest_file(OUT/"protocol.json") or list(prior["pages"])!=[r["page"] for r in rows]:
                    raise ValueError("Cached feature population changed")
            continue
        if not rows:
            raise ValueError("Missing photos for "+role)
        if model is None:
            model=Encoders(device)
        outputs=[]
        for offset in range(0,len(rows),4):
            images=[]
            for row in rows[offset:offset+4]:
                path=ROOT/row["path"]
                if digest_file(path)!=row["sha256"]:
                    raise ValueError("Recorded photo changed")
                with Image.open(path) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
            outputs.append(model.images(images))
            if offset%40==0:
                print(role,offset+len(images),"/",len(rows),flush=True)
        np.savez_compressed(out,protocol=digest_file(OUT/"protocol.json"),device=device,pages=[r["page"] for r in rows],
                            **{key:np.concatenate([x[key] for x in outputs]) for key in outputs[0]})


def support_scores(query, support, labels, groups, classes):
    affinity=query@support.T
    scores=np.full((len(query),classes),np.nan)
    for i in range(classes):
        ids=np.flatnonzero(labels==i)
        if len(set(groups[ids]))<2:
            continue
        norms=np.stack([affinity[:,ids[groups[ids]==g]].max(axis=1) for g in sorted(set(groups[ids]))], axis=1)
        nearest=np.sort(norms,axis=1)[:,-min(3,norms.shape[1]):]
        scores[:,i]=.35*nearest.mean(axis=1)+.65*nearest[:,-1]
    centered=scores-np.nanmedian(scores,axis=1,keepdims=True)
    return np.clip(np.nan_to_num(centered),-.12,.18)*100


def components(role,splits):
    current=dict(np.load(OUT/(role+"_features.npz")))
    support=dict(np.load(OUT/"support_features.npz"))
    labels={r["name"]:i for i,r in enumerate(read(MENU))}
    rows=splits[role]
    known=len(labels)
    sup=splits["support"]
    classes=np.array([labels.get(r["dish"],-1) for r in sup])
    srcgroups=np.array([r["artist_group"] for r in sup])
    # Similarities exclude all prior test photos and current evaluation photographers.
    clip= support_scores(current["clip_image"],support["clip_image"],classes,srcgroups,known)
    dino= support_scores(current["dino_image"],support["dino_image"],classes,srcgroups,known)
    return (current,clip,dino),np.array([labels.get(r["dish"],-1) for r in rows]),known


def decisions(features, spec, margin, gap, known):
    name,desc_weight,crop_weight,clip_weight,dino_weight=spec
    r,clip,dino=features
    # No truth labels are inputs to either score. Baseline uses the established fusion exactly.
    if name=="old" and gap is None:
        ranked=[rank(c,t,3) for c,t in zip(r["clip"],r["tw"],strict=True)]
        return np.array([r[0] for r in ranked]),np.array([r[1]>=margin for r in ranked])
    desc=(1-crop_weight)*r["desc"]+crop_weight*r["crop"]
    scores=(1-desc_weight)*r["clip"] + desc_weight*desc[:,:known] + 3*np.log1p(10*r["tw"])
    scores=scores+clip_weight*clip+dino_weight*dino
    order=np.argsort(-scores,axis=1,kind="stable")[:,:3]
    top=np.take_along_axis(scores,order,axis=1)
    active=(top[:,0]-top[:,1]>=margin)
    if gap is not None:
        active &= top[:,0]-desc[:,known:].max(axis=1)>=gap
    return order,active


def metrics(actual, guesses, shown):
    return summarize([(None if x<0 else int(x),list(y),bool(z)) for x,y,z in zip(actual,guesses,shown,strict=True)])


def gate(result, old):
    limit=min(.30,old["out_of_menu_accept"]+.03) if old["out_of_menu_accept"] is not None else 0
    return bool(result["in_menu"]>=40 and result["dishes"]>=12 and result["controls"]>=25
                and result["precision3_given_suggestion"]>=.70
                and result["recall3"]>=old["recall3"]+.05
                and result["macro_recall3"]>=old["macro_recall3"]
                and result["out_of_menu_accept"]<=limit)


def compare(role,splits):
    features,y,known=components(role,splits)
    old_order,old_show=decisions(features,RANKING[0],2,None,known)
    old=metrics(y,old_order,old_show)
    plan_hash=digest_file(OUT/"protocol.json")
    if role=="development":
        results=[]
        for spec,margin,gap in product(RANKING,MARGINS,OOD_GAPS):
            order,show=decisions(features,spec,margin,gap,known)
            result=metrics(y,order,show)
            results.append({"ranking":list(spec),"margin":margin,"gap":gap,
                            "metrics":result,"qualified":gate(result,old)})
        def result_key(row):
            m=row["metrics"]
            return (row["qualified"],m["macro_recall3"],m["recall3"],m["precision3_given_suggestion"])
        best=max(results,key=result_key)
        write_json(OUT/"development.json",{"baseline":old,"arms":results})
        if not best["qualified"]:
            # A failed point is documented, and cannot be selected later from prospective metrics.
            best=max((row for row in results if row["metrics"]["precision3_given_suggestion"]>=.70
                      and row["metrics"]["out_of_menu_accept"] is not None and row["metrics"]["out_of_menu_accept"]<=.30),
                     key=result_key,default=best)
        locked={**best,"protocol":plan_hash,"dev_baseline":old,"device":features[0]["device"].item()}
        write_json(OUT/"locked.json",locked)
        print("Development",old,locked,flush=True)
        return
    locked=read(OUT/"locked.json")
    if locked["protocol"]!=plan_hash or locked["device"]!=features[0]["device"].item():
        raise ValueError("Development choice no longer corresponds to the locked protocol")
    order,show=decisions(features,locked["ranking"],locked["margin"],locked["gap"],known)
    result=metrics(y,order,show)
    rows=splits[role]
    names=[dish["name"] for dish in read(MENU)]
    def hits(order,show):
        return ((order==y[:,None]).any(axis=1) & show).astype(int)
    delta=hits(order,show)-hits(old_order,old_show)
    menu=y>=0
    groups=np.array([row["artist_group"] for row in rows])[menu]
    values=delta[menu]
    units=np.array([(values[groups==g].sum(),(groups==g).sum()) for g in np.unique(groups)])
    rng=np.random.default_rng(42)
    draws=units[rng.integers(0,len(units),size=(5000,len(units)))].sum(axis=1)
    ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
    output={"baseline":old,"selected":result,"accepted":locked["qualified"] and gate(result,old),
            "recall3_delta_photographer_bootstrap_95":ci,"lock_sha256":digest_file(OUT/"locked.json"),
            "photos":[{"page":row["page"],"artist_group":row["artist_group"],"dish":row["dish"],
                      "control":row["category"] if not row["dish"] else None,
                      "baseline":[names[i] for i in old_order[j]] if old_show[j] else [],
                      "selected":[names[i] for i in order[j]] if show[j] else []} for j,row in enumerate(rows)]}
    write_json(OUT/"prospective.json",output)
    print(role,{key:value for key,value in output.items() if key!="photos"},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","development","prospective"))
    parser.add_argument("--device",default="mps",choices=("cpu","mps"))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    splits=collection()
    torch.set_num_threads(4)
    lock=OUT/"protocol.json"
    if args.stage=="plan":
        if lock.exists():
            raise ValueError("Protocol is already locked")
        write_json(lock,protocol())
        print({role:dict(Counter("menu" if r["dish"] else "control" for r in rows)) for role,rows in splits.items()})
        return
    if read(lock)!=protocol():
        raise ValueError("Protocol or source hashes differ")
    if args.stage=="prospective" and (not (OUT/"locked.json").is_file() or (OUT/"prospective.json").exists()):
        raise ValueError("Lock one development choice, then score the prospective set once")
    start=monotonic()
    encode(("support","development") if args.stage=="development" else ("prospective",),splits,args.device)
    compare(args.stage,splits)
    print("Seconds:",round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()
