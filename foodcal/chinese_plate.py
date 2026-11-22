"""Local, single-plate DFood-TJ estimates, separate from calorie confirmation."""
import json
import math
from pathlib import Path
from threading import Lock

from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
ENCODERS = {"dino": ("dinov2-small", "model.safetensors", 384),
            "clip": ("chinese-clip-vit-base-patch16", "pytorch_model.bin", 512)}
TASKS = ("total", "portion", "presence")
SUGGESTION_COUNT = 5


def _valid_audit(audit):
    return (type(audit["photos"]) is int and type(audit["located"]) is int
            and 0 < audit["located"] <= audit["photos"] and math.isfinite(audit["mae"]) and audit["mae"] >= 0)


def band(grams, radius):
    if not math.isfinite(grams) or grams <= 0 or not math.isfinite(radius) or radius < 0:
        raise ValueError("中餐份量或校准误差无效")
    return {"grams": round(grams, 1), "range": [round(max(0., grams - radius), 1), round(grams + radius, 1)]}


class ChinesePlateEstimator:
    def __init__(self, directory=ROOT / "models/chinese-plate", device="auto"):
        self.directory = Path(directory)
        self.device = device
        self.config = None
        self.external_validation = {}
        self.encoders = {}
        self.heads = {}
        self.corrections = {}
        self.depth = None
        self.detector = None
        self.lock = Lock()
        self.error = None
        path = self.directory / "config.json"
        if path.is_file():
            try:
                config = json.loads(path.read_text())
                menu = ROOT / "data/chinese_portion_menu.json"
                codes = [f"dfood_{row['id']:03d}" for row in json.loads(menu.read_text())["foods"]]
                if (config["version"] != 1 or config["codes"] != codes
                        or config["menu_sha256"] != file_sha256(menu)
                        or config["extractor_sha256"] != file_sha256(ROOT / "foodcal/chinese_portions.py")
                        or config["head_sha256"] != file_sha256(ROOT / "foodcal/menu_model.py")
                        or not set(config["heads"]) <= set(TASKS)
                        or not set(config["portion_radii"]) <= set(config["references"]) <= set(codes)):
                    raise ValueError("份量模型与菜单或图像处理版本不匹配")
                for name, head in config["heads"].items():
                    if head["encoder"] not in ENCODERS or file_sha256(self.directory/(name+".safetensors")) != head["sha256"]:
                        raise ValueError("中餐份量权重校验失败")
                corrections = {}
                if config["corrections"]:
                    if (config["correction_sha256"] != file_sha256(ROOT / "foodcal/plate_correction.py")
                            or config["relative_depth_sha256"] != file_sha256(ROOT / "foodcal/plate_depth.py")
                            or not set(config["corrections"]) <= ({"total","portion"} & set(config["heads"]))):
                        raise ValueError("份量校正版本不匹配")
                    for task,spec in config["corrections"].items():
                        path = self.directory / (task + "_correction.json")
                        if spec["kind"] not in ("geometry","depth") or file_sha256(path) != spec["sha256"]:
                            raise ValueError("份量校正参数校验失败")
                        corrections[task] = json.loads(path.read_text())
                self.corrections = corrections
                self.config = config
            except (OSError, KeyError, ValueError, TypeError):
                self.error = "中餐单盘模型文件不完整，请检查已导出的权重与菜单。"
        external = self.directory / "external_validation.json"
        if self.config and external.is_file():
            try:
                audit = json.loads(external.read_text())
                if (audit["config_sha256"] == file_sha256(path) and _valid_audit(audit)
                        and 0 <= audit["band_coverage"] <= 1):
                    sample = audit.pop("official_fpb_sample", None)
                    if (sample and _valid_audit(sample) and math.isfinite(sample["median_actual"])
                            and sample["median_actual"] > 0):
                        audit["official_fpb_sample"] = sample
                    self.external_validation = audit
            except (OSError, KeyError, ValueError, TypeError):
                pass

    def info(self):
        config = self.config or {}
        return {"ready": bool(config.get("heads")), "error": self.error, "tasks": list(config.get("heads", {})),
                "validation": config.get("validation", {}), "held_out": config.get("held_out", {}),
                "references": config.get("references", {}), "source": config.get("source"),
                "external_validation": self.external_validation}

    def _load(self):
        if self.detector is not None:
            return
        from safetensors.torch import load_file
        from transformers import ChineseCLIPModel, Dinov2Model
        from .chinese_portions import CLIP_SHA, DINO_SHA, PlateLocator
        from .menu_model import MenuModel
        from .model import resolve_device
        device = resolve_device(self.device)
        digests = {"dino": DINO_SHA, "clip": CLIP_SHA}
        encoders, heads = {}, {}
        for task, spec in self.config["heads"].items():
            encoder = spec["encoder"]
            folder, weights, width = ENCODERS[encoder]
            if encoder not in encoders:
                path = ROOT / "models" / folder
                if file_sha256(path / weights) != digests[encoder]:
                    raise RuntimeError("本机中餐视觉编码器未通过文件校验。")
                cls = Dinov2Model if encoder == "dino" else ChineseCLIPModel
                encoders[encoder] = cls.from_pretrained(path, local_files_only=True).eval().to(device)
            path = self.directory / (task + ".safetensors")
            if file_sha256(path) != spec["sha256"]:
                raise RuntimeError("中餐份量权重发生变化，请重新启动服务。")
            state = load_file(str(path))
            head = MenuModel(width, state["dish_medians"], state["total_median"], spatial=spec["spatial"])
            head.load_state_dict(state, strict=True)
            heads[task] = head.eval()
        if file_sha256(ROOT / "models/grounding-dino-tiny/model.safetensors") != self.config["locator_sha256"]:
            raise RuntimeError("中餐餐具定位权重校验失败。")
        if any(c["kind"] == "depth" for c in self.config["corrections"].values()):
            from .plate_depth import PlateDepth
            self.depth = PlateDepth(device)
        self.encoders, self.heads = encoders, heads
        self.detector = PlateLocator(model_dir=ROOT / "models/grounding-dino-tiny", device=device)

    def predict(self, image):
        import numpy as np
        import torch
        from .chinese_portions import encoder_tokens, plate_box, plate_image
        from .plate_correction import apply
        if not self.config or not self.config["heads"]:
            raise RuntimeError(self.error or "本机尚未安装已验证的中餐单盘模型。")
        with self.lock, torch.inference_mode():
            self._load()
            box = plate_box(image, self.detector)
            result = {"target_scope":"single_chinese_plate", "located":box is not None,
                      "total":None, "portions":{}, "suggestions":[]}
            if box is None:
                return result
            crop = plate_image(image, box)
            descriptors = None
            if self.depth is not None:
                descriptors = np.stack(self.depth.extract([crop],[box],[image.size]))
            elif self.corrections:
                x1,y1,x2,y2 = box
                descriptors = np.array([[math.log((x2-x1)*image.width/((y2-y1)*image.height)), (x2-x1)*(y2-y1)]],dtype=np.float32)
            # The study cached float16 features and fitted the heads on CPU float32.
            features = {name:encoder_tokens(model,[crop],name).cpu().half().float() for name,model in self.encoders.items()}
            codes = self.config["codes"]
            for task, head in self.heads.items():
                encoder = self.config["heads"][task]["encoder"]
                outputs = head(features[encoder])
                if task == "total":
                    weight = apply(outputs[0].numpy(), descriptors, self.corrections.get(task))[0]
                    result["total"] = band(float(weight), self.config["total_radius"])
                elif task == "portion":
                    values = outputs[1][0].tolist()
                    if task in self.corrections:
                        values = [float(apply(np.array([grams]),descriptors,c)[0])
                                  for grams,c in zip(values,self.corrections[task],strict=True)]
                    result["portions"] = {code:band(grams, self.config["portion_radii"][code])
                                          for code, grams in zip(codes,values,strict=True) if code in self.config["portion_radii"]}
                else:
                    scores = outputs[2][0]
                    if not torch.isfinite(scores).all():
                        raise RuntimeError("中餐菜名候选分数无效。")
                    result["suggestions"] = [codes[i] for i in torch.argsort(scores, descending=True, stable=True)[:SUGGESTION_COUNT].tolist()]
            return result
