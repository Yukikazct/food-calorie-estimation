"""Optional confirmed-food estimator using Café1 appearance regression and distinct-session references."""
from hashlib import sha256
from importlib.util import find_spec
import math
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import ImageOps

from .ingredient_photo_portion import DINO, DINO_CONFIG_SHA, DINO_SHA, ROOT, TARGETS
from .runtime import file_sha256

MODEL = ROOT / "models/ingredient-retrieval-portion/estimator.npz"
MODEL_SHA = "f4e655057288d919892b312d705118fcd9bffdb703cb05f2cbd18c9d2d4c4b1f"


def normalized(values):
    return values / np.maximum(np.linalg.norm(values,axis=-1,keepdims=True),1e-8)


def describe(tokens, parameters):
    """Reproduce the frozen signature and the deterministic regressor projection on one photo."""
    cls = normalized(tokens[:,0].astype(np.float32))
    patches = tokens[:,1:].astype(np.float32).reshape(1,8,8,384)
    quadrants = patches.reshape(1,2,4,2,4,384).mean((2,4)).reshape(1,4,384)
    signature = normalized(np.concatenate((cls*2,normalized(quadrants).reshape(1,-1)),axis=1))
    return signature @ parameters["signature"].T, cls @ parameters["projection"], patches.reshape(64,384)


def predicted_grams(k, parameters, session_rows, descriptor):
    similarities, projected, patches = descriptor
    if sum(map(len,session_rows)) < 2:
        return float(parameters["prior"][k])
    # Within each session keep its closest image, then choose up to nine different sessions.
    best = np.array([indices[similarities[0,indices].argmax()] for indices in session_rows])
    order = np.argsort(-similarities[0,best],kind="stable")[:9]
    neighbors = np.median(parameters["grams"][best[order],k])
    evidence = patches @ parameters["direction"][k]
    appearance = np.concatenate((projected[0],np.quantile(evidence,[.1,.5,.9]),
                                 [evidence.max(),evidence.mean(),evidence.std()]))
    z = np.clip((appearance-parameters["center"][k])/parameters["scale"][k],-5,5)
    log_g = parameters["offset"][k] + z @ parameters["coef"][k]
    ridge = np.expm1(np.clip(log_g,np.log1p(.01),np.log1p(5000.)))
    return float((ridge+neighbors)/2)


class IngredientRetrievalPortion:
    def __init__(self, model=MODEL, encoder=DINO):
        self.model = Path(model)
        self.encoder_path = Path(encoder)
        self.encoder = None
        self.parameters = None
        name_indices = {name:i for i,name in enumerate(sorted(TARGETS.values()))}
        self.indices = {key:name_indices[name] for key,name in TARGETS.items()}
        self.session_rows = {}
        self.photo = self.descriptor = None
        self.lock = Lock()
        try:
            self.ready = (find_spec("transformers") is not None and find_spec("torch") is not None
                          and self._assets_match())
        except (OSError,ValueError):
            self.ready = False

    def info(self):
        return {"ready":self.ready, "foods":list(self.indices) if self.ready else []}

    def _assets_match(self):
        return (file_sha256(self.model) == MODEL_SHA
                and file_sha256(self.encoder_path/"config.json") == DINO_CONFIG_SHA
                and file_sha256(self.encoder_path/"model.safetensors") == DINO_SHA)

    def _load(self):
        if self.parameters is not None:
            return
        try:
            from transformers import AutoModel
            if not self._assets_match():
                raise ValueError("Optional assets changed")
            with np.load(self.model,allow_pickle=False) as archive:
                parameters = {k:archive[k] for k in archive.files}
            if parameters["names"].tolist() != sorted(TARGETS.values()):
                raise ValueError("Retrieval target names changed")
            groups = parameters["group"]
            for k in self.indices.values():
                indices = np.flatnonzero(parameters["grams"][:,k]>0)
                self.session_rows[k] = [indices[groups[indices]==g] for g in np.unique(groups[indices])]
            encoder = AutoModel.from_pretrained(self.encoder_path,local_files_only=True).eval()
        except (ImportError,KeyError,OSError,ValueError,RuntimeError) as e:
            self.ready = False
            raise RuntimeError("可选食材检索模型未能加载，请手动填写克数。") from e
        self.parameters, self.encoder = parameters, encoder

    def _describe_photo(self, rgb):
        import torch
        from .dino_patch_features import encode_single_rgb_batch

        self._load()
        with torch.inference_mode():
            tokens = encode_single_rgb_batch([rgb],self.encoder,"cpu")
        return describe(tokens,self.parameters)

    def predict(self, image, class_name):
        if not self.ready:
            raise RuntimeError("本机可选食材检索模型尚未就绪，请手动填写克数。")
        if not isinstance(class_name,str) or class_name not in self.indices:
            raise ValueError("请选择此模型支持的可见食材及其营养条目。")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        identity = (rgb.size,sha256(rgb.tobytes()).digest())
        k = self.indices[class_name]
        with self.lock:
            if identity != self.photo:
                descriptor = self._describe_photo(rgb)
                self.photo, self.descriptor = identity, descriptor
            grams = predicted_grams(k,self.parameters,self.session_rows[k],self.descriptor)
        if not math.isfinite(grams) or not 0 < grams <= 5000:
            raise ValueError("未得到有效食材份量，请手动填写克数。")
        return {"class_name":class_name,"target_name":TARGETS[class_name],"estimated_g":grams,
                "confirmation_required":True}
