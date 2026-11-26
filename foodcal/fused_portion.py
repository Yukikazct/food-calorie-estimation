"""Compare two fixed weight heads on an FPB region matched to the current photo."""
from collections import OrderedDict
from hashlib import sha256
import math
from pathlib import Path
import secrets
from threading import Lock

from .instance_mass import ALIASES
from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/context_mass_v2/best.pt"
CHECKPOINT_SHA256 = "2a26af16e61f0a2f568c54041bc4eb1e9f45a3697f67fe8be3a30e2b7e47cacb"
CONTEXT_SHARE = .75


def upload_key(encoded_image):
    """Bind the match to the exact validated upload supplied by FileReader."""
    return sha256(encoded_image.encode("ascii")).digest()


class FusedPortionEstimator:
    def __init__(self, checkpoint=CHECKPOINT):
        self.checkpoint = Path(checkpoint)
        self._model = None
        self._matches = OrderedDict()
        self._lock = Lock()

    @property
    def available(self):
        return self.checkpoint.is_file()

    def remember(self, photo, region_id, mass):
        # Only the server's independent one-to-one name/box match enters this cache.
        key = secrets.token_urlsafe(18)
        with self._lock:
            self._matches[key] = (photo, region_id, mass["source_class"], tuple(mass["source_bbox"]), mass["grams_estimate"])
            if len(self._matches) > 256:
                self._matches.popitem(last=False)
        return key

    def _load(self):
        if self._model is None:
            from .context_mass import load_checkpoint
            if file_sha256(self.checkpoint) != CHECKPOINT_SHA256:
                raise RuntimeError("本机缺少已核验的融合估重权重，可采用原版估重或填写克数。")
            self._model, _ = load_checkpoint(self.checkpoint, "cpu")
        return self._model

    def predict(self, image, photo, match_key, region_id, reference_id, entries):
        entry = entries.get(reference_id, {}) if isinstance(reference_id, str) else {}
        with self._lock:
            stored = self._matches.get(match_key) if isinstance(match_key, str) else None
        if not stored or stored[:2] != (photo, region_id):
            raise ValueError("照片或菜品区域与原匹配不符，请重新识别当前餐盘。")
        _, _, food, box, original = stored
        base = entries.get(entry.get("base_class_name"), entry)
        name = base.get("name_zh", "").removesuffix("（香港参考）")
        names = {name, *base.get("search_names", [])}
        if entry.get("status") != "verified_reference" or not names.intersection(ALIASES[food]):
            raise ValueError("请选择与该模型区域同名且有营养来源的菜品。")
        return self.compare_region(image, box, original) | {"region_id": region_id, "class_name": reference_id}

    def compare_region(self, image, box, original):
        """Run the frozen blend on one automatic detector box, with no other regions or labels as input."""
        if not self.available:
            raise RuntimeError("本机缺少融合估重权重，可采用原版估重或填写克数。")
        from .context_mass import instance_inputs
        import torch
        try:
            tensors = instance_inputs(image, box)
        except ValueError as exc:
            raise ValueError("该区域太小，无法比较融合估重。") from exc
        with self._lock, torch.inference_mode():
            try:
                value = self._load()(*(t.unsqueeze(0) for t in tensors)).item()
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError("融合估重未完成，可重试或直接填写克数。") from exc
        estimate = (1. - CONTEXT_SHARE) * original + CONTEXT_SHARE * value
        if not math.isfinite(value) or value <= 0 or not 0 < estimate <= 5000:
            raise ValueError("融合模型未返回可采用的份量，请填写实际克数。")
        return {"original_g": original, "context_g": value, "estimated_g": estimate, "context_share": CONTEXT_SHARE,
                "mass_source": "fpb_context_fusion", "confirmed": False}
