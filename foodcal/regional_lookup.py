"""Serve the local regional dish lookup after its evaluation and model export."""
from pathlib import Path
from threading import Lock
from zipfile import BadZipFile

from .regional import CLIP, GRAPH, MENU, TAIWAN, RegionalScorer, rank, read
from .regional_gallery import CONFIG as GALLERY_CONFIG, RegionalGallery, RegionalGalleryScorer
from .runtime import file_sha256

CONFIG = MENU.parents[1] / "models/regional-menu/config.json"


class RegionalLookup:
    def __init__(self, device="auto", config_path=CONFIG, gallery_path=None):
        self.device = device
        self.config = None
        self.gallery = None
        self.names = []
        self.scorer = None
        self.lock = Lock()
        self.error = None
        path = Path(config_path)
        if path.is_file():
            try:
                config = read(path)
                if (config["version"] != 1 or config["menu_sha256"] != file_sha256(MENU)
                        or config["architecture_sha256"] != file_sha256(Path(__file__).with_name("regional.py"))
                        or config["vocab_sha256"] != file_sha256(CLIP/"vocab.txt")
                        or config["graph_sha256"] != GRAPH or not config["held_out"]["gate"]
                        or config["names"] != len(read(MENU)) or config["strength"] not in (0,1,3)
                        or config["margin"] not in (0,1,2,3,4)):
                    raise ValueError("地方菜识别模型与验证记录不一致")
                self.names = [dish["name"] for dish in read(MENU)]
                self.config = config
            except (KeyError, TypeError, ValueError, OSError):
                self.error = "地方菜识别模型与本地菜名或验证记录不一致。"
        if self.config:
            gallery_path = GALLERY_CONFIG if gallery_path is None and path == CONFIG else gallery_path
            if gallery_path is not None and Path(gallery_path).is_file():
                try:
                    self.gallery = RegionalGallery(gallery_path, path)
                except (BadZipFile, EOFError, KeyError, TypeError, ValueError, OSError):
                    # The optional gallery can be restored independently of the valid v1 model.
                    pass

    def info(self):
        ready = bool(self.config and all((CLIP/name).is_file() for name in ("config.json", "pytorch_model.bin", "vocab.txt"))
                     and (not self.config["strength"] or all((TAIWAN/name).is_file() for name in ("inference.pb","labels.json"))))
        return {"ready":ready, "names":self.config["names"] if ready else 0,
                "dish_names":self.names if ready else [],
                "model_version":(2 if self.gallery else 1) if ready else None,
                "validation":(self.gallery.info if self.gallery else self.config["held_out"]) if ready else {},
                "error":self.error}

    def predict(self, image):
        if not self.info()["ready"]:
            raise RuntimeError(self.error or "本机尚未安装已验证的地方菜识别模型。")
        with self.lock:
            if self.scorer is None:
                self.scorer = (RegionalGalleryScorer(self.device, self.gallery) if self.gallery else
                               RegionalScorer(self.device, specialist=bool(self.config["strength"])))
            if self.gallery:
                indices = self.scorer.select(image)
            else:
                clip, specialist = self.scorer.scores(image)
                indices, margin = rank(clip, specialist, self.config["strength"])
                if margin < self.config["margin"]:
                    indices = []
            dishes = [self.scorer.dishes[i] for i in indices]
            candidates = [{"name": dish["name"], "aliases": dish.get("aliases", [])} for dish in dishes]
            return {"target_scope":"dominant_regional_dish", "candidates":candidates}
