"""Run the confirmed public DFood-TJ ellipse model from portable local assets."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from safetensors.torch import load_file
import torch

from .chinese_portions import PlateLocator, plate_box
from .dfood_set import RegionBags, SetDishHead
from .dfood_visual import possible_lcd
from .dino_patch_features import encode_single_rgb_batch


KIND = "foodcal-public-dfood-plate-preview"
NUTRITION_SOURCE = "https://doi.org/10.57760/sciencedb.28012"
ASSETS = {
    "region_head": "region.safetensors", "set_head": "baseline.safetensors",
    "gallery": "gallery.npz", "menu": "menu.json",
}
ENCODER = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")
DETECTOR = ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71")
DETECTOR_FILES = {
    "config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.txt", "model.safetensors",
}
MAX_PHOTO_BYTES = 8_000_000
MAX_PIXELS = 20_000_000


def require_digest(path, expected, *, size=None, algorithm="sha256"):
    if algorithm not in ("sha256", "git_blob_sha1"):
        raise ValueError(f"Unsupported digest for {path.name}")
    digits = 64 if algorithm == "sha256" else 40
    if not isinstance(expected, str) or not re.fullmatch(f"[0-9a-f]{{{digits}}}", expected):
        raise ValueError(f"Invalid digest for {path.name}")
    if size is not None and (type(size) is not int or size <= 0 or path.stat().st_size != size):
        raise ValueError(f"Unexpected file size: {path}")
    if algorithm == "git_blob_sha1" and size is None:
        raise ValueError(f"Missing pinned file size for {path.name}")
    with path.open("rb") as stream:
        if algorithm == "git_blob_sha1":
            hasher = hashlib.sha1(f"blob {size}\0".encode("ascii"))
            computed = hashlib.file_digest(stream, lambda: hasher).hexdigest()
        else:
            computed = hashlib.file_digest(stream, "sha256").hexdigest()
    if computed != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _code_list(model):
    codes = model["codes"]
    if (not isinstance(codes, list) or not codes
            or any(type(code) is not int or not 0 <= code <= 999 for code in codes)
            or codes != sorted(set(codes))):
        raise ValueError("Bundle meal codes must be distinct integers in model order")
    for field, expected in (("threshold", .5), ("region_weight", .5), ("set_weight", .5),
                            ("reference_people", 9), ("token_width", 384), ("patch_count", 64)):
        if type(model[field]) is bool or model[field] != expected:
            raise ValueError(f"Unsupported recipe setting: {field}")
    return codes


def _menu(path, codes):
    items = _json(path)
    if not isinstance(items, list):
        raise ValueError("Bundle menu must be a list")
    result = {}
    for item in items:
        code, name, density = item["id"], item["name"], item["kcal_per_100g"]
        if (type(code) is not int or code in result or not isinstance(name, str) or not name.strip()
                or type(density) not in (int, float) or not math.isfinite(density) or not 0 < density <= 900):
            raise ValueError("Invalid dish in bundle recipe menu")
        result[code] = (name, density)
    if not set(codes) <= result.keys():
        raise ValueError("Recipe menu is missing recognized dishes")
    return result


@dataclass(frozen=True)
class PreviewBundle:
    root: Path
    manifest: dict
    codes: list
    menu: dict
    vectors: np.ndarray
    grams: np.ndarray
    people: np.ndarray

    @classmethod
    def read(cls, root, *, manifest_sha256=None):
        root = Path(root)
        manifest_path = root / "manifest.json"
        if manifest_sha256 is not None:
            require_digest(manifest_path, manifest_sha256.lower())
        manifest = _json(manifest_path)
        if (type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
                or manifest["kind"] != KIND or manifest["geometry"] != "ellipse"
                or manifest["runtime"]["device"] != "cpu"):
            raise ValueError("Unsupported public DFood preview bundle")
        codes = _code_list(manifest["model"])
        assets = manifest["assets"]
        if set(assets) != set(ASSETS):
            raise ValueError("Bundle asset list differs from the preview schema")
        for key, name in ASSETS.items():
            source = assets[key]
            if source["path"] != name:
                raise ValueError(f"Bundle path must be {name}")
            require_digest(root / name, source["sha256"], size=source["bytes"])
        menu = _menu(root / ASSETS["menu"], codes)
        with np.load(root / ASSETS["gallery"], allow_pickle=False) as gallery:
            vectors, grams, people = (gallery[key] for key in ("vectors", "grams", "people"))
        n = len(grams)
        if (vectors.shape != (n, 384) or grams.shape != (n, len(codes)) or people.shape != (n,)
                or n == 0 or people.dtype.kind != "U" or np.any(people == "")
                or vectors.dtype != np.float32 or grams.dtype != np.float32
                or not np.isfinite(vectors).all() or not np.isfinite(grams).all()
                or np.any(grams < 0) or np.any(~(grams > 0).any(axis=0))):
            raise ValueError("Unexpected shape, identity or values in the public weight gallery")
        return cls(root, manifest, codes, menu, vectors, grams, people)

    def verify_pretrained(self, encoder, detector):
        expected = self.manifest["upstream"]
        encoder_spec, detector_spec = expected["encoder"], expected["plate_detector"]
        if (encoder_spec["model"], encoder_spec["revision"]) != ENCODER:
            raise ValueError("Unsupported DINOv2 release")
        if (detector_spec["model"], detector_spec["revision"]) != DETECTOR:
            raise ValueError("Unsupported plate detector release")
        if set(encoder_spec["files"]) != {"config.json", "model.safetensors"}:
            raise ValueError("Unexpected DINOv2 file list")
        if set(detector_spec["files"]) != DETECTOR_FILES:
            raise ValueError("Unexpected plate detector file list")
        for name, source in encoder_spec["files"].items():
            require_digest(Path(encoder) / name, source["sha256"])
        for name, source in detector_spec["files"].items():
            require_digest(Path(detector) / name, source["digest"], size=source["bytes"],
                           algorithm=source["algorithm"])


def read_photo(path, expected_sha256=None):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_PHOTO_BYTES + 1)
    if not raw or len(raw) > MAX_PHOTO_BYTES:
        raise ValueError("Photo must be nonempty and at most 8 MB")
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256.lower():
        raise ValueError("Input photo SHA-256 differs")
    try:
        with Image.open(BytesIO(raw)) as opened:
            if opened.width * opened.height > MAX_PIXELS or min(opened.size) <= 0:
                raise ValueError("Photo must fit within 20 million pixels")
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError("Could not decode the input photo") from error
    if all(minimum == maximum for minimum, maximum in image.getextrema()):
        raise ValueError("Photo is a solid color")
    return image, sha


def ellipse_view(image, box):
    """Preserve crop aspect ratio and the frozen study's one-percent ellipse inset."""
    width, height = image.size
    left, top, right, bottom = box
    crop = image.crop((math.floor(left * width), math.floor(top * height),
                       math.ceil(right * width), math.ceil(bottom * height)))
    width, height = crop.size
    dx, dy = round(.01 * width), round(.01 * height)
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).ellipse((dx, dy, width - 1 - dx, height - 1 - dy), fill=255)
    return Image.composite(crop, Image.new("RGB", crop.size, (124, 116, 104)), mask)


def redact_scale(image):
    rgb = np.array(image)
    rgb[possible_lcd(rgb)] = (122, 117, 106)
    return Image.fromarray(rgb)


def reference_masses(query, vectors, grams, people):
    order = np.argsort(-(query[None] @ vectors.T)[0], kind="stable")
    result = np.zeros(grams.shape[1], dtype=np.float32)
    for j in range(grams.shape[1]):
        donors = order[grams[order, j] > 0]
        if donors.size:
            _, unique = np.unique(people[donors], return_index=True)
            result[j] = np.median(grams[donors[np.sort(unique)[:9]], j])
    return result


class PublicPlatePreview:
    def __init__(self, bundle, encoder_dir, detector_dir):
        from transformers import AutoModel

        bundle.verify_pretrained(encoder_dir, detector_dir)
        self.bundle = bundle
        self.locator = PlateLocator(model_dir=detector_dir, device="cpu")
        self.encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True, use_safetensors=True).eval()
        self.region_head = RegionBags(len(bundle.codes)).eval()
        self.set_head = SetDishHead(len(bundle.codes), 4).eval()
        for name, head in (("region_head", self.region_head), ("set_head", self.set_head)):
            head.load_state_dict(load_file(str(bundle.root / ASSETS[name]), device="cpu"))

    def _encode(self, image):
        values = encode_single_rgb_batch([redact_scale(image)], self.encoder, "cpu").astype(np.float32)
        return torch.from_numpy(values)

    @torch.inference_mode()
    def predict(self, image, input_sha256):
        full = self._encode(image)
        box = plate_box(image, self.locator)
        tokens = self._encode(ellipse_view(image, box)) if box is not None else full
        regions = tokens[:, 1:]
        features = (regions, torch.ones(regions.shape[:2], dtype=torch.bool), tokens[:, 0])
        scores = ((self.region_head(*features).sigmoid() + self.set_head.probabilities(*features)) * .5)[0].numpy()
        bundle = self.bundle
        masses = reference_masses(full[0, 0].numpy(), bundle.vectors, bundle.grams, bundle.people)
        proposals = []
        for j in np.argsort(-scores, kind="stable"):
            if scores[j] < .50 or masses[j] <= 0:
                continue
            code, grams = bundle.codes[j], float(masses[j])
            name, density = bundle.menu[code]
            proposals.append({"food_id": code, "name": name, "score": float(scores[j]), "estimated_g": grams,
                              "kcal_per_100g_reference": density, "estimated_kcal": grams * density / 100})
        return {
            "input_sha256": input_sha256, "geometry": "ellipse", "plate_box": box,
            "view": "plate_crop" if box is not None else "full_rgb",
            "scope": "Research preview from a public DFood-TJ meal study; review the actual dish and grams",
            "confirmation_required": True, "nutrition_source": NUTRITION_SOURCE,
            "candidates": proposals,
            "estimated_kcal_preview": sum(item["estimated_kcal"] for item in proposals) if proposals else None,
        }
