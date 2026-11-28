"""Single-photo DFood references drawn from nine different people with the chosen dish."""
from hashlib import sha256
from importlib.util import find_spec
import math
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .chinese_portions import DINO_SHA, PlateLocator, plate_box
from .context_mass import letterbox_tensor
from .runtime import file_sha256

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT/'models/named-portion-reference/gallery.npz'
GALLERY_SHA = 'd02f7b2fd091c54eb670a213f31adce56541ef3c68341cd7b410cfa5d75f481b'
LOCATOR_SHA = '1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3'
SOURCE = {'name':'DFood-TJ 糖尿病住院供餐逐菜实称', 'url':'https://doi.org/10.57760/sciencedb.28012',
          'training_photos':418, 'training_people':55, 'method':'整盘照片相似度；同菜九位不同训练参与者的实称中位数',
          'range_kind':'九份参考实称的最小值与最大值'}


def reference_crop(image, box):
    """Reproduce the original native-resolution plate ellipse, including blue scale-screen redaction."""
    import cv2

    w,h = image.size
    x0,y0,x1,y1 = box
    crop = image.crop((math.floor(w*x0),math.floor(h*y0),math.ceil(w*x1),math.ceil(h*y1)))
    w,h = crop.size
    dx,dy = round(.01*w),round(.01*h)
    ellipse = Image.new('L',crop.size)
    ImageDraw.Draw(ellipse).ellipse((dx,dy,w-1-dx,h-1-dy),fill=255)
    plate = Image.composite(crop,Image.new('RGB',crop.size,(124,116,104)),ellipse)
    hsv = cv2.cvtColor(np.asarray(plate),cv2.COLOR_RGB2HSV)
    candidate = cv2.inRange(hsv,np.array([85,105,115]),np.array([125,255,255]))
    candidate = cv2.morphologyEx(candidate,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours = cv2.findContours(candidate,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    redacted = np.asarray(plate).copy()
    for contour in contours:
        center,sides,angle = cv2.minAreaRect(contour)
        short,long = sorted(sides)
        if (short >= 12 and .0003*candidate.size < short*long < .9*candidate.size
                and 1.75 < long/short < 2.55 and cv2.contourArea(contour) >= .6*short*long):
            polygon = cv2.boxPoints((center,(sides[0]*1.26,sides[1]*1.26),angle))
            cv2.fillConvexPoly(redacted,np.rint(polygon).astype(np.int32),(122,117,106))
    return Image.fromarray(redacted)


def nearest_reference(similarity, grams, people):
    return _nearest_reference_from_order(np.argsort(-similarity, kind='stable'), grams, people)


def _nearest_reference_from_order(order, grams, people):
    selected = []
    seen = set()
    for i in order:
        if grams[i] > 0 and people[i] not in seen:
            seen.add(people[i])
            selected.append(float(grams[i]))
            if len(selected)==9:
                return {'grams':float(np.median(selected)), 'range':[min(selected),max(selected)], 'people':9}
    raise ValueError('此菜在参考图库中的独立实称人数不足九位。')


class NamedPortionReference:
    def __init__(self, gallery=GALLERY, model_dir=ROOT/'models', device='cpu'):
        self.gallery = Path(gallery)
        self.model_dir = Path(model_dir)
        self.device = device
        self.columns = {}
        self.encoder = None
        self.last_photo = None
        self.last_similarity = None
        self.lock = threading.Lock()
        self.locator = PlateLocator(model_dir=self.model_dir/'grounding-dino-tiny',device=device)
        if (file_sha256(self.gallery) != GALLERY_SHA or not self.locator.available
                or not (self.model_dir/'dinov2-small/config.json').is_file()
                or file_sha256(self.model_dir/'dinov2-small/model.safetensors') != DINO_SHA
                or file_sha256(self.model_dir/'grounding-dino-tiny/model.safetensors') != LOCATOR_SHA
                or find_spec('cv2') is None or find_spec('transformers') is None):
            return
        with np.load(self.gallery,allow_pickle=False) as data:
            self.vectors = data['vectors'].astype(np.float32)
            self.grams = data['grams']
            self.people = data['groups']
            self.columns = {f'dfood_{code:03d}':i for i,code in enumerate(data['codes'])
                            if len(np.unique(self.people[self.grams[:,i]>0])) >= 9}

    def info(self):
        return {'ready':bool(self.columns),'foods':sorted(self.columns)}

    def _photo_similarity(self, image):
        import torch
        from transformers import AutoModel

        box = plate_box(image, self.locator)
        if box is None:
            return None
        if self.encoder is None:
            folder = self.model_dir / "dinov2-small"
            self.encoder = AutoModel.from_pretrained(folder, local_files_only=True).to(self.device).eval()
        with torch.inference_mode():
            inputs = letterbox_tensor(reference_crop(image, box)).unsqueeze(0).to(self.device)
            cls = self.encoder(pixel_values=inputs).last_hidden_state[:, 0]
            feature = torch.nn.functional.normalize(cls, dim=-1)[0].cpu().half().float().numpy()
        return self.vectors @ feature

    def predict(self, image, class_name):
        return self.predict_many(image, [class_name])['items'][0]

    def predict_many(self, image, class_names):
        """Return references in request order after locating and encoding the plate once."""
        if not self.columns:
            raise RuntimeError('本机同菜实称参考图库或图像模型尚未就绪。')
        if not isinstance(class_names, list) or not 1 <= len(class_names) <= 12:
            raise ValueError('请选择一至十二道有实称参考的菜品。')
        if any(not isinstance(name, str) or name not in self.columns for name in class_names):
            raise ValueError('请选择有九位独立训练参与者实称记录的菜品。')
        if len(set(class_names)) != len(class_names):
            raise ValueError('同一菜品只能查询一次。')
        image = ImageOps.exif_transpose(image).convert('RGB')
        identity = (image.size, sha256(image.tobytes()).digest())
        with self.lock:
            if identity != self.last_photo:
                self.last_similarity = self._photo_similarity(image)
                self.last_photo = identity
            similarity = self.last_similarity
        order = np.argsort(-similarity, kind='stable') if similarity is not None else None
        items = []
        for name in class_names:
            estimate = None if order is None else _nearest_reference_from_order(
                order, self.grams[:, self.columns[name]], self.people)
            items.append({'class_name': name, 'located': estimate is not None, 'reference': estimate, 'source': SOURCE.copy()})
        return {'items': items}
