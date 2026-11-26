"""Freeze full-development calibrations, then lock fruit-salad estimates for all reserved RGBs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from study_acetada_card_geometry import (DEFAULT_OUTPUT, SOURCE, fruit_area, locate_card, read,
                                        robust_prediction, table_area)

OUT = Path('runs/acetada_reserved_fruit_v1')
MODEL = Path('models/grounding-dino-tiny')
NAME = 'Fruit salad'
FEATURES = ('raw_px', 'ratio')
MODEL_INPUTS = ('model.safetensors', 'config.json', 'preprocessor_config.json', 'tokenizer.json',
                'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json', 'vocab.txt',
                'provenance.json')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_once(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def complete_geometry(row):
    return all(row[k] is not None and row[k] > 0 for k in (*FEATURES, 'table_plane_ratio'))


def calibrated(fit, value):
    return float(np.exp(fit['centered_intercept'] + fit['slope'] * (np.log(value) - fit['mean_log_x'])))


def freeze():
    dev = read(SOURCE/'development_rgb_plan.json')
    expected = {(meal['photo_id'], meal['participant'], item['item_id']) for meal in dev
                for item in meal['known_items'] if item['name'] == NAME}
    rows = read(DEFAULT_OUTPUT/'auto_fruit_features.json')
    assert {(r['photo_id'], r['participant'], r['item_id']) for r in rows} == expected
    assert len(dev) == 100 and len({r['participant'] for r in rows}) == len(rows) == 53
    dev_truth = {item['item_id']: item['grams'] for meal in read(SOURCE/'development_answers.json')
                 for item in meal['items'] if item['name'] == NAME}
    assert all(r['grams'] == dev_truth[r['item_id']] for r in rows)
    fit_rows = [r for r in rows if complete_geometry(r)]
    assert len(fit_rows) == 52
    report = read(DEFAULT_OUTPUT/'auto_fruit_result.json')
    assert all(digest(Path(key)) == sha for key, sha in report['inputs_sha256'].items())
    fits = {}
    for key in FEATURES:
        x = np.log([r[key] for r in fit_rows])
        y = np.log([r['grams'] for r in fit_rows])
        center = float(x.mean())
        fit = least_squares(lambda p: p[0] + p[1] * (x - center) - y,
                            [np.median(y), .7], loss='soft_l1', f_scale=.3)
        assert fit.success
        fits[key] = {'mean_log_x': center, 'centered_intercept': float(fit.x[0]), 'slope': float(fit.x[1])}
        assert all(abs(calibrated(fits[key], row[key]) - robust_prediction(fit_rows, row, key)) < 1e-9
                   for row in fit_rows)
    hashes = {str(p): digest(p) for p in (SOURCE/'protocol.json', SOURCE/'independent_verification.json',
              SOURCE/'development_rgb_plan.json', SOURCE/'development_answers.json',
              DEFAULT_OUTPUT/'auto_fruit_result.json', DEFAULT_OUTPUT/'auto_fruit_detections.json',
              DEFAULT_OUTPUT/'development_cards.json', DEFAULT_OUTPUT/'auto_fruit_features.json',
              Path('scripts/study_acetada_auto_fruit.py'), Path('scripts/study_acetada_card_geometry.py'),
              Path('scripts/evaluate_acetada_reserved_fruit.py'), *(MODEL/f for f in MODEL_INPUTS))}
    assert hashes[str(MODEL/'model.safetensors')] == read(DEFAULT_OUTPUT/'auto_fruit_detections.json')['weights_sha256']
    OUT.mkdir(exist_ok=False)
    write_once(OUT/'freeze.json', {
        'frozen_utc': stamp(), 'stage': 'Before opening reserved RGB plan, photographs, or answers for this evaluation.',
        'name_exact': NAME, 'cohort': 'All 50 reserved participants, one entire before RGB per person, unchanged source partition.',
        'method': 'Highest-scoring Grounding DINO Tiny fruit salad. box at 0.25 box/0.20 text threshold, original 320x240 coordinates, clipping and >1px side rule; original HSV counting and grid-card detection on native image.',
        'primary': 'ratio = count of high-chroma fruit pixels inside top automatic box / projected grid-card area in pixels.',
        'controls': ['raw_px of same region', 'full development median for the known dish'],
        'calibration': 'log(grams)=centered_intercept + slope*(log(feature)-mean_log_x), soft_l1, f_scale=0.3. Both models trained on the identical valid rows. No held-out calibration.',
        'full_development_targets': len(rows), 'valid_training_item_ids': [r['item_id'] for r in fit_rows],
        'development_median_g': float(np.median([r['grams'] for r in rows])), 'fits': fits,
        'fallback': 'Both area arms use the full 53-target prior for missing box, no counted pixels, missing card or invalid projected table area. Table-plane area only gates geometry following development. No IoU gate.',
        'score': 'Lock box/card presence, geometry and all three grams on all 50 RGBs before any answers. On all exact known Fruit salad positives report raw and ratio and median MAE, median absolute error, WAPE. Primary pair ratio minus raw; secondary ratio minus median; percentile paired participant bootstrap 10000 draws, seed 20261126, one photo/item per positive. Count top boxes on all menu negatives. Unlock and crosscheck only authorized positive before_portion_g against original source. No changes after inspection.',
        'expected_reserved_rgb_plan_sha256_from_prior_audit': read(SOURCE/'independent_verification.json')['files_sha256']['reserved_rgb_plan.json'],
        'model_revision': read(MODEL/'provenance.json')['revision'], 'inputs_sha256': hashes})
    write_once(OUT/'freeze_receipt.json', {'freeze_sha256': digest(OUT/'freeze.json'), 'written_utc': stamp()})
    print('Development fit frozen', digest(OUT/'freeze.json'), flush=True)


def predict():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from study_acetada_auto_fruit import PROMPT, THRESHOLD

    frozen = read(OUT/'freeze.json')
    assert digest(OUT/'freeze.json') == read(OUT/'freeze_receipt.json')['freeze_sha256']
    assert all(digest(Path(key)) == sha for key, sha in frozen['inputs_sha256'].items())
    assert not (OUT/'prediction_lock.json').exists() and not (OUT/'predictions.json').exists()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    path = SOURCE/'reserved_rgb_plan.json'
    assert digest(path) == frozen['expected_reserved_rgb_plan_sha256_from_prior_audit']
    plan = read(path)
    development = read(SOURCE/'development_rgb_plan.json')
    for key in ('participant', 'photo_id', 'pixel_sha256', 'sha256'):
        ids = {r[key] for r in plan}
        assert len(ids) == len(plan) == 50 and ids.isdisjoint(r[key] for r in development)
    assert all(r['role'] == 'reserved' for r in plan)
    assert sum(len(r['known_items']) for r in plan) == 166
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, local_files_only=True,
                use_safetensors=True, disable_custom_kernels=True).to('cpu').eval()
    started = stamp()
    predictions = []
    with torch.inference_mode():
        for i, meal in enumerate(plan, 1):
            photo = Path(meal['image_path'])
            assert digest(photo) == meal['sha256']
            with Image.open(photo) as image:
                assert image.mode == 'RGB' and list(image.size) == meal['image_size']
                rgb = image.convert('RGB')
            inputs = processor(images=rgb, text=PROMPT, return_tensors='pt')
            found = processor.post_process_grounded_object_detection(model(**inputs), inputs.input_ids,
                        threshold=THRESHOLD, text_threshold=.2, target_sizes=[(240,320)])[0]
            scores, boxes = found['scores'].numpy(), found['boxes'].numpy()
            box = score = None
            if len(scores):
                best = np.argmax(scores)
                candidate = np.clip(boxes[best], 0., [320.,240.,320.,240.])
                if np.all(candidate[2:] - candidate[:2] > 1):
                    box, score = candidate.tolist(), float(scores[best])
            bgr = cv2.imread(str(photo))
            quad, card_score = locate_card(bgr)
            card_area = float(cv2.contourArea(quad)) if quad is not None else None
            feature = dict.fromkeys((*FEATURES, 'table_plane_ratio'))
            if box is not None:
                rows, cols, _ = fruit_area(bgr, box)
                if len(rows):
                    feature['raw_px'] = float(len(rows))
                    if quad is not None:
                        feature['ratio'] = len(rows)/card_area
                        feature['table_plane_ratio'] = table_area(quad, rows, cols)
            valid = complete_geometry(feature)
            median = frozen['development_median_g']
            predictions.append({
                'photo_id': meal['photo_id'], 'participant': meal['participant'],
                'image_path': str(photo), 'image_sha256': meal['sha256'], 'box_present': box is not None,
                'top_box_320_240': box, 'box_score': score, 'card_present': quad is not None,
                'card_quad_px': quad.tolist() if quad is not None else None, 'card_layout_score': card_score,
                'card_area_px': card_area, 'features': feature, 'geometry_available': valid,
                'training_median': median, **{k: calibrated(frozen['fits'][k], feature[k]) if valid else median
                                             for k in FEATURES}})
            if i % 10 == 0:
                print(f'Reserved full-RGB predictions {i}/{len(plan)}', flush=True)
    write_once(OUT/'predictions.json', predictions)
    write_once(OUT/'prediction_lock.json', {
        'started_utc': started, 'locked_utc': stamp(), 'freeze_sha256': digest(OUT/'freeze.json'),
        'predictions_sha256': digest(OUT/'predictions.json'), 'plan_sha256': digest(path),
        'photos': len(predictions), 'device': 'cpu', 'processes': 1, 'torch_threads': 3,
        'reserved_weights_decoded_as_of_lock': 0, 'all_input_photos_and_digests': 'predictions.json'})
    print('Locked', digest(OUT/'predictions.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze','predict'))
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else predict)()
