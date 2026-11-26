"""Unlock just the prespecified Fruit salad weights after the 50 RGB predictions have been locked."""
import argparse
import hashlib
import json
import math
import re
from statistics import mean
from pathlib import Path

from evaluate_acetada_reserved_fruit import NAME, OUT, SOURCE, digest, read, stamp, write_once
from study_acetada_card_geometry import paired, summarize


# Describe exact ASCII framing used by the frozen acquisition writer. Never pass the complete
# reserved answers to a JSON decoder. Match the allowed item and name before capturing its value.
PLATE = re.compile(rb'^  \{\n    "photo_id": "(m_[0-9a-f]{16})",\n'
                   rb'    "participant": "(p_[0-9a-f]{16})",\n    "role": "reserved",\n', re.M)
CSV_CELL = re.compile(rb'("(?:[^"]|"")*"|[^",\r\n]*)(,|\r?\n|\Z)')


def unlock_allowed_items(path, allowed, people):
    content = path.read_bytes()
    plates = list(PLATE.finditer(content))
    assert len(plates) == len(people)
    seen, result = set(), {}
    for i, match in enumerate(plates):
        photo = match[1].decode('ascii')
        assert photo not in seen and match[2].decode('ascii') == people[photo]
        seen.add(photo)
        if photo not in allowed:
            continue
        item_id = allowed[photo].encode('ascii')
        field = re.compile(rb'\{\n        "item_id": "' + re.escape(item_id) +
                           rb'",\n        "name": "Fruit salad",\n        "grams": '
                           rb'([0-9]+(?:\.[0-9]+)?)\n      \}')
        end = plates[i+1].start() if i+1 < len(plates) else len(content)
        weight, = field.finditer(content, match.end(), end)
        result[photo] = float(weight[1])
    assert set(result) == set(allowed)
    return result


def csv_rows(data):
    """Tokenize bytes into spans, preserving quoted commas, double quotes and embedded newlines."""
    at, row = 0, []
    while at < len(data):
        cell = CSV_CELL.match(data, at)
        if cell is None:
            raise ValueError(f'Invalid CSV framing at offset {at}')
        row.append(cell.span(1))
        at = cell.end()
        if cell[2] != b',':
            yield row
            row = []
    if row:  # trailing delimiter before EOF
        yield [*row, (at, at)]


def value(data, row, idx):
    left, right = row[idx]
    field = data[left:right]
    return field[1:-1].replace(b'""', b'"') if field.startswith(b'"') else field


def verify_source(path, allowed, people, truth, protocol):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == protocol['source_csv_sha256']
    records = iter(csv_rows(data))
    header = next(records)
    columns = {value(data, header, i).decode('utf-8-sig'): i for i in range(len(header))}
    names = [(i, columns[k.replace('_name', '_before_portion_g')]) for k, i in columns.items()
             if re.fullmatch(r'food_item_\d+_name', k)]
    assert names
    salt = protocol['salt'].encode()
    verified = {}
    for row in records:
        assert len(row) == len(header)
        person = value(data, row, columns['participant_id'])
        before = value(data, row, columns['before_filepath'])
        key = hashlib.sha256(salt+b'/public-meal/'+person+b'/'+before).hexdigest()[:16]
        photo = 'm_'+key
        if photo not in allowed:
            continue
        assert people[photo] == 'p_'+hashlib.sha256(salt+b'/public-person/'+person).hexdigest()[:16]
        selected, = [mass for name, mass in names if value(data, row, name).strip() == b'Fruit salad']
        # Only this specific cell is materialized as a weight, after both photo and name match.
        grams = float(value(data, row, selected).strip())
        assert math.isfinite(grams) and grams > 0 and grams == truth[photo]
        verified[photo] = grams
    assert set(verified) == set(allowed)


def score():
    lock = read(OUT/'prediction_lock.json')
    assert lock['photos'] == 50 and lock['reserved_weights_decoded_as_of_lock'] == 0
    assert lock['freeze_sha256'] == digest(OUT/'freeze.json') == read(OUT/'freeze_receipt.json')['freeze_sha256']
    assert lock['predictions_sha256'] == digest(OUT/'predictions.json')
    plan_path = SOURCE/'reserved_rgb_plan.json'
    assert lock['plan_sha256'] == digest(plan_path)
    plan = read(plan_path)
    predictions = read(OUT/'predictions.json')
    assert len(plan) == len(predictions) == 50
    people = {r['photo_id']: r['participant'] for r in plan}
    assert len(people) == len(set(people.values())) == len(plan)
    allowed = {}
    for row, pred in zip(plan, predictions, strict=True):
        assert (pred['photo_id'], pred['participant'], pred['image_sha256']) == (
            row['photo_id'], row['participant'], row['sha256'])
        ids = [item['item_id'] for item in row['known_items'] if item['name'] == NAME]
        if ids:
            allowed[row['photo_id']], = ids
    assert len(allowed) == len(set(allowed.values()))
    opened = stamp()
    truth_path = SOURCE/'sealed/reserved_answers.json'
    truth = unlock_allowed_items(truth_path, allowed, people)
    release_path = SOURCE.parent/'acetada_source_samples/ACETADA-HF-dataset.csv'
    verify_source(release_path, allowed, people, truth, read(SOURCE/'protocol.json'))
    positive, negatives, access = [], [], []
    methods = ('ratio','raw_px','training_median')
    for pred, meal in zip(predictions, plan, strict=True):
        photo = pred['photo_id']
        access.append({'photo_id': photo, 'participant': pred['participant'], 'image_used': True,
                       'opened_fruit_item_id': allowed.get(photo),
                       'other_menu_weights_still_sealed': len(meal['known_items']) - int(photo in allowed)})
        if photo in allowed:
            positive.append({k: pred[k] for k in ('photo_id','participant','box_present','card_present',
                             'geometry_available', *methods)} | {'item_id': allowed[photo], 'grams': truth[photo]})
        else:
            negatives.append(pred)
    summary = summarize(positive, methods)
    comparisons = [paired(positive, 'ratio', other) for other in methods[1:]]
    for key in methods:
        assert math.isclose(summary[key]['MAE_g'], mean(abs(r['grams'] - r[key]) for r in positive))
    for comp in comparisons:
        a, b = comp['models']
        assert math.isclose(comp['MAE_delta_g'], summary[a]['MAE_g'] - summary[b]['MAE_g'], abs_tol=1e-9)
    return positive, access, {
        'first_scoring_read_utc': opened, 'freeze_sha256': lock['freeze_sha256'],
        'predictions_sha256': lock['predictions_sha256'], 'prediction_lock_sha256': digest(OUT/'prediction_lock.json'),
        'score_script_sha256': digest(Path(__file__)),
        'sealed_file_byte_sha256': digest(truth_path), 'source_csv_sha256': digest(release_path),
        'positive_name_exact': NAME, 'source_check': 'Each authorized positive matched original participant, before_filepath-derived anonymous photo ID, unique exact food name and original before_portion_g. Byte spans of unrelated numeric fields were skipped in both input formats.',
        'all_rgb_photos_used': len(predictions), 'menu_items_total': sum(len(m['known_items']) for m in plan),
        'positive_people': len(positive), 'fruit_grams_unsealed_and_source_verified': len(truth),
        'other_weights_left_sealed': sum(r['other_menu_weights_still_sealed'] for r in access),
        'boxes_on_positives': sum(r['box_present'] for r in positive),
        'cards_on_positives': sum(r['card_present'] for r in positive),
        'cards_on_all_images': sum(r['card_present'] for r in predictions),
        'positives_using_median_fallback':sum(not r['geometry_available'] for r in positive),
        'menu_negative_people': len(negatives), 'boxes_on_menu_negatives': sum(r['box_present'] for r in negatives),
        'box_rate_on_all_menu_negatives': mean(r['box_present'] for r in negatives),
        'all_menu_positives': summary, 'paired_absolute_error_differences': comparisons,
        'uncertainty': 'Paired nonparametric 95% percentile bootstrap on unique positive participants, 10,000 draws. Fixed models and predictions. Seed 20261126.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Recompute and verify written results')
    args = parser.parse_args()
    if not args.verify:
        assert not any((OUT/k).exists() for k in ('result.json','scored_fruit.json','photo_usage.json'))
    positive, usage, result = score()
    if args.verify:
        previous = read(OUT/'result.json')
        result['first_scoring_read_utc'] = previous['first_scoring_read_utc']
        assert result == previous and read(OUT/'scored_fruit.json') == positive and read(OUT/'photo_usage.json') == usage
        print('All hashes, scoped source matches, coverage, errors and intervals reproduced.')
    else:
        write_once(OUT/'scored_fruit.json', positive)
        write_once(OUT/'photo_usage.json', usage)
        write_once(OUT/'result.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
