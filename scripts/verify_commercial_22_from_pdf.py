"""Independent replay of the printed Nutrients 2024 Figure S1 and Tables 9–10.

Run with the project virtual environment. Requires Poppler pdftotext and pdfimages.
The audit subcommand reads only the publisher PDFs, locked geometry, and locked predictions.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path
from statistics import median

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/commercial_nutrients_2024_v1'
RUN = ROOT / 'runs/commercial_nutrients_2024_v1'
LOCKED = ROOT / 'runs/commercial_22_local_models_v1'
OUT = RUN / 'independent_pdf_verification'
KJ_PER_KCAL = Decimal('4.184')
APPS = ('MyFitnessPal', 'Foodvisor', 'HealthifyMe', 'Fastic')
NUMBER = re.compile(r'(?:N/A|[−-]?\d+%?)\Z')

# Read from the printed photos, left-to-right and top-to-bottom, with the food names
# taken from Supplementary Table S2. A missing anchor means no whole-dish row in
# Tables 9–10. For the mixed dishes only the bold whole-dish label is selected.
SLOTS = {
    'A11': ('Latte Coffee with Full Cream Milk', 'Latte Co'),
    'A12': ('Vanilla Ice Cream', None),
    'A13': ('Iced Tea (Black Tea)', 'Iced Tea'),
    'A21': ('Instant Cup Noodles – Nongshim Shin', 'Instant Cup Noodles'),
    'A22': ('Boiled Egg', 'Boiled Egg'),
    'A23': ('Green Tea', 'Green Tea'),
    'A31': ('Brown Rice (steamed)', None),
    'A32': ('Beer – Bottled', None),
    'A33': ('Side Salad', None),
    'A41': ('Garlic Bread', None),
    'A42': ('Potato Chips', 'Potato Chips'),
    'A43': ('Savoury Biscuit (Sakata Seaweed cracker)', 'Savoury Biscuit'),
    'A51': ('Kimchi', 'Kimchi'),
    'A52': ('Galbi – Korean BBQ Marinated Beef Short Ribs', 'Galbi'),
    'A53': ('Pepsi Max Can', 'Pepsi Max Can'),
    'B11': ('Eggs on toast with butter', 'Eggs on toast'),
    'B12': ('Hamburger', 'Hamburger'),
    'B13': ('Bibimbap', 'Bibimbap'),
    'B21': ('Spaghetti Bolognese', 'Spaghetti Bo'),
    'B22': ('Beef Pho', 'Beef Pho'),
    'B23': ('Pearl Milk Tea (Full sugar)', 'Pearl Milk Tea'),
    'B31': ('Beef and Vegetable Stir Fry', 'Beef and Vege'),
}


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def verified_inputs():
    receipt = read(LOCKED / 'comparison_lock.json')
    inputs = [RAW / 'article.pdf', RAW / 'supplement.pdf', RUN / 'image_lock.json',
              RUN / 'figure_geometry.json', RUN / 'images_only.json',
              LOCKED / 'comparison_predictions.json', LOCKED / 'comparison_lock.json']
    for filename, expected in receipt['sources'].items():
        demand(sha(ROOT / filename) == expected, f'prediction source changed: {filename}')
    demand(sha(LOCKED / 'comparison_predictions.json') == receipt['predictions_sha256'],
           'predictions differ from blind lock')
    seals = read(RUN / 'image_lock.json')
    for f, h in ((RAW / 'supplement.pdf', 'pdf_sha256'), (RUN / 'images_only.json', 'images_sha256'),
                 (RUN / 'figure_geometry.json', 'geometry_sha256')):
        demand(sha(f) == seals[h], f'image lock failed for {f.name}')
    return {str(p.relative_to(ROOT)): sha(p) for p in inputs}


def confirm_pixels():
    geometries = read(RUN / 'figure_geometry.json')
    photos = {row['photo']: row for row in read(RUN / 'images_only.json')}
    mapped = {}
    with tempfile.TemporaryDirectory() as temp:
        for page, panel, count in ((6, 'A', 3), (7, 'B', 2)):
            prefix = Path(temp) / panel
            subprocess.run(['pdfimages', '-f', str(page), '-l', str(page), '-j',
                            str(RAW / 'supplement.pdf'), str(prefix)], check=True)
            strips = sorted(Path(temp).glob(f'{panel}-*.jpg'))
            demand(len(strips) == count, f'unexpected number of Figure S1 strips on page {page}')
            tiles = [Image.open(path).convert('RGB') for path in strips]
            demand(len({tile.width for tile in tiles}) == 1, 'strip width mismatch')
            sheet = Image.new('RGB', (tiles[0].width, sum(im.height for im in tiles)))
            top = 0
            for tile in tiles:
                sheet.paste(tile, (0, top))
                top += tile.height
            for row in (r for r in geometries if r['panel'] == panel):
                slot = f"{panel}{row['row']}{row['column']}"
                demand(row['page'] == page and slot not in mapped, f'bad coordinate: {slot}')
                src = photos[row['photo']]
                png = ROOT / src['path']
                demand(sha(png) == row['sha256'] == src['sha256'], f'bad crop hash: {slot}')
                rectangle = row['crop_native_xyxy']
                # Check that row/column is geometrically correct even when two photos are swapped.
                centre_x = (rectangle[0] + rectangle[2]) / (2 * sheet.width)
                centre_y = (rectangle[1] + rectangle[3]) / (2 * sheet.height)
                panel_rows = 5 if panel == 'A' else 3
                demand(int(centre_x * 3) + 1 == row['column'] and
                       int(centre_y * panel_rows) + 1 == row['row'], f'slot placement: {slot}')
                crop = sheet.crop(rectangle)
                with Image.open(png) as locked:
                    demand(locked.size == crop.size and
                           locked.convert('RGB').tobytes() == crop.tobytes(), f'pixel mismatch: {slot}')
                mapped[slot] = {'photo': row['photo'], 'sha256': src['sha256'],
                                'pdf_page': page, 'crop_native_xyxy': rectangle}
    demand(set(mapped) == set(SLOTS) and len(photos) == len(geometries) == 22, 'slot count')
    return mapped


def printed_rows():
    def page_text(page):
        return subprocess.check_output(['pdftotext', '-layout', '-f', str(page), '-l', str(page),
                                        str(RAW / 'article.pdf'), '-'], text=True)

    table9, table10a = page_text(19).split('Table 10. Energy output', 1)
    pages = {'A': [(19, table9)], 'B': [(19, table10a), (20, page_text(20))]}
    result = {}
    for slot, (_, anchor) in SLOTS.items():
        if anchor is None:
            continue
        candidates = []
        for page, txt in pages[slot[0]]:
            lines = txt.splitlines()
            for i, line in enumerate(lines):
                if not line.strip().startswith(anchor):
                    continue
                for numline in lines[i:i + 3]:
                    tokens = [t.replace('−', '-') for t in numline.split() if NUMBER.fullmatch(t)]
                    if len(tokens) == 9:
                        candidates.append((page, tokens))
                        break
        demand(len(candidates) == 1, f'expected exactly one original numeric row for {slot} {anchor}')
        page, tokens = candidates[0]
        delta, percentages = {}, {}
        for app, delta_txt, pct in zip(APPS, tokens[1::2], tokens[2::2]):
            demand((delta_txt == 'N/A') == (pct == 'N/A'), f'printed N/A inconsistent: {slot}/{app}')
            delta[app] = None if delta_txt == 'N/A' else int(delta_txt)
            percentages[app] = None if pct == 'N/A' else int(pct.rstrip('%'))
        result[slot] = {'table': 9 if slot[0] == 'A' else 10, 'article_page': page,
                        'reference_kJ': int(tokens[0]), 'printed_delta_kJ': delta,
                        'printed_percent_unused': percentages}
    demand(len(result) == 17, 'wrong number of whole-dish reference values')
    return result


def summarize(errors):
    if not errors:
        return {'n': 0, 'mae_kcal': None, 'median_ae_kcal': None, 'bias_kcal': None}
    absolute = [abs(x) for x in errors]
    return {'n': len(errors), 'mae_kcal': float(sum(absolute) / len(errors)),
            'median_ae_kcal': float(median(absolute)), 'bias_kcal': float(sum(errors) / len(errors))}


def audit():
    inputs = verified_inputs()
    crops = confirm_pixels()
    paper = printed_rows()
    blind = read(LOCKED / 'comparison_predictions.json')
    predictions = {row['photo']: row for row in blind['rows']}
    methods = list(blind['rows'][0]['methods'])
    demand(len(predictions) == 22 and len(methods) == 5, 'prediction coverage')
    rows, errors = {}, {}
    for slot, (name, _) in SLOTS.items():
        row = {**crops[slot], 'name': name, 'whole_table': paper.get(slot)}
        pred = predictions[row['photo']]
        demand(pred['sha256'] == row['sha256'] and set(pred['methods']) == set(methods),
               f'photo or method mismatch: {slot}')
        local = {m: pred['methods'][m]['meal_kcal'] for m in methods}
        row['locked_meal_kcal'] = local
        rows[slot] = row
        if slot not in paper:
            continue
        source = paper[slot]
        reference = Decimal(source['reference_kJ']) / KJ_PER_KCAL
        delta = source['printed_delta_kJ']
        app_values = {app: None if d is None else Decimal(source['reference_kJ'] + d) / KJ_PER_KCAL
                      for app, d in delta.items()}
        demand(all(v is None or v >= 0 for v in app_values.values()), 'negative app output')
        row['reference_kcal'] = float(reference)
        row['published_app_kcal'] = {a: float(v) if v is not None else None for a, v in app_values.items()}
        # Directly use the printed signed differences, avoiding rounded kcal or percentages.
        errors[slot] = {a: Decimal(d) / KJ_PER_KCAL for a, d in delta.items() if d is not None}
        errors[slot].update({m: Decimal(str(v)) - reference for m, v in local.items() if v is not None})
        row['signed_errors_kcal'] = {k: float(v) for k, v in errors[slot].items()}

    four = [slot for slot, e in errors.items() if all(app in e for app in APPS)]
    demand(len(four) == 9, 'four-app intersection differs from nine')

    def subset_stats(keys, method):
        slots = [s for s in keys if method in errors[s]]
        return {'slots': slots, **summarize([errors[s][method] for s in slots])}

    pairs = {}
    for app in APPS:
        pairs[app] = {}
        for method in methods:
            slots = [s for s, e in errors.items() if app in e and method in e]
            differences = [abs(errors[s][method]) - abs(errors[s][app]) for s in slots]
            pairs[app][method] = {
                'slots': slots, 'app': subset_stats(slots, app), 'local': subset_stats(slots, method),
                'lower_ae_local_tie_app': [sum(d < 0 for d in differences), sum(d == 0 for d in differences),
                                           sum(d > 0 for d in differences)],
                'local_minus_app_mean_ae_kcal': float(sum(differences) / len(slots)) if slots else None,
                'local_minus_app_median_ae_difference_kcal': float(median(differences)) if slots else None,
            }
    all_methods = [*APPS, *methods]
    common = {}
    for m in methods:
        slots = [s for s in four if m in errors[s]]
        common[m] = {k: subset_stats(slots, k) for k in (*APPS, m)}
    audit_path = OUT / 'audit.json'
    write(audit_path, {
        'doi': '10.3390/nu16152573', 'kJ_per_kcal': str(KJ_PER_KCAL),
        'source': 'Figure S1 pp. 6–7 and Table S2 pp. 4–5 (supplement); Tables 9–10 pp. 19–20 (article).',
        'method': 'Visual 22-slot map; Poppler source JPEG re-extraction and exact decoded RGB checks. '
                  'All 17 whole-dish rows independently parsed from the printed PDF. '
                  'Food-record reference plus signed kJ difference gives historical app energy. '
                  'Unavailable energy stays missing; a numeric zero remains a valid observation.',
        'inputs_sha256': inputs, 'cases': rows,
        'no_whole_dish_reference': [s for s in rows if s not in paper],
        'all_available': {k: subset_stats(errors, k) for k in all_methods},
        'four_app_common_slots': four, 'four_app_common': {k: subset_stats(four, k) for k in all_methods},
        'four_apps_and_each_local_on_identical_slots': common, 'each_app_vs_each_local': pairs,
        'app_numeric_zero': {a: [s for s in errors if rows[s]['published_app_kcal'][a] == 0] for a in APPS},
        'app_NA_with_reference': {a: [s for s in errors if a not in errors[s]] for a in APPS},
    })
    write(OUT / 'audit_lock.json', {'script_sha256': sha(Path(__file__)), 'audit_sha256': sha(audit_path),
                                    'inputs_sha256': inputs})
    print(f'{len(crops)} pixel-identical crops; {len(paper)} source meals; {len(four)} four-app photos.')
    print(f'{audit_path.relative_to(ROOT)} sha256={sha(audit_path)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit'])
    parser.parse_args()
    audit()
