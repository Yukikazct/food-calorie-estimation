"""Replay Table S2 serving units and substitute one recorded quantity at a time.

This retrospective paired arithmetic uses already frozen estimates and the historical
food records. It makes no new predictions and uses no commercial-app portion weights.
"""

import hashlib
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/commercial_nutrients_2024_v1'
AUDIT = RUN / 'independent_pdf_verification'
LOCKED = ROOT / 'runs/commercial_22_local_models_v1'
SUPPLEMENT = ROOT / 'data/raw/commercial_nutrients_2024_v1/supplement.pdf'

# Printed order of dishes in Table S2, independently mapped to the inspected Figure S1.
# Number of lines in the left cell; only the eggs-on-toast recipe has three serving-unit cells.
PAGE_LAYOUT = {
    4: [('B11', 'Eggs on toast', 1), ('A11', 'Latte Coffee', 1), ('B12', 'Hamburger', 2),
        ('A53', 'Pepsi Max', 1), ('A42', 'Potato Chips', 1), ('B21', 'Spaghetti Bolognese', 1),
        ('A41', 'Garlic Bread', 1), ('A33', 'Side Salad', 1), ('A32', 'Beer', 1),
        ('A12', 'Vanilla Ice Cream', 1)],
    5: [('A31', 'Brown Rice', 1), ('B31', 'Beef and Vegetable Stir Fry', 3), ('A23', 'Green Tea', 1),
        ('B22', 'Beef Pho', 2), ('A13', 'Iced Tea', 1), ('A43', 'Savoury Biscuit', 1),
        ('B13', 'Bibimbap', 3), ('A52', 'Galbi', 2), ('A51', 'Kimchi', 1),
        ('B23', 'Pearl Milk Tea', 1), ('A21', 'Instant Cup Noodles', 1), ('A22', 'Boiled Egg', 1)],
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def servings():
    pdf = subprocess.check_output(['pdftotext', '-bbox-layout', '-f', '4', '-l', '5', str(SUPPLEMENT), '-'])
    pages = ET.fromstring(pdf).findall('.//{*}page')
    result = {}
    for number, page in enumerate(pages, start=4):
        fields = []
        for line in page.findall('.//{*}line'):
            x0, x1, y = map(float, [line.get('xMin'), line.get('xMax'), line.get('yMin')])
            txt = ' '.join(w.text for w in line.findall('{*}word'))
            fields.append((x0, x1, y, txt))
        units = sorted((y, t) for x0, _, y, t in fields if x0 > 580 and t != 'Amount')
        dish_lines = sorted((y, t) for _, x1, y, t in fields if x1 < 290)
        i = 0
        for slot, anchor, height in PAGE_LAYOUT[number]:
            first = [k for k, (_, t) in enumerate(dish_lines) if t.startswith(anchor)]
            require(len(first) == 1, f'could not find unique dish {slot}')
            label = dish_lines[first[0]:first[0] + height]
            count = 3 if slot == 'B11' else 1
            values = units[i:i + count]
            i += count
            require(len(values) == count, 'amount count')
            require(abs(mean(y for y, _ in label) - mean(y for y, _ in values)) < 1.0,
                    f'printed serving does not vertically match dish {slot}')
            strings = [v for _, v in values]
            if count > 1:
                kind, grams = 'mixed serving units', None
            elif 'mL' in strings[0]:
                kind, grams = 'mL', None
            elif 'egg' in strings[0].lower():
                kind, grams = 'egg count', None
            else:
                match = re.search(r'(\d+)\s*g\b', strings[0])
                require(match is not None, 'unknown amount unit: ' + strings[0])
                kind, grams = 'g', int(match[1])
            result[slot] = {'page': number, 'printed_name': ' '.join(t for _, t in label),
                            'printed_amount_fields': strings, 'kind': kind, 'reference_g': grams}
        require(i == len(units), f'unmatched serving amount on page {number}')
    return result


def stats(values):
    values = list(values)
    a = [abs(x) for x in values]
    return {'n': len(values), 'mae': mean(a) if a else None, 'median_ae': median(a) if a else None,
            'signed_bias': mean(values) if values else None}


def diagnose():
    files = [SUPPLEMENT, AUDIT / 'audit.json', AUDIT / 'audit_lock.json',
             LOCKED / 'comparison_predictions.json', LOCKED / 'comparison_lock.json']
    require(sha(files[1]) == read(files[2])['audit_sha256'], 'independent reference changed')
    require(sha(files[3]) == read(files[4])['predictions_sha256'], 'energy/mass prediction lock changed')
    audited = read(files[1])
    require(sha(SUPPLEMENT) == audited['inputs_sha256'][str(SUPPLEMENT.relative_to(ROOT))], 'supplement lock')
    models = {r['photo']: r for r in read(files[3])['rows']}
    cells = servings()
    require(set(cells) == set(audited['cases']), 'S2 coverage')
    rows = {}
    for slot, record in cells.items():
        base = audited['cases'][slot]
        outputs = models[base['photo']]
        require(outputs['sha256'] == base['sha256'], f'photo mismatch: {slot}')
        g, kcal = record['reference_g'], base.get('reference_kcal')
        methods = {}
        for name, pred in outputs['methods'].items():
            pg, pk = pred['meal_g'], pred['meal_kcal']
            diagnostics = {'native_g': pg, 'native_kcal': pk}
            if g is not None and pg is not None:
                diagnostics['signed_error_g'] = pg - g
            if all(x is not None and x > 0 for x in (g, kcal, pg)) and pk is not None and pk >= 0:
                pred_density, recorded_density = pk / pg, kcal / g
                from_mass = g * pred_density
                from_density = pg * recorded_density
                diagnostics.update({
                    'implicit_native_kcal_per_100g': 100 * pred_density,
                    'energy_with_reference_grams_kcal': from_mass,
                    'energy_with_reference_density_kcal': from_density,
                    'matched_signed_error_kcal': {'native': pk - kcal, 'reference_g_only': from_mass - kcal,
                                                  'reference_density_only': from_density - kcal},
                })
            methods[name] = diagnostics
        rows[slot] = {**record, 'photo': base['photo'], 'reference_kcal': kcal,
                      'reference_record_kcal_per_100g': (100 * kcal / g if g and kcal is not None else None),
                      'methods': methods}

    gram_slots = [s for s, r in rows.items() if r['reference_g'] is not None]
    joint = [s for s in gram_slots if rows[s]['reference_kcal'] is not None]
    require(len(gram_slots) == 14 and len(joint) == 10, 'reference availability')
    method_names = list(next(iter(rows.values()))['methods'])
    gram_stats, energy = {}, {}
    for title, keep in [('all', set(rows)), ('without_instant_noodles', set(rows) - {'A21'})]:
        gram_stats[title], energy[title] = {}, {}
        for m in method_names:
            g_slots = [s for s in gram_slots if s in keep and 'signed_error_g' in rows[s]['methods'][m]]
            gram_stats[title][m] = {'slots': g_slots, **stats(rows[s]['methods'][m]['signed_error_g'] for s in g_slots)}
            slots = [s for s in joint if s in keep and 'matched_signed_error_kcal' in rows[s]['methods'][m]]
            es = [rows[s]['methods'][m]['matched_signed_error_kcal'] for s in slots]
            groups = {mode: stats(e[mode] for e in es)
                      for mode in ('native', 'reference_g_only', 'reference_density_only')}
            for mode in ('reference_g_only', 'reference_density_only'):
                changes = [abs(e[mode]) - abs(e['native']) for e in es]
                groups[mode]['lower_tie_higher_ae_vs_native'] = [sum(d < 0 for d in changes),
                                                               sum(d == 0 for d in changes),
                                                               sum(d > 0 for d in changes)]
            energy[title][m] = {'slots': slots, **groups}

    # Separately verify the original (not substituted) gram scores against the signed main analysis.
    primary = RUN / 'paired_locked_v1'
    require(sha(primary / 'metrics.json') == read(primary / 'score_lock.json')['metrics_sha256'], 'main metrics lock')
    original = read(primary / 'metrics.json')['local_mass_only']
    for title, main_key in [('all', 'all_S2_gram_records'),
                            ('without_instant_noodles', 'sensitivity_excluding_preparation_water_unspecified')]:
        for m in method_names:
            ours, their = gram_stats[title][m], original[m][main_key]
            require(sorted(rows[s]['photo'] for s in ours['slots']) == sorted(their['ids']), 'gram subset')
            for left, right in [('n', 'n'), ('mae', 'mae'), ('median_ae', 'median_absolute_error'),
                                ('signed_bias', 'signed_bias')]:
                a, b = ours[left], their['g'][right]
                require(a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-9, rel_tol=0)),
                        f'gram statistic {m}/{title}/{left}')
    app_g = read(primary / 'metrics.json')['commercial_grams_available']
    require(app_g is False, 'unexpected commercial portion data')
    all_files = [*files, primary / 'metrics.json', primary / 'score_lock.json', Path(__file__)]
    output = {
        'design': 'Retrospective arithmetic on locked whole-serving estimates. Each method uses its own '
                  'identical photo subset for its three conditions. Mass from Table S2 is a food-record '
                  'amount. Reference energy divided by Table S2 grams gives an effective density of the '
                  'recorded preparation. Native kcal/predicted grams is an implied density even for separate '
                  'model heads. The substitutions are diagnostics, not observable model inputs, user '
                  'measurements, projected app accuracy, independently measured chemistry, or causal effects.',
        'units': 'g, kcal, kcal/100g',
        'formulas': {'native': 'native_kcal', 'reference_g_only': 'reference_g * native_kcal / native_g',
                     'reference_density_only': 'native_g * reference_kcal / reference_g'},
        'inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in all_files},
        'whole_gram_slots': gram_slots, 'both_reference_slots': joint, 'cases': rows,
        'independent_native_gram_scores': gram_stats, 'paired_energy_diagnostics': energy,
        'commercial_predicted_grams_published': app_g,
    }
    target = AUDIT / 'recorded_mass_and_density.json'
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'{len(rows)} S2 entries; {len(gram_slots)} whole-gram rows; {len(joint)} paired g-and-kcal records.')
    print(f'{target.relative_to(ROOT)} sha256={sha(target)}')
    for title, results in energy.items():
        for m, data in results.items():
            print(title, m, len(data['slots']), [data[k]['mae'] for k in ('native', 'reference_g_only', 'reference_density_only')])


if __name__ == '__main__':
    diagnose()
