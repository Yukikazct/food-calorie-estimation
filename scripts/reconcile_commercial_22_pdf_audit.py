"""Compare two completed, signed commercial-photo calculations without invoking either scorer."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/commercial_nutrients_2024_v1'
INDEPENDENT = RUN / 'independent_pdf_verification'
PRIMARY = RUN / 'paired_locked_v1'
APPS = ('MyFitnessPal', 'Foodvisor', 'HealthifyMe', 'Fastic')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(left, right, location):
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        equal = math.isclose(left, right, rel_tol=0, abs_tol=1e-9)
    else:
        equal = left == right
    if not equal:
        raise ValueError(f'{location}: {left!r} != {right!r}')


def reconcile():
    docs = {'pdf_audit': INDEPENDENT / 'audit.json', 'pdf_lock': INDEPENDENT / 'audit_lock.json',
            'paired_rows': PRIMARY / 'paired_cases.json', 'primary_metrics': PRIMARY / 'metrics.json',
            'primary_lock': PRIMARY / 'score_lock.json'}
    hashes = {name: sha(path) for name, path in docs.items()}
    independent = read(docs['pdf_lock'])
    primary = read(docs['primary_lock'])
    same(hashes['pdf_audit'], independent['audit_sha256'], 'independent audit lock')
    same(sha(ROOT / 'scripts/verify_commercial_22_from_pdf.py'), independent['script_sha256'], 'verifier lock')
    same(hashes['primary_metrics'], primary['metrics_sha256'], 'primary metrics lock')
    same(hashes['paired_rows'], primary['rows_sha256'], 'primary rows lock')
    pdf = read(docs['pdf_audit'])
    rows = pdf['cases']
    main_cases = read(docs['paired_rows'])
    same(len(main_cases), len(rows), 'photo count')
    methods = list(rows['A11']['locked_meal_kcal'])
    for row in main_cases:
        slot = row['figure_slot']
        original = rows[slot]
        same(row['photo'], original['photo'], slot)
        normalize = lambda name: re.sub(r'[^a-z0-9]', '', name.lower())
        same(normalize(row['case']), normalize(original['name']), f'{slot} name')
        tab = original['whole_table']
        same(row['source_reference_kj'], tab['reference_kJ'] if tab else None, f'{slot} ref kJ')
        same(row['reference_kcal'], original.get('reference_kcal'), f'{slot} ref kcal')
        for app in APPS:
            value = original.get('published_app_kcal', {}).get(app)
            if tab is None:
                state = 'whole_photo_row_not_published'
            elif value is None:
                state = 'published_NA_not_identified_or_not_applicable'
            else:
                state = 'numeric'
            same(row['app_status'][app], state, f'{slot} {app} status')
            same(row['energy'][app], value, f'{slot} {app} kcal')
        for model, v in original['locked_meal_kcal'].items():
            same(row['energy'][model], v, f'{slot} {model} kcal')

    def verify_group(group, panel, requested):
        eligible = {s: r for s, r in rows.items() if s.startswith(panel)}
        available = {s: r['signed_errors_kcal'] for s, r in eligible.items() if 'signed_errors_kcal' in r}
        paired_slots = [s for s, errors in available.items() if all(m in errors for m in requested)]
        ids = [rows[s]['photo'] for s in paired_slots]
        same(group['ids'], ids, f'{panel} {requested} ids')
        same(group['photographs'], len(eligible), 'domain size')
        same(group['published_energy_references'], len(available), 'reference count')
        same(group['paired_n'], len(ids), 'paired sample size')
        for m in requested:
            e = [available[s][m] for s in paired_slots]
            a = [abs(x) for x in e]
            actual = group['kcal'][m]
            same(actual['n'], len(e), 'system sample size')
            same(group['available_by_system'][m], sum(m in errors for errors in available.values()), 'coverage')
            same(actual['mae'], mean(a) if e else None, 'MAE')
            same(actual['median_absolute_error'], median(a) if e else None, 'median AE')
            same(actual['signed_bias'], mean(e) if e else None, 'bias')
        if len(requested) == 2:
            model, app = requested
            delta = [abs(available[s][model]) - abs(available[s][app]) for s in paired_slots]
            same(group['local_minus_commercial_mae_kcal'], mean(delta) if delta else None, 'paired gap')
            same(group['local_smaller'], sum(x < 0 for x in delta), 'model smaller')
            same(group['equal'], sum(x == 0 for x in delta), 'ties')
            same(group['commercial_smaller'], sum(x > 0 for x in delta), 'app smaller')

    metrics = read(docs['primary_metrics'])
    groups = 0
    for domain, panel in [('all_22', ''), ('single_panel_A', 'A'), ('mixed_panel_B', 'B')]:
        source = metrics['energy'][domain]
        for model in (*APPS, *methods):
            verify_group(source['individual_energy_coverage'][model], panel, [model])
            groups += 1
        for model in methods:
            for app in APPS:
                verify_group(source['each_local_vs_each_commercial'][model][app], panel, [model, app])
                groups += 1
            verify_group(source['all_four_apps_plus_one_local'][model], panel, [*APPS, model])
            groups += 1
        verify_group(source['all_four_apps_common'], panel, list(APPS))
        groups += 1

    influence = {}
    local = 'foodcal_cafe1_selected_research'
    for app in APPS:
        common = pdf['four_app_common_slots']
        local_ae = {s: abs(rows[s]['signed_errors_kcal'][local]) for s in common}
        app_ae = {s: abs(rows[s]['signed_errors_kcal'][app]) for s in common}
        def calc(slots):
            diffs = [local_ae[s] - app_ae[s] for s in slots]
            return {'n': len(slots), 'local_mae': mean(local_ae[s] for s in slots),
                    'app_mae': mean(app_ae[s] for s in slots), 'mean_paired_ae_difference': mean(diffs),
                    'local_smaller': sum(x < 0 for x in diffs), 'app_smaller': sum(x > 0 for x in diffs)}
        influence[app] = {'all_nine': calc(common), 'omit_one_slot': {
            s: calc([t for t in common if t != s]) for s in common}}
    confidence = {
        'status': 'pass', 'input_sha256': hashes,
        'reconciliation_script_sha256': sha(Path(__file__)), 'photo_rows': len(main_cases),
        'all_22_A15_B7_energy_groups_compared': groups, 'absolute_tolerance_kcal': 1e-9,
        'checked': ['identity and source printed name', 'reference kJ and kcal',
                    'historic app N/A, unpublished and numeric including zero', 'all five locked model energies',
                    'subset IDs, denominators and coverage', 'MAE, median absolute error, signed bias',
                    'local-vs-commercial paired mean differences and wins / ties / losses'],
        'cafe1_vs_historical_apps_on_nine_image_sensitivity': influence,
    }
    path = INDEPENDENT / 'reconciliation.json'
    path.write_text(json.dumps(confidence, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'{len(rows)} photo rows, {groups} energy groupings agree to 1e-9 kcal; {path.relative_to(ROOT)}')


if __name__ == '__main__':
    reconcile()
