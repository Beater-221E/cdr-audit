#!/usr/bin/env python3
"""Isolated post-hoc near-zero sensitivity; never rewrites the all-user audit."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import analyze_coverage_geometry_v9 as original


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/coverage_mechanism_v9/geometry'
OUTPUT = BASE / 'numerical_sensitivity_1e12'
THRESHOLD = 1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    return float(value) if value not in ('', 'None') else None


def summarize(rows, feature):
    group = [r for r in rows if original.finite(r[feature])]
    x = np.asarray([r[feature] for r in group])
    y = np.asarray([r['P1'] for r in group])
    history = np.asarray([r['history_length'] for r in group])
    domains = np.asarray([r['domain'] for r in group])
    dnum = (domains == sorted(set(domains))[-1]).astype(float)
    rho, adjusted = original.rank_correlations(x, y, history, dnum)
    return dict(users=len(group), median=float(np.median(x)),
                P1_spearman=float(rho), P1_partial_rank_domain_history=float(adjusted))


def main():
    paths = [BASE / 'per_user_geometry_and_outcomes.csv', BASE / 'results.json',
             BASE / 'DONE.json', Path(original.__file__).resolve()]
    before = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    with paths[0].open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in (*original.FEATURES, 'state_b_norm', 'P1', 'history_length'):
            row[key] = number(row[key])
    assert len(rows) == 2000
    included = [r for r in rows if r['state_b_norm'] >= THRESHOLD]
    excluded = [r for r in rows if r['state_b_norm'] < THRESHOLD]
    table = []
    for feature in original.FEATURES:
        a, b = summarize(rows, feature), summarize(included, feature)
        table.append(dict(feature=feature, all_users=a['users'], sensitivity_users=b['users'],
            all_median=a['median'], sensitivity_median=b['median'],
            all_P1_spearman=a['P1_spearman'], sensitivity_P1_spearman=b['P1_spearman'],
            P1_spearman_delta=b['P1_spearman'] - a['P1_spearman'],
            all_P1_partial_rank_domain_history=a['P1_partial_rank_domain_history'],
            sensitivity_P1_partial_rank_domain_history=b['P1_partial_rank_domain_history']))
    result = dict(status='completed_exploratory_numerical_sensitivity',
        criterion='Exclude state_b_norm < 1e-12 only from this sensitivity; all-user ITT remains the main analysis.',
        threshold=THRESHOLD, original_users=len(rows), sensitivity_users=len(included),
        excluded_users=len(excluded),
        excluded_geometry=[{key: r[key] for key in ('request_id', 'domain', 'history_length', 'state_b_norm')}
                           for r in excluded],
        estimates=table, bootstrap_repetitions=0, model_calls=0,
        limitations=['Post-hoc numerical sensitivity requested after the all-user analysis.',
                     'Point estimates only: no new confidence intervals or significance claims.',
                     'The all-user analysis, outcome failures and original ITT denominator are unchanged.',
                     'Linear and NNLS residuals are algebraic reconstruction, not semantic coverage.'],
        source_sha256=before, script_sha256=sha(Path(__file__).resolve()))
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in paths}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original.write(OUTPUT / 'results.json', result)
    original.csv_write(OUTPUT / 'point_estimates.csv', table)
    original.write(OUTPUT / 'DONE.json', dict(status=result['status'],
        original_inputs_unchanged=True, model_calls=0,
        output_sha256={name: sha(OUTPUT / name) for name in ('results.json', 'point_estimates.csv')}))
    print(json.dumps(dict(excluded_users=len(excluded), sensitivity_users=len(included),
        max_abs_P1_rho_change=max(abs(r['P1_spearman_delta']) for r in table),
        output=str(OUTPUT)), indent=2))


if __name__ == '__main__':
    main()
