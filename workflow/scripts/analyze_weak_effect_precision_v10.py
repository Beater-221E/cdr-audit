#!/usr/bin/env python3
"""Offline, descriptive precision audit; does not select heads or call models."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/feature_salience_v10/weak_effect_precision.json'


def read(path):
    return json.loads((ROOT / path).read_text())


def stats(values):
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    return dict(n=n, mean=mean, paired_sd=sd, iid_user_se=se,
                normal_ci95=[mean - 1.95996398454 * se, mean + 1.95996398454 * se],
                positive_n=sum(v > 1e-12 for v in values),
                negative_n=sum(v < -1e-12 for v in values),
                metric_zero_n=sum(abs(v) <= 1e-12 for v in values),
                mean_absolute_delta=statistics.mean(map(abs, values)),
                positive_contribution=sum(max(v, 0) for v in values) / n,
                negative_contribution=sum(min(v, 0) for v in values) / n)


def scenarios(sd):
    return {
        'assumptions': 'Independent users; unchanged paired variance; normal approximation; two-sided alpha .05; one prespecified contrast; 80% power. Scenarios, not retrospective power or guaranteed sample requirements. Multiplicity, model shift, and head-selection uncertainty not included.',
        'minimum_effect_grid': [dict(delta=d, approximate_users=math.ceil(((1.95996398454 + .84162123357) * sd / d) ** 2)) for d in [.02, .015, .01, .005, .002]],
        'ci_halfwidth_grid': [dict(halfwidth=h, approximate_users=math.ceil((1.95996398454 * sd / h) ** 2)) for h in [.01, .005, .0025]],
    }


def contrast(table, weights, field):
    return [sum(w * float(methods[m][field]) for m, w in weights.items()) for methods in table.values()]


def main():
    sources = [
        'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/per_user_metrics.csv',
        'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/results.json',
        'runs/evidence_complement_v8/local_qwen7b_v1/api/confirmation/predictions.jsonl',
        'runs/evidence_complement_v8/prepared/labels.json',
        'runs/evidence_complement_v8/local_qwen7b_v1/report/results.json',
        'reports/feature_salience_v10/pilot/per_user.csv',
        'reports/feature_salience_v10/pilot/results.json',
        'runs/feature_salience_v10/pilot_v1/predictions.jsonl',
    ]
    report = dict(schema='weak_effect_precision_v10_v1', new_model_calls=0,
                  warning='Descriptive analysis of existing outcomes, not a new confirmatory test. Metric unchanged does not mean ranking unchanged. Do not select responders using held-out labels.',
                  source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
                  analyses=[])
    table = {}
    with (ROOT / sources[0]).open() as f:
        for row in csv.DictReader(f):
            table.setdefault(row['user_id'], {})[row['method']] = row
    v7 = read(sources[1])
    tests = v7['primary_tests'] + v7['exploratory_contrasts'][:1]
    for test in tests:
        values = contrast(table, test['coefficients'], 'ndcg_at_10')
        row = dict(experiment='v7', id=test['id'], weights=test['coefficients'], **stats(values))
        assert abs(row['mean'] - test['estimate']) < 1e-12
        row['original_report_ci95'] = test['ci95_marginal']
        row['planning_scenarios'] = scenarios(row['paired_sd'])
        report['analyses'].append(row)
    labels = read(sources[3])
    table = {}
    for line in (ROOT / sources[2]).read_text().splitlines():
        row = json.loads(line)
        target = labels[row['request_id']]['target_id']
        ranking = row['ranking'][:10]
        row['ndcg_at_10'] = 1 / math.log2(ranking.index(target) + 2) if target in ranking else 0
        table.setdefault(row['user_id'], {})[row['method']] = row
    v8 = read(sources[4])
    for test in v8['contrasts'][:2]:
        values = contrast(table, test['weights'], 'ndcg_at_10')
        row = dict(experiment='v8', id=test['contrast'], weights=test['weights'], **stats(values))
        assert abs(row['mean'] - test['mean']) < 1e-12
        row['original_report_ci95'] = test['ci95']
        row['planning_scenarios'] = scenarios(row['paired_sd'])
        report['analyses'].append(row)
    table = {}
    with (ROOT / sources[5]).open() as f:
        for row in csv.DictReader(f):
            table.setdefault(row['user_id'], {})[row['method']] = row
    v10 = read(sources[6])
    for test in v10['feature_contrasts']:
        if test['id'] not in ['primary_D_ln2', 'exploratory_D_ln10']:
            continue
        values = contrast(table, test['coefficients'], 'feature_direction')
        row = dict(experiment='v10', id=test['id'], **stats(values))
        assert abs(row['mean'] - test['pipeline']['mean']) < 1e-12
        row['original_report_ci95'] = test['pipeline']['ci95']
        row['small_sample_warning'] = '16 development users; sparse changes. Variance and effect estimates unstable; no planning sample size is recommended from this pilot.'
        report['analyses'].append(row)
    preds = {}
    for line in (ROOT / sources[7]).read_text().splitlines():
        row = json.loads(line)
        preds.setdefault(row['user_id'], {})[row['method']] = row
    report['v10_repeatability'] = dict(users=len(preds),
        sham_repeat_identical_ranking=sum(p['sham']['ranking'] == p['sham_repeat']['ranking'] for p in preds.values()),
        sham_repeat_identical_output_ids=sum(p['sham']['output_token_ids'] == p['sham_repeat']['output_token_ids'] for p in preds.values()),
        weak_A_vs_B_ranking_changed=sum(p['steer_A_ln2']['ranking'] != p['steer_B_ln2']['ranking'] for p in preds.values()))
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    for row in report['analyses']:
        print(row['experiment'], row['id'], 'n', row['n'], 'mean', round(row['mean'], 7), 'sd', round(row['paired_sd'], 7), 'se', round(row['iid_user_se'], 7), 'positive/negative/zero', row['positive_n'], row['negative_n'], row['metric_zero_n'])
        if 'planning_scenarios' in row:
            print(row['planning_scenarios']['minimum_effect_grid'])
    print(report['v10_repeatability'])
    print(OUT)


if __name__ == '__main__':
    main()
