#!/usr/bin/env python3
"""Export unified evidence only after all experiments and independent audit pass."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/memory_boundary_supplement_v1'
RUN = ROOT / 'runs/memory_boundary_supplement_v1'
P1 = RUN / 'p1_reader_replication/recovery_v2/execution/p1_reader_replication'
DELTA = 0.01


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, obj):
    with path.open('x') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def csv_new(path, rows, fields):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def interpret(effect, interval, metric):
    low, high = effect[interval]
    practical = metric == 'ndcg10'
    return {
        'interval_used': interval,
        'direction': 'positive' if low > 0 else 'negative' if high < 0 else 'unresolved',
        'practical_threshold_metric': 'ndcg10' if practical else None,
        'practical_threshold': DELTA if practical else None,
        'excludes_gain_ge_0_01': high < DELTA if practical else None,
        'excludes_harm_ge_0_01': low > -DELTA if practical else None,
        'interval_within_plus_minus_0_01': low >= -DELTA and high <= DELTA if practical else None,
        'formal_equivalence_test': False,
    }


def make_effect(setting, comparison, metric, effect, role, interval='ci95'):
    row = {'setting': setting, 'comparison': comparison, 'metric': metric,
           'estimate': effect['estimate'], 'role': role,
           'ci95_low': effect['ci95'][0], 'ci95_high': effect['ci95'][1],
           'ci97_5_low': effect.get('ci97_5', [None, None])[0],
           'ci97_5_high': effect.get('ci97_5', [None, None])[1]}
    row.update(interpret(effect, interval, metric))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--plot-only', action='store_true', help='Render plots from already exported, hash-matched evidence')
    args = parser.parse_args()
    audit_path = REPORT / 'independent_completed_audit.json'
    if not audit_path.exists():
        raise SystemExit('not_ready: independent all-completed audit does not exist')
    audit = read(audit_path)
    if audit.get('passed') is not True or audit.get('scope') != 'all_completed_experiments':
        raise SystemExit('not_ready: independent all-completed audit has not passed')
    if read(RUN / 'p1_reader_replication/recovery_v2/FINISHED.json')['passed'] is not True:
        raise SystemExit('not_ready: P1 is not successfully complete')
    if read(RUN / 'p2_cf_fields/FINISHED.json')['passed'] is not True:
        raise SystemExit('not_ready: P2 is not successfully complete')
    paths = {
        'original': ROOT / 'runs/cross_domain_memory_use_v1/analysis/confirmation.json',
        'p1': P1 / 'analysis.json',
        'p2': RUN / 'p2_cf_fields/analysis.json',
        'ai': REPORT / 'ai_review/summary.json',
        'literature': REPORT / 'literature_evidence_verified.json',
        'independent_audit': audit_path,
        'bootstrap_implementation_audit': REPORT / 'bootstrap_implementation_audit.json',
    }
    for k in ('p1', 'p2'):
        if sha(paths[k]) != audit[k]['analysis_sha256']:
            raise ValueError('Analysis changed since audit: ' + k)
    original, p1, p2 = [read(paths[k]) for k in ('original', 'p1', 'p2')]
    ai = read(paths['ai'])
    if sha(paths['ai']) != audit['ai']['summary_sha256']:
        raise ValueError('AI summary changed since independent audit')
    original_means = original['primary_cf_fallback']['methods']
    for obj in (p1, p2):
        for arm in ('L0', 'LF', 'LM'):
            for metric in ('ndcg10', 'hr10'):
                if not math.isclose(original_means[arm][metric], obj['main']['means']['original_' + arm][metric], abs_tol=1e-12):
                    raise ValueError('Original mean disagrees with independently checked follow-up')

    means = []
    for arm, values in original_means.items():
        means.append({'setting': 'original_Qwen_CF_fields', 'arm': arm, 'n': 840, **values})
    for setting, obj in (('P1_Mistral_CF_fields', p1), ('P2_Qwen_without_CF_fields', p2)):
        for arm in ('L0', 'LF', 'LM'):
            means.append({'setting': setting, 'arm': arm, 'n': obj['n_users'],
                          **obj['main']['means']['current_' + arm]})
    for arm in ('BF_competitive', 'BM_competitive'):
        if not math.isclose(original['competitive_dev_selected_ndcg10'][arm],
                            original_means['C']['ndcg10'], abs_tol=1e-12):
            raise ValueError('Competitive fusion no longer agrees with its lambda-zero CF construction')
        means.append({'setting': 'original_competitive_lambda_0', 'arm': arm,
                      'n': 840, 'derived_from_lambda_zero': True, **original_means['C']})

    effects = []
    for name, effect in original['primary_cf_fallback']['effects'].items():
        effects.append(make_effect('original_Qwen_CF_fields', name, 'ndcg10', effect,
                                   'original_sole_primary' if name == 'J' else 'explanatory'))
    for setting, obj, primary in (
            ('P1_Mistral_CF_fields', p1, 'current_LM_minus_LF'),
            ('P2_Qwen_without_CF_fields', p2, 'interaction_LM_minus_LF')):
        for comparison, metrics in obj['main']['comparisons'].items():
            if comparison.startswith('original_'):
                continue  # The frozen original analysis supplies its official intervals.
            for metric, effect in metrics.items():
                is_primary = comparison == primary and metric == 'ndcg10'
                effects.append(make_effect(setting, comparison, metric, effect,
                    'supplement_prespecified_primary' if is_primary else 'explanatory',
                    'ci97_5' if is_primary else 'ci95'))

    sensitivities = {'original': {name: {
        'role': 'sensitivity_not_new_primary', 'interval_used': 'ci95',
        'analysis': original[name],
    } for name in ('strict_zero_sensitivity', 'common_valid_sensitivity',
                   'no_summary_fallback_sensitivity')}}
    for label, obj in (('p1', p1), ('p2', p2)):
        sensitivities[label] = {}
        for name, subset in {'main': obj['main'], **obj['sensitivities']}.items():
            comparisons = subset.get('comparisons', {})
            sensitivities[label][name] = {
                'n_users': subset['n_users'],
                'role': 'reference_main' if name == 'main' else 'sensitivity_not_new_primary',
                'interval_policy': 'retain both CI levels; sensitivity is not an additional primary test',
                'comparisons': {key: comparisons[key] for key in (
                    'current_LM_minus_LF', 'current_LM_minus_L0', 'current_LF_minus_L0',
                    'current_LM_minus_C', 'interaction_LM_minus_LF') if key in comparisons}}

    output = {
        'schema': 'completed-memory-boundary-evidence-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'exporter': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__))},
        'all_planned_supplement_components_complete': True,
        'source_hashes': {k: {'path': str(p), 'sha256': sha(p)} for k, p in paths.items()},
        'means': means, 'effects': effects, 'sensitivities': sensitivities,
        'original_primary_J_components': {k: original['primary_cf_fallback']['effects'][k]
                                          for k in ('J', 'LM-L0', 'BM-C')},
        'original_explanatory_I': original['primary_cf_fallback']['effects']['I'],
        'format_audit': {'original': original['invalid_counts'], 'p1': p1['format_audit'], 'p2': p2['format_audit']},
        'change_distributions': {k: obj['main']['ndcg_change_distributions'] for k, obj in (('p1', p1), ('p2', p2))},
        'hit_transitions': {k: obj['main']['hit_transitions'] for k, obj in (('p1', p1), ('p2', p2))},
        'by_target_domain': {k: obj['by_target_domain'] for k, obj in (('p1', p1), ('p2', p2))},
        'by_target_domain_role': 'explanatory_subgroups_not_new_primary',
        'cf_hit_strata_exploratory': {k: obj['cf_hit_strata'] for k, obj in (('p1', p1), ('p2', p2))},
        'ai_review': {'n_cases': ai['n_cases'], 'n_ai_reviews': ai['n_ai_reviews'],
                     'human_annotation': False, 'summary_factuality_independently_human_verified': False,
                     'agreement': ai['agreement'], 'per_reviewer': ai['per_reviewer'],
                     'n_cases_with_disagreement': ai['n_cases_with_disagreement'],
                     'outcome_strata_descriptive_only': ai['outcome_strata_descriptive_only']},
        'scope': {
            'users_shared_across_all_reader_conditions': 840,
            'independent_new_users': False, 'target_history_available_via_CF': True,
            'candidate_count': 50, 'positive_injected': True,
            'natural_CF_top50_target_coverage': original['natural_cf_top50_target_coverage'],
            'p2_preserves_CF_candidate_order': True,
            'p1_uses_original_Qwen_generated_summaries': True,
            'p1_changes_reader_weights_and_native_template': True,
            'end_to_end_retrieval_evaluated': False,
            'original_global_server_logs_independently_reconciled': False,
            'supplement_server_logs_independently_reconciled': True,
        },
        'interpretation_rules': [
            'J positive does not imply positive LM-L0; inspect both component changes.',
            'Use 97.5% CI for the two supplementary primary claims; other comparisons are explanatory.',
            'The practical threshold 0.01 is prespecified for NDCG@10 only, not HR@10.',
            'Original comparison intervals come from the frozen original analysis, not follow-up resampling.',
            'CI crossing zero is uncertainty, not strict ineffectiveness or equivalence.',
            'A difference in significance across settings is not a significant interaction.',
            'An interval lying in the practical band is not presented as a prespecified formal equivalence test.',
            'AI label agreement is not human factuality verification or causal mediation evidence.',
            'Restricted sensitivities and outcome-selected strata estimate different populations.',
            'The technical failure attempt and fixed canary are excluded from recommendation metrics.',
        ],
    }
    destinations = [REPORT / 'completed_evidence.json', REPORT / 'completed_means.csv', REPORT / 'completed_effects.csv']
    if args.plot_only:
        if not all(p.exists() for p in destinations):
            raise SystemExit('plot-only requires all three existing evidence exports')
        if read(destinations[0])['source_hashes'] != output['source_hashes']:
            raise SystemExit('plot-only source hashes differ from existing evidence')
    elif any(p.exists() for p in destinations):
        raise SystemExit('Refusing to overwrite completed evidence exports')
    else:
        write_new(destinations[0], output)
        csv_new(destinations[1], means, ('setting', 'arm', 'n', 'ndcg10', 'hr10', 'derived_from_lambda_zero'))
        csv_new(destinations[2], effects, ('setting', 'comparison', 'metric', 'estimate',
            'ci95_low', 'ci95_high', 'ci97_5_low', 'ci97_5_high', 'role', 'interval_used',
            'direction', 'practical_threshold_metric', 'practical_threshold',
            'excludes_gain_ge_0_01', 'excludes_harm_ge_0_01',
            'interval_within_plus_minus_0_01', 'formal_equivalence_test'))

    if args.plot or args.plot_only:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        panels = [('Summary minus raw facts', 'LM-LF', 'current_LM_minus_LF'),
                  ('Summary minus no source', 'LM-L0', 'current_LM_minus_L0')]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        selected = []
        for ax, (title, original_name, current_name) in zip(axes, panels):
            triples = [original['primary_cf_fallback']['effects'][original_name],
                       p1['main']['comparisons'][current_name]['ndcg10'],
                       p2['main']['comparisons'][current_name]['ndcg10']]
            for y, effect in zip((2, 1, 0), triples):
                interval = 'ci97_5' if y == 1 and original_name == 'LM-LF' else 'ci95'
                value = effect['estimate']; lo, hi = effect[interval]
                ax.errorbar(value, y, xerr=[[value-lo], [hi-value]], fmt='o', capsize=4,
                            color='#c25b32' if interval == 'ci97_5' else '#275d83')
                selected.append({'panel': title, 'row': y, 'plotted_interval': interval, **effect})
            ax.axvline(0, color='black', linewidth=0.8)
            ax.axvline(-DELTA, color='gray', linestyle=':', linewidth=0.8)
            ax.axvline(DELTA, color='gray', linestyle=':', linewidth=0.8)
            ax.set_title(title); ax.set_xlabel('Change in NDCG@10; paired bootstrap CI')
            ax.set_yticks((2, 1, 0), ('Qwen + CF fields', 'Mistral + CF fields', 'Qwen, fields removed'))
            ax.grid(axis='x', alpha=0.2)
        fig.suptitle('Fixed 50-candidate ranking; same 840 users and source evidence', fontsize=11)
        fig.text(0.5, 0.01, 'Dotted lines: ±0.01. Orange: P1 primary, 97.5% CI; blue: explanatory, 95% CI. P2 primary is the interaction (see table).',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(REPORT / 'reader_effects.png', dpi=220)
        fig.savefig(REPORT / 'reader_effects.pdf')
        plt.close(fig)
        plot_data_path = REPORT / 'reader_effects_plot_data.json'
        if plot_data_path.exists():
            if read(plot_data_path) != selected:
                raise ValueError('Plot data differs from the existing export')
        else:
            write_new(plot_data_path, selected)
    print(json.dumps({'complete': True, 'mean_rows': len(means), 'effect_rows': len(effects),
                      'output': str(destinations[0])}))


if __name__ == '__main__':
    main()
