#!/usr/bin/env python3
"""Independent, label-blind probe analysis; target metrics only after completion."""
import argparse
import collections
import csv
import hashlib
import html
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ('screen_blocks', 'screen_layers', 'screen_heads')
LIST_ARMS = ('selected4_sham', 'selected4_Aplus', 'selected4_Bplus', 'repeat_A', 'repeat_B')
VAL_ARMS = {
    'selected4': ('selected4_sham', 'selected4_Aplus', 'selected4_Bplus', 'selected4_Aminus', 'selected4_Bminus', 'repeat_A', 'repeat_B', 'history_plus'),
    'selected1': ('selected1_sham', 'selected1_Aplus', 'selected1_Bplus'),
    'last4': ('last4_sham', 'last4_Aplus', 'last4_Bplus'),
}


def load(path):
    return json.loads(path.read_text())


def fingerprint(path):
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def probability_summary(log_joint):
    if not log_joint or not all(math.isfinite(v) and v <= 1e-5 for v in log_joint.values()):
        raise ValueError('Invalid joint prefix log probability')
    m = max(log_joint.values())
    z = m + math.log(sum(math.exp(v - m) for v in log_joint.values()))
    if z > 1e-5:
        raise ValueError('Disjoint two-digit prefix mass exceeds one')
    return {k: math.exp(v - z) for k, v in log_joint.items()}, z


def feature_weights(view, exclusive=False):
    a, b = (set(view['features'][f]['candidate_match_ids']) for f in ('A', 'B'))
    candidates = set(view['candidates'])
    if not a or not b or not (a | b) <= candidates:
        raise ValueError('Invalid candidate feature membership')
    if exclusive:
        a, b = a - b, b - a
        if not a or not b:
            return None
    return {view['aliases'][i]: (i in a) / len(a) - (i in b) / len(b) for i in view['candidates']}


def weighted(weights, values):
    if weights is None:
        return None
    return math.fsum(w * values[k] for k, w in weights.items())


def field_flavor(field):
    return next(f for f in ('closed_processed', 'closed_raw', 'processed', 'raw') if field.startswith(f + '_'))


def probe_measurements(row, view):
    result = {}
    weights, exclusive = feature_weights(view), feature_weights(view, True)
    aliases = set(view['aliases'].values())
    flavors = ['raw', 'processed']
    if row['probe'].get('closed', row.get('closed', False)):
        flavors += ['closed_raw', 'closed_processed']
    for flavor in flavors:
        data = row['probe'][flavor]
        if flavor.startswith('closed_'):
            prefix = row['probe'][flavor.removeprefix('closed_')]['log_joint']
            if any(data['log_joint'][a] > prefix[a] + 2e-5 for a in data['log_joint']):
                raise ValueError('Closed joint event has more probability than its prefix')
        if any(set(data[key]) != aliases for key in ('probabilities', 'log_joint', 'log_probabilities')):
            raise ValueError('Alias probability domain mismatch')
        q, log_mass = probability_summary(data['log_joint'])
        if max(abs(q[k] - data['probabilities'][k]) for k in aliases) > 2e-6:
            raise ValueError('Stored normalized probabilities do not match joint log probabilities')
        if max(abs((data['log_joint'][k] - log_mass) - data['log_probabilities'][k]) for k in aliases) > 2e-5:
            raise ValueError('Stored normalized log probabilities do not match joint log probabilities')
        if abs(data['log_mass'] - log_mass) > 2e-5 or abs(data['mass'] - math.exp(log_mass)) > 2e-6:
            raise ValueError('Stored prefix mass mismatch')
        # The frozen runner normalizes float32 logits in float32. Preserve that
        # estimand and independently check it against the float64 reconstruction.
        result['_' + flavor + '_q'] = data['probabilities']
        result['_' + flavor + '_log_joint'] = data['log_joint']
        result['_' + flavor + '_r'] = {k: math.exp(v) for k, v in data['log_joint'].items()}
        result[flavor + '_F_q'] = weighted(weights, data['probabilities'])
        result[flavor + '_F_r'] = weighted(weights, result['_' + flavor + '_r'])
        result[flavor + '_F_logq'] = weighted(weights, data['log_joint'])
        result[flavor + '_exclusive_F_q'] = weighted(exclusive, data['probabilities'])
        result[flavor + '_prefix_mass'] = math.exp(log_mass)
        result[flavor + '_log_prefix_mass'] = log_mass
        result[flavor + '_reconstruction_max_abs_error'] = max(abs(q[k] - data['probabilities'][k]) for k in aliases)
    result['_weights'] = weights
    result['_exclusive_weights'] = exclusive
    return result


def read_jsonl(path):
    if not path.exists():
        return [], False
    data = path.read_bytes()
    incomplete = bool(data and not data.endswith(b'\n'))
    lines = data.splitlines()
    if incomplete:
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()], incomplete


def user_contrast(rows_by_view, view_ids, views, weights, field):
    """Only complete users, with every scheduled view and arm, enter an estimate."""
    expected = collections.defaultdict(list)
    for rid in view_ids:
        expected[views[rid]['user_id']].append(rid)
    values, excluded = {}, {}
    for user, ids in expected.items():
        outcomes = []
        reason = None
        for rid in ids:
            rows = rows_by_view.get(rid, {})
            if not all(arm in rows for arm in weights):
                reason = 'missing_arm_or_view'
                break
            if any(rows[arm][field] is None for arm in weights):
                reason = 'undefined_exclusive_membership'
                break
            first = rows[next(iter(weights))]
            if (field.endswith('_F_q') or field.endswith('_F_r')) and '_weights' in first:
                flavor = field_flavor(field)
                probability_kind = 'r' if field.endswith('_F_r') else 'q'
                g = first['_exclusive_weights' if '_exclusive_' in field else '_weights']
                # Match the frozen selection's sum_i g_i*(q_A_i-q_B_i), rather
                # than subtracting two already-summed nearly equal F values.
                outcomes.append(sum(coef * math.fsum(weight * rows[arm]['_' + flavor + '_' + probability_kind][alias] for arm, weight in weights.items()) for alias, coef in g.items()))
            elif field.endswith('_F_logq') and '_weights' in first:
                flavor = field_flavor(field)
                outcomes.append(math.fsum(coef * math.fsum(weight * rows[arm]['_' + flavor + '_log_joint'][alias] for arm, weight in weights.items()) for alias, coef in first['_weights'].items()))
            else:
                outcomes.append(math.fsum(weight * rows[arm][field] for arm, weight in weights.items()))
        if reason:
            excluded[user] = reason
        else:
            values[user] = statistics.fmean(outcomes)
    return values, excluded


def summarize(values, domains=None, draws=5000, seed=20261109):
    if not values:
        return dict(n_users=0, mean=None, ci95=None, per_user={})
    x = list(values.values())
    result = dict(n_users=len(x), mean=statistics.fmean(x), median=statistics.median(x),
                  sd=statistics.stdev(x) if len(x) > 1 else None,
                  mean_absolute=statistics.fmean(map(abs, x)),
                  positive_n=sum(v > 1e-12 for v in x), negative_n=sum(v < -1e-12 for v in x),
                  numerical_zero_n=sum(abs(v) <= 1e-12 for v in x), numerical_zero_tolerance=1e-12,
                  per_user=values, ci95=None)
    if draws and len(x) > 1:
        import numpy as np
        groups = collections.defaultdict(list)
        for u, v in values.items():
            groups[(domains or {}).get(u, 'all')].append(v)
        rng = np.random.default_rng(seed)
        sums = np.zeros(draws)
        for group in groups.values():
            a = np.asarray(group)
            sums += a[rng.integers(0, len(a), (draws, len(a)))].sum(axis=1)
        result['ci95'] = np.quantile(sums / len(x), [.025, .975]).tolist()
        result['interval'] = 'Descriptive user-cluster percentile bootstrap, preserving observed domain counts'
        result['bootstrap_draws'] = draws
    return result


def measure_contrast(group, ids, views, weights, field, domains, draws):
    values, excluded = user_contrast(group, ids, views, weights, field)
    out = summarize(values, domains, draws)
    out.update(field=field, coefficients=weights, excluded_users=excluded)
    return out


def selection_audit(run, groups, views, development_ids):
    result, expected_configurations = {}, {}
    for stage, expected_n in zip(SCREEN, (7, 4, 28)):
        file = run / (stage + '_selection.json')
        observed = []
        for (group_stage, cfg), rows in groups.items():
            if group_stage != stage:
                continue
            values, excluded = user_contrast(rows, development_ids, views, {'Aplus': 1, 'Bplus': -1}, 'raw_F_q')
            if not excluded:
                observed.append(dict(id=cfg, mean_D_q=statistics.fmean(values.values()), per_user=values))
        observed.sort(key=lambda x: (-x['mean_D_q'], x['id']))
        check = dict(complete_configurations=len(observed), expected_configurations=expected_n,
                     selection_file_present=file.exists(), ordered_recomputed=observed)
        if file.exists():
            frozen = load(file)
            if len(observed) != expected_n or len(frozen['ordered_scores']) != expected_n:
                raise ValueError('Frozen selection without a complete expected screen: ' + stage)
            if [x['id'] for x in observed] != [x['configuration']['id'] for x in frozen['ordered_scores']]:
                raise ValueError('Independent head selection ordering mismatch: ' + stage)
            for actual, stored in zip(observed, frozen['ordered_scores']):
                if abs(actual['mean_D_q'] - stored['mean_D_q']) > 1e-12 or set(actual['per_user']) != set(stored['per_user']):
                    raise ValueError('Independent selection mean or users mismatch')
                if max(abs(actual['per_user'][u] - stored['per_user'][u]) for u in actual['per_user']) > 1e-12:
                    raise ValueError('Independent selection user score mismatch')
            if frozen['winner']['id'] != observed[0]['id'] or frozen['labels_accessed'] is not False:
                raise ValueError('Selection winner or label isolation mismatch')
            configurations = [x['configuration'] for x in frozen['ordered_scores']]
            if stage == 'screen_blocks':
                if {tuple(c['layers']) for c in configurations} != {tuple(range(i, i + 4)) for i in range(0, 28, 4)} or any(c['heads'] is not None for c in configurations):
                    raise ValueError('Unexpected block search space')
            elif stage == 'screen_layers':
                allowed = expected_configurations['screen_blocks']['winner']['layers']
                if {tuple(c['layers']) for c in configurations} != {(i,) for i in allowed} or any(c['heads'] is not None for c in configurations):
                    raise ValueError('Layer search does not follow chosen block')
            else:
                allowed = expected_configurations['screen_layers']['winner']['layers']
                if any(c['layers'] != allowed for c in configurations) or {tuple(c['heads']) for c in configurations} != {(i,) for i in range(28)}:
                    raise ValueError('Head search does not follow chosen layer')
            check['matches_frozen_selection'] = True
            expected_configurations[stage] = frozen
        result[stage] = check
    selected = run / 'selected_configuration.json'
    if selected.exists():
        if 'screen_heads' not in expected_configurations:
            raise ValueError('Selected heads without complete head selection')
        s = load(selected)
        ordered = expected_configurations['screen_heads']['ordered_scores']
        heads = sorted(x['configuration']['heads'][0] for x in ordered[:4])
        if s['primary']['heads'] != heads or s['secondary']['heads'] != ordered[0]['configuration']['heads']:
            raise ValueError('Top-four or best-one selection mismatch')
        if s['primary']['layers'] != ordered[0]['configuration']['layers'] or s['secondary']['layers'] != s['primary']['layers']:
            raise ValueError('Selected configuration layer mismatch')
        if s['reference']['layers'] != list(range(24, 28)) or s['reference']['heads'] is not None:
            raise ValueError('v10 reference configuration mismatch')
        if s['labels_accessed'] is not False or s['validation_seen_during_selection'] is not False:
            raise ValueError('Selection isolation invariant failed')
        result['selected_configuration_verified'] = True
        result['primary'] = s['primary']
        result['secondary'] = s['secondary']
        result['reference'] = s['reference']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT / 'runs/attention_heads_v11/pilot_v1')
    p.add_argument('--prepared', type=Path, default=ROOT / 'runs/attention_heads_v11/prepared')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/attention_heads_v11/pilot')
    p.add_argument('--bootstrap-draws', type=int, default=5000)
    p.add_argument('--require-complete', action='store_true')
    args = p.parse_args()
    config = load(args.run / 'config.json')
    config_sha = fingerprint(args.run / 'config.json')
    raw_views = load(args.run / 'views.json')
    views = {v['request_id']: v for v in raw_views}
    if len(views) != len(raw_views):
        raise ValueError('Duplicate view')
    ids = {c: [r for r, v in views.items() if v['cohort'] == c] for c in ('development', 'validation')}
    domains = {v['user_id']: v['domain'] for v in views.values()}
    users = {c: {views[r]['user_id'] for r in ids[c]} for c in ids}
    sensitivity = config.get('numerical_sensitivity', dict(users=[], arms=[], stages={}))
    sensitivity_ids = [r for r in ids['validation'] if views[r]['user_id'] in sensitivity['users']]
    expected_sensitivity_users = sorted(users['validation'], key=lambda u: hashlib.sha256(('v11-numerical|' + u).encode()).hexdigest())[:8]
    if sensitivity['stages'] and sensitivity['users'] != expected_sensitivity_users:
        raise ValueError('Numerical sensitivity users do not match fixed label-blind hash selection')
    if users['development'] & users['validation']:
        raise ValueError('Development and validation users overlap')
    for cohort in ids:
        if set(collections.Counter(views[r]['user_id'] for r in ids[cohort]).values()) != {2}:
            raise ValueError('Exactly two views per user required')
    probes, probe_partial = read_jsonl(args.run / 'probe_predictions.jsonl')
    lists, list_partial = read_jsonl(args.run / 'list_predictions.jsonl')
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    seen = set()
    counts = collections.Counter()
    normalization_errors = collections.defaultdict(float)
    prefix_rows = collections.defaultdict(list)
    screen_digest = hashlib.sha256(b'[')
    first_screen = True
    for row in probes:
        rid = row['request_id']
        if row['key'] in seen or rid not in views or row['config_sha256'] != config_sha:
            raise ValueError('Duplicate, unknown, or mixed-configuration probe')
        seen.add(row['key'])
        v = views[rid]
        if row['user_id'] != v['user_id'] or row['cohort'] != v['cohort'] or row['labels_accessed'] is not False:
            raise ValueError('Probe identity or target isolation failure')
        if (row['stage'] in SCREEN and v['cohort'] != 'development') or (row['stage'] not in SCREEN and v['cohort'] != 'validation'):
            raise ValueError('Probe stage/cohort mismatch')
        expected_key = '|'.join(['probe', row['stage'], row['configuration']['id'], rid, row['arm']])
        if row['key'] != expected_key:
            raise ValueError('Unexpected probe record key')
        text = v['texts'][row['text_kind']]
        if row['prompt_sha256'] != text['prompt_sha256'] or row['input_ids_sha256'] != text['input_ids_sha256']:
            raise ValueError('Frozen prompt mismatch')
        if row['stage'] in sensitivity['stages']:
            settings = sensitivity['stages'][row['stage']]
            if rid not in sensitivity_ids or row['mode'] != settings['mode'] or row['closed'] != settings['closed'] or row['configuration']['id'] != 'selected4' or row['arm'] not in sensitivity['arms']:
                raise ValueError('Numerical sensitivity configuration/subset mismatch')
        elif row['stage'] in SCREEN or row['stage'] == 'validation':
            if row.get('mode', 'cached') != 'cached' or row.get('closed', False):
                raise ValueError('Primary probe changed mode or scoring horizon')
        else:
            raise ValueError('Unknown probe stage')
        if row['probe']['counts']['model_forward_calls'] != (57 if row.get('closed', False) else 7):
            raise ValueError('Unexpected probe forward count')
        for check in row['probe']['attention_audit']['probability_checks']:
            if check['mass_identity_abs_error'] > 1e-5 or check['blocked_probability_after'] > 1e-7:
                raise ValueError('Attention runtime audit failure')
        cfg = row['configuration']['id']
        group = groups[row['stage'], cfg][rid]
        if row['arm'] in group:
            raise ValueError('Duplicate configuration/view/arm')
        group[row['arm']] = probe_measurements(row, v)
        for flavor in ('raw', 'processed', 'closed_raw', 'closed_processed'):
            if flavor + '_reconstruction_max_abs_error' in group[row['arm']]:
                normalization_errors[flavor] = max(normalization_errors[flavor], group[row['arm']][flavor + '_reconstruction_max_abs_error'])
        counts[row['stage']] += 1
        counts['model_forward_calls'] += row['probe']['counts']['model_forward_calls']
        counts['probe_forward_input_tokens'] += row['probe']['counts']['forward_input_tokens']
        counts['probe_prompt_tokens'] += row['input_tokens']
        for flavor in ('raw', 'processed', 'closed_raw', 'closed_processed'):
            if flavor + '_prefix_mass' in group[row['arm']]:
                prefix_rows[row['stage'], cfg, row['arm'], flavor].append(group[row['arm']][flavor + '_prefix_mass'])
        if row['stage'] in SCREEN:
            if not first_screen:
                screen_digest.update(b', ')
            screen_digest.update(json.dumps(row, sort_keys=True).encode())
            first_screen = False
    screen_digest.update(b']')
    audit = selection_audit(args.run, groups, views, ids['development'])
    selected_path = args.run / 'selected_configuration.json'
    if selected_path.exists() and load(selected_path)['head_selection_predictions_sha256'] != screen_digest.hexdigest():
        raise ValueError('Head-selection probe digest mismatch')
    expected_probes = len(ids['development']) * 3 * 39 + len(ids['validation']) * 14 + len(sensitivity_ids) * len(sensitivity['arms']) * len(sensitivity['stages'])
    expected_lists = len(ids['validation']) * 5
    done_path = args.run / 'INFERENCE_DONE.json'
    complete = done_path.exists() and len(probes) == expected_probes and len(lists) == expected_lists and not (probe_partial or list_partial)
    if complete:
        done = load(done_path)
        if done['config_sha256'] != config_sha or done['probes'] != len(probes) or done['lists'] != len(lists):
            raise ValueError('Completion marker count or configuration mismatch')
        for filename, key in [('probe_predictions.jsonl', 'probe_predictions_sha256'), ('list_predictions.jsonl', 'list_predictions_sha256')]:
            if fingerprint(args.run / filename) != done[key]:
                raise ValueError('Completion marker file hash mismatch')
        for cfg, arms in VAL_ARMS.items():
            group = groups.get(('validation', cfg), {})
            if any(set(group.get(rid, {})) != set(arms) for rid in ids['validation']):
                raise ValueError('Incomplete/extra validation probe arm set')
        for stage in sensitivity['stages']:
            group = groups.get((stage, 'selected4'), {})
            if set(group) != set(sensitivity_ids) or any(set(group[rid]) != set(sensitivity['arms']) for rid in sensitivity_ids):
                raise ValueError('Incomplete/extra numerical sensitivity probe arm set')
    if args.require_complete and not complete:
        raise ValueError('Inference is not complete; --require-complete requested')
    report = dict(schema='attention_heads_v11_independent_analysis_v1', status='complete' if complete else 'partial',
                  new_model_calls=0, labels_accessed=False, independent_analysis=True,
                  users={c: len(u) for c, u in users.items()}, probes=len(probes), lists=len(lists),
                  expected_probes=expected_probes, expected_lists=expected_lists,
                  partial_trailing_lines=dict(probes=probe_partial, lists=list_partial),
                  selection_audit=audit, accounting=dict(counts),
                  float64_reconstruction_vs_stored_float32_q_max_abs_error=dict(normalization_errors),
                  validation_contrasts=[], prefix_mass_summary=[], quality=None,
                  scope=['Validation users were reused from v8; not a pristine study holdout.',
                         'q is normalized two-digit first-item prefix probability, not full alias or list probability.',
                         'All intervals are descriptive; users, not views or candidates, are independent units.',
                         'This tests feature sensitivity, not mediation of the original text-memory quality benefit.',
                         'A numerical nonzero probability shift is not automatically a practically meaningful effect.'])
    report['closed_event_analysis_correction'] = dict(
        initial_error='Earlier closed-event summaries reused raw/processed prefix distributions.',
        correction='Prefix consistency is kept separately; closed_alias_D uses closed_raw/closed_processed including the exact quote-comma delimiter token.',
        inference_changed=False, primary_q_listwise_quality_affected=False,
        preserved_output='closed_event_audit_before_correction')
    report['execution_protocol_clarifications'] = [
        'Final runner schedules 14 validation arms per view: eight selected4, three selected1, three last4; only selected4 has negative-dose probes.',
        'Native kernel diagnostics belong to the technical smoke and are not repeated in this formal probe schedule.',
        'Fixed first-eight-user numerical sensitivity adds independent-prefix and cached-closed-alias probes; these cannot replace the primary prefix-q result.',
        'Forward input-token counts measure executed local probe inputs, not hosted-API billing or single-deployment-query cost.'
    ]
    report['feature_membership'] = []
    for rid, v in views.items():
        a, b = (set(v['features'][f]['candidate_match_ids']) for f in ('A', 'B'))
        report['feature_membership'].append(dict(request_id=rid, source_request_id=v['source_request_id'], user_id=v['user_id'], cohort=v['cohort'],
            n_A=len(a), n_B=len(b), n_both=len(a & b), n_only_A=len(a - b), n_only_B=len(b - a), exclusive_defined=bool(a - b and b - a)))
    for cfg in VAL_ARMS:
        group = groups.get(('validation', cfg), {})
        contrasts = [(cfg + '_positive_D', {cfg + '_Aplus': 1, cfg + '_Bplus': -1}),
                     (cfg + '_Aplus_vs_sham', {cfg + '_Aplus': 1, cfg + '_sham': -1}),
                     (cfg + '_sham_vs_Bplus', {cfg + '_sham': 1, cfg + '_Bplus': -1})]
        if cfg == 'selected4':
            contrasts += [('selected4_negative_D', {'selected4_Aminus': 1, 'selected4_Bminus': -1}),
                          ('text_repeat_D', {'repeat_A': 1, 'repeat_B': -1}),
                          ('whole_history_vs_sham', {'history_plus': 1, 'selected4_sham': -1})]
        for name, weights in contrasts:
            for field in ('raw_F_q', 'processed_F_q', 'raw_F_logq', 'raw_exclusive_F_q'):
                item = measure_contrast(group, ids['validation'], views, weights, field, domains, args.bootstrap_draws)
                item.update(id=name, configuration=cfg, primary=(name == 'selected4_positive_D' and field == 'raw_F_q'))
                report['validation_contrasts'].append(item)
    for key, values in sorted(prefix_rows.items()):
        stage, cfg, arm, flavor = key
        report['prefix_mass_summary'].append(dict(stage=stage, configuration=cfg, arm=arm, flavor=flavor,
                                                  n_views=len(values), mean=statistics.fmean(values), min=min(values), max=max(values)))
    numerical = dict(users=sensitivity['users'], interpretation='Fixed hash-selected subset only. raw/processed always score the two-digit prefix; closed_raw/closed_processed additionally score the exact quote-comma delimiter token. Neither is a full-list probability.', contrasts=[], paired_differences=[], distribution_checks=[])
    d_weights = {'selected4_Aplus': 1, 'selected4_Bplus': -1}
    cached = groups.get(('validation', 'selected4'), {})
    cached_values = {}
    for field in ('raw_F_q', 'processed_F_q', 'raw_F_logq', 'raw_F_r'):
        c = measure_contrast(cached, sensitivity_ids, views, d_weights, field, domains, args.bootstrap_draws)
        c['id'] = 'cached_prefix_D'
        numerical['contrasts'].append(c)
        cached_values[field] = c['per_user']
    for stage in sensitivity['stages']:
        group = groups.get((stage, 'selected4'), {})
        for field in ('raw_F_q', 'processed_F_q', 'raw_F_logq', 'raw_F_r'):
            c = measure_contrast(group, sensitivity_ids, views, d_weights, field, domains, args.bootstrap_draws)
            prefix_name = stage + ('_prefix_D' if sensitivity['stages'][stage]['closed'] else '_D')
            c.update(id=prefix_name, scoring_mode=sensitivity['stages'][stage], scored_event='two_digit_prefix')
            numerical['contrasts'].append(c)
            common = set(c['per_user']) & set(cached_values[field])
            difference = {u: c['per_user'][u] - cached_values[field][u] for u in common}
            delta = summarize(difference, domains, args.bootstrap_draws)
            delta.update(id=prefix_name + '_minus_cached_prefix_D', field=field,
                         same_nonzero_direction_n=sum(c['per_user'][u] * cached_values[field][u] > 0 for u in common),
                         caveat='This compares the prefix event across computation paths, even when additional closed-event branches were executed.')
            numerical['paired_differences'].append(delta)
        if sensitivity['stages'][stage]['closed']:
            for field in ('closed_raw_F_q', 'closed_processed_F_q', 'closed_raw_F_logq', 'closed_raw_F_r'):
                c = measure_contrast(group, sensitivity_ids, views, d_weights, field, domains, args.bootstrap_draws)
                c.update(id='closed_alias_D', scoring_mode=sensitivity['stages'][stage], scored_event='two_digit_prefix_plus_exact_quote_comma_token')
                numerical['contrasts'].append(c)
                prefix_field = field.removeprefix('closed_')
                common = set(c['per_user']) & set(cached_values[prefix_field])
                difference = {u: c['per_user'][u] - cached_values[prefix_field][u] for u in common}
                delta = summarize(difference, domains, args.bootstrap_draws)
                delta.update(id='closed_alias_D_minus_cached_prefix_D', field=field,
                    same_nonzero_direction_n=sum(c['per_user'][u] * cached_values[prefix_field][u] > 0 for u in common),
                    caveat='This changes the scored event by including the quote-comma delimiter. It is a diagnostic, not a replacement primary outcome.')
                numerical['paired_differences'].append(delta)
        for rid in sensitivity_ids:
            for arm in sensitivity['arms']:
                if arm not in group.get(rid, {}) or arm not in cached.get(rid, {}):
                    continue
                q, base = group[rid][arm]['_raw_q'], cached[rid][arm]['_raw_q']
                numerical['distribution_checks'].append(dict(stage=stage, comparison=stage + '_prefix_vs_cached_prefix', request_id=rid, user_id=views[rid]['user_id'], arm=arm,
                    l1=sum(abs(q[k] - base[k]) for k in q), max_abs=max(abs(q[k] - base[k]) for k in q),
                    top_alias_agrees=min(q, key=lambda k: (-q[k], k)) == min(base, key=lambda k: (-base[k], k))))
                if sensitivity['stages'][stage]['closed']:
                    closed_q = group[rid][arm]['_closed_raw_q']
                    numerical['distribution_checks'].append(dict(stage=stage, comparison='closed_alias_vs_cached_prefix', request_id=rid, user_id=views[rid]['user_id'], arm=arm,
                        l1=sum(abs(closed_q[k] - base[k]) for k in closed_q), max_abs=max(abs(closed_q[k] - base[k]) for k in closed_q),
                        top_alias_agrees=min(closed_q, key=lambda k: (-closed_q[k], k)) == min(base, key=lambda k: (-base[k], k))))
    report['numerical_sensitivity'] = numerical
    list_groups = collections.defaultdict(dict)
    list_seen = set()
    for row in lists:
        rid = row['request_id']
        if row['key'] in list_seen or rid not in ids['validation'] or row['config_sha256'] != config_sha:
            raise ValueError('Duplicate, unknown, or mixed list prediction')
        list_seen.add(row['key'])
        v = views[rid]
        if row['arm'] not in LIST_ARMS or row['configuration']['id'] != 'selected4':
            raise ValueError('Unexpected list intervention')
        if row['key'] != '|'.join(['list', 'validation_lists', 'selected4', rid, row['arm']]) or row['user_id'] != v['user_id'] or row['labels_accessed'] is not False:
            raise ValueError('List identity/key/isolation mismatch')
        if row['arm'] in list_groups[rid]:
            raise ValueError('Duplicate list view/arm')
        ranking = row['ranking']
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(v['candidates']):
            raise ValueError('Invalid pipeline list')
        if row['fallback_used'] and ranking != v['direct_ranking']:
            raise ValueError('Fallback is not frozen full-CF ranking')
        alias_exposure = {v['aliases'][i]: 0.0 for i in v['candidates']}
        alias_exposure.update({v['aliases'][i]: 1 / math.log2(j + 2) for j, i in enumerate(ranking)})
        list_groups[rid][row['arm']] = dict(F_exposure=weighted(feature_weights(v), alias_exposure),
                                          valid_output=row['valid_output'], ranking=ranking)
    if complete and any(set(list_groups.get(rid, {})) != set(LIST_ARMS) for rid in ids['validation']):
        raise ValueError('Incomplete/extra completed list arm set')
    report['list_feature_contrasts'] = [dict(id=name, **measure_contrast(list_groups, ids['validation'], views, weights, 'F_exposure', domains, args.bootstrap_draws))
                                       for name, weights in [('selected4_positive_D', {'selected4_Aplus': 1, 'selected4_Bplus': -1}), ('text_repeat_D', {'repeat_A': 1, 'repeat_B': -1})]]
    report['list_feature_common_valid'] = []
    for name, weights in [('selected4_positive_D', {'selected4_Aplus': 1, 'selected4_Bplus': -1}), ('text_repeat_D', {'repeat_A': 1, 'repeat_B': -1})]:
        keep_users = {u for u in users['validation'] if all(all(a in list_groups.get(rid, {}) and list_groups[rid][a]['valid_output'] for a in weights) for rid in ids['validation'] if views[rid]['user_id'] == u)}
        keep = [r for r in ids['validation'] if views[r]['user_id'] in keep_users]
        report['list_feature_common_valid'].append(dict(id=name, selected_subset=True, **measure_contrast(list_groups, keep, views, weights, 'F_exposure', domains, args.bootstrap_draws)))
    report['accounting'].update(list_input_tokens=sum(r['input_tokens'] for r in lists), list_output_tokens=sum(r['output_tokens'] for r in lists),
                                list_invalid_n=sum(not r['valid_output'] for r in lists))
    attempts, attempt_partial = read_jsonl(args.run / 'attempts.jsonl')
    attempt_counts = collections.Counter(a['status'] for a in attempts)
    failed = [a for a in attempts if a['status'] == 'failed']
    known_failed_forwards = sum((a.get('partial_probe_counts') or {}).get('model_forward_calls', 0) for a in failed)
    known_failed_forward_tokens = sum((a.get('partial_probe_counts') or {}).get('forward_input_tokens', 0) for a in failed)
    report['attempt_accounting'] = dict(status_counts=dict(attempt_counts), partial_trailing_line=attempt_partial,
        unterminated_started_attempts=attempt_counts['started'] - attempt_counts['completed'] - attempt_counts['failed'],
        failed_known_partial_probe_forwards=known_failed_forwards, failed_known_partial_probe_forward_tokens=known_failed_forward_tokens,
        failed_attempts_without_partial_counts=sum(a.get('partial_probe_counts') is None for a in failed),
        note='Successful physical calls are in accounting. Failed partial probe work is separate; missing failure counters are unknown, not zero. List-generation failure output token cost is not recoverable from these records.')
    report['list_method_accounting'] = []
    for arm in LIST_ARMS:
        rows = [r for r in lists if r['arm'] == arm]
        report['list_method_accounting'].append(dict(method=arm, calls=len(rows), valid_n=sum(r['valid_output'] for r in rows),
            fallback_n=sum(r['fallback_used'] for r in rows), input_tokens=sum(r['input_tokens'] for r in rows), output_tokens=sum(r['output_tokens'] for r in rows),
            mean_input_tokens=statistics.fmean(r['input_tokens'] for r in rows) if rows else None,
            mean_output_tokens=statistics.fmean(r['output_tokens'] for r in rows) if rows else None))
    if complete:
        labels = load(args.prepared / 'labels.json')
        report['labels_accessed'] = True
        methods = list(LIST_ARMS) + ['direct_CF']
        for rid in ids['validation']:
            v = views[rid]
            list_groups[rid]['direct_CF'] = dict(ranking=v['direct_ranking'], valid_output=True)
            target = labels[rid]['target_id']
            for arm in methods:
                row = list_groups[rid][arm]
                ranking = row['ranking']
                row['ndcg_at_10'] = 1 / math.log2(ranking.index(target) + 2) if target in ranking else 0.0
                row['recall_at_10'] = float(target in ranking)
        quality = dict(methods=[], contrasts=[], common_valid_contrasts=[])
        for arm in methods:
            quality['methods'].append(dict(method=arm,
                ndcg=measure_contrast(list_groups, ids['validation'], views, {arm: 1}, 'ndcg_at_10', domains, args.bootstrap_draws),
                recall=measure_contrast(list_groups, ids['validation'], views, {arm: 1}, 'recall_at_10', domains, args.bootstrap_draws)))
        q_contrasts = [('Aplus_vs_sham', {'selected4_Aplus': 1, 'selected4_sham': -1}),
                       ('Bplus_vs_sham', {'selected4_Bplus': 1, 'selected4_sham': -1}),
                       ('mean_steering_vs_sham', {'selected4_Aplus': .5, 'selected4_Bplus': .5, 'selected4_sham': -1}),
                       ('mean_repeat_vs_sham', {'repeat_A': .5, 'repeat_B': .5, 'selected4_sham': -1}),
                       ('sham_vs_direct_CF', {'selected4_sham': 1, 'direct_CF': -1})]
        for name, weights in q_contrasts:
            quality['contrasts'].append(dict(id=name, **measure_contrast(list_groups, ids['validation'], views, weights, 'ndcg_at_10', domains, args.bootstrap_draws)))
            valid_users = {u for u in users['validation'] if all(all(list_groups[r][a]['valid_output'] for a in weights) for r in ids['validation'] if views[r]['user_id'] == u)}
            keep = [r for r in ids['validation'] if views[r]['user_id'] in valid_users]
            quality['common_valid_contrasts'].append(dict(id=name, selected_subset=True, **measure_contrast(list_groups, keep, views, weights, 'ndcg_at_10', domains, args.bootstrap_draws)))
        report['quality'] = quality
    report['source_sha256'] = {f: fingerprint(args.run / f) for f in ['config.json', 'views.json', 'probe_predictions.jsonl', 'list_predictions.jsonl', 'attempts.jsonl', 'selected_configuration.json', 'INFERENCE_DONE.json'] + [s + '_selection.json' for s in SCREEN]}
    report['source_sha256']['analysis_script'] = fingerprint(Path(__file__))
    if report['labels_accessed']:
        report['source_sha256']['labels.json'] = fingerprint(args.prepared / 'labels.json')
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'results.json', report)
    with (args.output / 'per_user_contrasts.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['contrast', 'field', 'user_id', 'value'])
        for c in report['validation_contrasts'] + report['list_feature_contrasts']:
            for u, value in c['per_user'].items():
                writer.writerow([c['id'], c['field'], u, value])
    def fmt(value):
        if value is None:
            return 'pending'
        if isinstance(value, float):
            return f'{value:.6g}'
        if isinstance(value, list):
            return '[' + ', '.join(fmt(v) for v in value) + ']'
        return str(value)

    def table(headers, rows):
        return '<table><tr>' + ''.join('<th>' + html.escape(h) + '</th>' for h in headers) + '</tr>' + ''.join('<tr>' + ''.join('<td>' + html.escape(fmt(v)) + '</td>' for v in row) + '</tr>' for row in rows) + '</table>'

    lines = ['<!doctype html><meta charset="utf-8"><title>Attention-head v11 analysis</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;line-height:1.5}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}code{background:#eee}</style>',
             '<h1>Attention-head v11: independent analysis</h1>', '<p>Status: <b>' + report['status'] + '</b>. No model calls by analysis. Probe rows ' + str(len(probes)) + '/' + str(expected_probes) + '; list rows ' + str(len(lists)) + '/' + str(expected_lists) + '.</p>',
             '<ul>' + ''.join('<li>' + html.escape(s) + '</li>' for s in report['scope']) + '</ul>',
             '<h2>Three distinct outcomes</h2><p>Read the prespecified probability shift first, then decoded feature exposure, then recommendation quality. A favorable log-probability sensitivity does not replace a null q result. Attention manipulation does not establish mediation of the original natural-summary benefit.</p>']
    primary = next(c for c in report['validation_contrasts'] if c['primary'])
    list_primary = report['list_feature_contrasts'][0]
    overview = [['Conditional first-item preference', primary['n_users'], primary['mean'], primary['ci95']],
                ['Decoded top-10 feature exposure', list_primary['n_users'], list_primary['mean'], list_primary['ci95']]]
    if report['quality']:
        effect = next(c for c in report['quality']['contrasts'] if c['id'] == 'mean_steering_vs_sham')
        overview.append(['Mean A/B steering minus sham NDCG@10', effect['n_users'], effect['mean'], effect['ci95']])
    lines.append(table(['Outcome', 'Users', 'Mean effect', 'Descriptive 95% interval'], overview))
    lines.append('<h2>Independent selection verification</h2>')
    lines.append(table(['Stage', 'Completed configs', 'Winner', 'Development mean D_q', 'Matches frozen selection'],
        [[stage, audit[stage]['complete_configurations'], (audit[stage]['ordered_recomputed'][0]['id'] if audit[stage]['ordered_recomputed'] else None),
          (audit[stage]['ordered_recomputed'][0]['mean_D_q'] if audit[stage]['ordered_recomputed'] else None), audit[stage].get('matches_frozen_selection', False)] for stage in SCREEN]))
    if 'primary' in audit:
        lines.append('<p>Fixed primary configuration: <code>' + html.escape(json.dumps(audit['primary'])) + '</code>. Development selection scores are not unbiased effect estimates.</p>')
    if report['quality']:
        lines.append('<h2>Recommendation quality and query tokens</h2><p>Every scheduled view is included, with the frozen CF fallback for invalid outputs. Token means are per physical list-generation request; head-search and probability-probe research costs are reported separately.</p>')
        cost = {r['method']: r for r in report['list_method_accounting']}
        lines.append(table(['Method', 'Users', 'NDCG@10', 'Recall@10', 'Mean input tokens', 'Mean output tokens', 'Fallback calls'],
            [[r['method'], r['ndcg']['n_users'], r['ndcg']['mean'], r['recall']['mean'],
              cost.get(r['method'], {}).get('mean_input_tokens', 0), cost.get(r['method'], {}).get('mean_output_tokens', 0), cost.get(r['method'], {}).get('fallback_n', 0)] for r in report['quality']['methods']]))
    else:
        lines.append('<h2>Recommendation quality</h2><p>Pending. Held-out target labels remain unread until all inference and independent completion checks finish.</p>')
    lines.append('<h2>Fixed-subset numerical checks</h2><p>The subset is chosen by a frozen user hash. Cached-prefix, independent-prefix, and closed-alias probabilities remain separate measurements. Closed-alias r includes the exact quote-comma delimiter token and is not a complete-list probability. The earlier report mistakenly duplicated prefix results for the closed event; that report is preserved in <a href="closed_event_audit_before_correction/audit.json">the correction audit</a>. Primary q, listwise and quality results are unchanged.</p>')
    lines.append(table(['Probe mode', 'Metric', 'Users', 'Mean D', 'Descriptive 95% interval'],
        [[c['id'], c['field'], c['n_users'], c['mean'], c['ci95']] for c in numerical['contrasts'] if c['field'] in ('raw_F_q', 'raw_F_r', 'closed_raw_F_q', 'closed_raw_F_r')]))
    lines.append(table(['Paired numerical difference', 'Users', 'Mean difference', 'Descriptive 95% interval'],
        [[c['id'], c['n_users'], c['mean'], c['ci95']] for c in numerical['paired_differences'] if c['field'] in ('raw_F_q', 'closed_raw_F_q')]))
    distribution = []
    for comparison in sorted({x['comparison'] for x in numerical['distribution_checks']}):
        checks = [x for x in numerical['distribution_checks'] if x['comparison'] == comparison]
        distribution.append([comparison, len(checks), statistics.fmean(x['l1'] for x in checks) if checks else None,
                             max((x['max_abs'] for x in checks), default=None), sum(x['top_alias_agrees'] for x in checks)])
    lines.append(table(['Compared with cached prefix', 'View-arm pairs', 'Mean distribution L1', 'Largest candidate probability difference', 'Same top alias'], distribution))
    lines.append('<h2>All prespecified continuous contrasts</h2>')
    lines.append(table(['Contrast', 'Measure', 'Users', 'Mean', 'Descriptive 95% interval'],
                       [[c['id'], c['field'], c['n_users'], c['mean'], c['ci95']] for c in report['validation_contrasts']]))
    lines.append('<p>Full selection checks, common-valid sensitivities, prefix masses, accounting and per-user values: <a href="results.json">results.json</a>; <a href="per_user_contrasts.csv">CSV</a>.</p>')
    (args.output / 'index.html').write_text('\n'.join(lines))
    print(json.dumps(dict(status=report['status'], probes=len(probes), lists=len(lists), labels_accessed=report['labels_accessed'], output=str(args.output))))


if __name__ == '__main__':
    main()
