"""Offline six-arm cross-domain analysis; labels are read only here.

C0/C1 are direct target/cross-domain CF. A/B use target CF with target/combined
facts; C/D use cross-domain CF with target/combined facts. Missing candidates
remain zero-score outcomes. This module never issues model requests.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
import random
import shlex
import statistics
import sys

ARMS = ('C0', 'C1', 'A', 'B', 'C', 'D')
READER_ARMS = ('A', 'B', 'C', 'D')
ORDERS = ('cf', 'shuffled')
MODES = ('strict', 'cf_fallback')
METRICS = ('ndcg_at_10', 'recall_at_10')
USAGE_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
PRIMARY_DELTA = 0.01
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261111
TOOL_FOR_ARM = {'A': 'target', 'B': 'target', 'C': 'cross', 'D': 'cross', 'C0': 'target', 'C1': 'cross'}
CONTRASTS = {'D-C': ('D', 'C'), 'D-C1': ('D', 'C1'), 'B-A': ('B', 'A'),
             'C1-C0': ('C1', 'C0'), 'C-A': ('C', 'A'), 'D-B': ('D', 'B'),
             'A-C0': ('A', 'C0'), 'C-C1': ('C', 'C1'), 'B-C0': ('B', 'C0')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        require(bool(line.strip()), 'Blank JSONL row: %s:%d' % (path, number))
        value = json.loads(line)
        require(isinstance(value, dict), 'Nonobject JSONL row: %s:%d' % (path, number))
        rows.append(value)
    return rows


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_completion(fixture):
    marker = read_json(fixture / 'DONE.json')
    require(marker['status'] == 'frozen_no_llm_calls', 'Unexpected frozen fixture completion status')
    hashes = marker['output_sha256']
    required = {'requests.jsonl', 'labels.json', 'backend_native.jsonl', 'protocol.json', 'selection.json', 'manifest.json'}
    require(isinstance(hashes, dict) and required <= set(hashes), 'Frozen completion marker omits required inputs')
    for name, expected in hashes.items():
        require(isinstance(name, str) and Path(name).name == name and name not in ('.', '..', 'DONE.json'), 'Invalid completion-marker artifact name')
        path = fixture / name
        require(path.is_file() and file_hash(path) == expected, 'Frozen artifact differs from completion marker: ' + name)
    return {'status': marker['status'], 'all_declared_output_hashes_match': True, 'verified_files': sorted(hashes)}


def checked_usage(row):
    usage = row['usage']
    require(isinstance(usage, dict), 'Usage must be an object')
    require(all(type(usage.get(k)) is int and usage[k] >= 0 for k in USAGE_KEYS), 'Unknown or invalid actual token usage')
    require(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'Inconsistent actual token totals')
    require(type(row['input_tokens']) is int and type(row['output_tokens']) is int, 'Invalid token aliases')
    require(row['input_tokens'] == usage['prompt_tokens'] and row['output_tokens'] == usage['completion_tokens'], 'Token aliases differ from usage')
    return {k: usage[k] for k in USAGE_KEYS}


def ranking_metrics(ranking, target, valid=True):
    rank = ranking.index(target) + 1 if valid and target in ranking[:10] else None
    return {'ndcg_at_10': 1.0 / math.log2(rank + 1) if rank else 0.0,
            'recall_at_10': float(rank is not None), 'target_rank_at_10': rank}


def label_targets(labels):
    """Accept frozen label records and the simple IDs used by offline tests."""
    require(isinstance(labels, dict), 'Labels must be keyed by request ID')
    targets = {}
    for rid, label in labels.items():
        if isinstance(label, dict):
            require(set(label) == {'target_item_id', 'target_timestamp', 'target_rating'}, 'Malformed held-out label record')
            for key in ('target_timestamp', 'target_rating'):
                require(type(label[key]) in (int, float) and math.isfinite(label[key]), 'Invalid held-out label ' + key)
            target = label['target_item_id']
        else:
            target = label
        require(isinstance(target, str) and target, 'Invalid held-out target ID')
        targets[rid] = target
    return targets


def validate_provenance(requests, labels, protocol, selection, manifest):
    """The production CLI analyzes the complete, isolated confirmation cohort."""
    targets = label_targets(labels)
    require(all(isinstance(label, dict) for label in labels.values()), 'Production labels require target ID, timestamp and rating records')
    require(protocol['schema'] == 'cross-domain-transfer-v1', 'Wrong frozen protocol schema')
    require(protocol['primary_contrasts'] == ['D-C', 'D-C1_native'], 'Frozen primary contrasts differ from analysis')
    require(protocol['practical_margin_absolute_ndcg'] == PRIMARY_DELTA, 'Frozen practical threshold differs from analysis')
    require(isinstance(protocol['primary_intervals'], str) and '97.5' in protocol['primary_intervals'], 'Frozen primary interval differs from analysis')
    selected = selection['requests']
    require(isinstance(selected, list) and bool(selected), 'Missing selected cohort')
    by_id, users, phase_counts = {}, set(), Counter()
    for row in selected:
        rid, uid, phase = row['request_id'], row['user_id'], row['phase']
        require(isinstance(rid, str) and rid and rid not in by_id, 'Duplicate or invalid selected request')
        require(isinstance(uid, str) and uid and uid not in users, 'Development and confirmation selection must have distinct users')
        require(phase in ('dev', 'confirm'), 'Unknown selected cohort phase')
        by_id[rid] = row
        users.add(uid)
        phase_counts[phase] += 1
    confirmation = {rid for rid, row in by_id.items() if row['phase'] == 'confirm'}
    require({row['request_id'] for row in requests} == confirmation == set(targets), 'Fixture must equal the complete selected confirmation cohort')
    for row in requests:
        chosen = by_id[row['request_id']]
        require(row['phase'] == 'confirm', 'Development request in confirmation fixture')
        for key in ('user_id', 'domain', 'source_domain', 'stratum'):
            require(row[key] == chosen[key], 'Selection/fixture identity mismatch: ' + key)
        timestamp = labels[row['request_id']]['target_timestamp']
        require(timestamp == chosen['target_timestamp'] == row['prediction_timestamp'], 'Selection/fixture/label prediction time mismatch')
    smoke = selection['smoke_request_ids']
    require(isinstance(smoke, list) and len(smoke) == len(set(smoke)) == 4 and set(smoke) <= confirmation, 'Smoke must contain four distinct confirmation requests')
    require(manifest['requests'] == len(requests) and manifest['users'] == len({row['user_id'] for row in requests}), 'Manifest confirmation size mismatch')
    require(manifest['phase_counts'] == {'confirm': len(requests)}, 'Manifest includes a nonconfirmation phase')
    require(manifest['cohort_phase_counts'] == dict(phase_counts), 'Manifest selected cohort sizes mismatch')
    alpha = manifest['source_alpha']
    require(type(alpha) in (int, float) and math.isfinite(alpha) and alpha >= 0, 'Invalid frozen source-CF alpha')
    require(all(row['alpha'] == alpha for row in requests), 'Per-request source-CF alpha differs from manifest')
    abandoned = alpha == 0
    require(type(manifest['source_cf_abandoned_if_alpha_zero']) is bool and
            manifest['source_cf_abandoned_if_alpha_zero'] == abandoned, 'Source-CF abandonment flag differs from selected alpha')
    identical = sum(row['tool_states']['target'] == row['tool_states']['cross'] for row in requests)
    require(not abandoned or identical == len(requests), 'Zero source-CF alpha must produce identical frozen tool states')
    degenerate = identical == len(requests)
    interpretation = ('Development calibration selected alpha=0, so source information did not enter the CF tool. '
                      'A/C and B/D have identical frozen reader inputs; repeated arms are not independent evidence. '
                      'These results cannot establish source information transfer through CF or complementarity of the CF and text paths.'
                      if abandoned else
                      'Both tool states are identical for every confirmation user; the realized factorial is degenerate and repeated arms are not independent evidence.'
                      if degenerate else
                      'The selected source-CF weight is nonzero and the frozen tool states differ for at least one confirmation user.')
    return {'status': 'passed', 'phase': 'confirm', 'confirmation_users': len(requests),
            'development_users_excluded': phase_counts['dev'], 'smoke_users_included_once': len(smoke),
            'selection_has_disjoint_users': True, 'frozen_primary_protocol_matches': True,
            'selected_alpha': alpha, 'source_cf_abandoned_if_alpha_zero': abandoned,
            'factorial_degenerate': degenerate, 'identical_tool_state_users': identical,
            'reader_pairs_with_identical_frozen_inputs': [['A', 'C'], ['B', 'D']] if degenerate else [],
            'factorial_interpretation': interpretation}


def validate_fixture(requests, labels):
    labels = label_targets(labels)
    require(requests, 'Empty fixture')
    by_id = {}
    for row in requests:
        rid = row['request_id']
        require(isinstance(rid, str) and rid and rid not in by_id, 'Duplicate or invalid request ID')
        require(isinstance(row['user_id'], str) and row['user_id'], 'Invalid user ID')
        require(row['domain'] != row['source_domain'], 'Source and target domains must differ')
        require(isinstance(row['stratum'], str) and row['stratum'], 'Missing stratum')
        candidates = row['candidates']
        require(isinstance(candidates, list) and len(candidates) == len(set(candidates)) == 50, 'Expected 50 distinct frozen candidates')
        require(all(isinstance(item, str) and item for item in candidates), 'Invalid candidate item ID')
        aliases = row['candidate_aliases']
        require(set(aliases) == set(candidates) and set(aliases.values()) == {'C%02d' % i for i in range(1, 51)}, 'Invalid candidate alias mapping')
        require(set(row['candidate_orders']) == set(ORDERS), 'Wrong display orders')
        for order in ORDERS:
            permutation = row['candidate_orders'][order]
            require(len(permutation) == 50 and set(permutation) == set(candidates), 'Display order changes the candidate pool')
        require(set(row['tool_states']) == {'target', 'cross'}, 'Wrong tool states')
        for name, state in row['tool_states'].items():
            ranking, scores = state['ranking'], state['raw_scores']
            require(len(ranking) == 50 and set(ranking) == set(candidates) and set(scores) == set(candidates), 'Incomplete frozen tool state: ' + name)
            require(all(type(scores[item]) in (int, float) and math.isfinite(scores[item]) for item in candidates), 'Nonfinite or invalid CF score')
            require(all(scores[a] >= scores[b] for a, b in zip(ranking, ranking[1:])), 'CF ranking is not score-monotone')
        require({'target', 'source', 'combined'} <= set(row['memories']), 'Missing deterministic memory views')
        by_id[rid] = row
    require(len({row['user_id'] for row in requests}) == len(requests), 'Expected one target request per independent user')
    require(set(labels) == set(by_id), 'Labels and requests do not match')
    require(all(isinstance(target, str) and target for target in labels.values()), 'Invalid held-out target ID')
    return by_id


def score_rows(requests, labels, results):
    """Validate complete factorial pairing before scoring; never drop failures."""
    labels = label_targets(labels)
    by_id = validate_fixture(requests, labels)
    expected = {(rid, order, arm) for rid in by_id for order in ORDERS for arm in READER_ARMS}
    raw, call_ids = {}, set()
    for result in results:
        key = result['request_id'], result['order'], result['arm']
        require(key in expected, 'Unknown request, arm, or order: ' + str(key))
        require(key not in raw, 'Duplicate reader row: ' + str(key))
        request = by_id[key[0]]
        require(result['user_id'] == request['user_id'] and result['domain'] == request['domain'], 'Reader identity mismatch')
        cid = result['call_id']
        require(isinstance(cid, str) and cid and cid not in call_ids, 'Duplicate or invalid model call ID')
        call_ids.add(cid)
        require(type(result['valid']) is bool, 'Reader validity must be explicit boolean')
        ranking, errors = result['ranking'], result['errors']
        require(isinstance(ranking, list) and isinstance(errors, list) and all(isinstance(error, str) for error in errors), 'Malformed ranking/errors')
        if result['valid']:
            require(len(ranking) == 10 and all(isinstance(item, str) for item in ranking) and len(set(ranking)) == 10 and set(ranking) <= set(request['candidates']), 'Illegal ranking marked valid')
            require(not errors, 'Valid ranking has errors')
        else:
            require(ranking == [] and bool(errors), 'Invalid ranking must be empty with recorded errors')
        checked_usage(result)
        raw[key] = result
    require(set(raw) == expected, 'Incomplete reader factorial: missing ' + str(sorted(expected - set(raw))))
    scored = []
    for request in requests:
        rid = request['request_id']
        target = labels[rid]
        for order in ORDERS:
            for arm in ARMS:
                state = request['tool_states'][TOOL_FOR_ARM[arm]]
                cf = state['ranking']
                value = {key: request[key] for key in ('request_id', 'user_id', 'domain', 'source_domain', 'stratum')}
                value.update(order=order, arm=arm, target_item_id=target, target_in_candidates=target in request['candidates'],
                             tool_state=TOOL_FOR_ARM[arm])
                if arm in READER_ARMS:
                    result = raw[rid, order, arm]
                    valid, strict = result['valid'], result['ranking']
                    deployed = strict if valid else cf[:10]
                    value.update(valid=valid, errors=result['errors'], call_id=result['call_id'], usage=checked_usage(result))
                else:
                    valid, strict, deployed = True, cf[:10], cf[:10]
                    value.update(valid=True, errors=[], call_id=None, usage=dict.fromkeys(USAGE_KEYS, 0))
                value['strict'] = ranking_metrics(strict, target, valid)
                value['cf_fallback'] = ranking_metrics(deployed, target)
                value['strict_ranking'] = strict
                value['fallback_ranking'] = deployed
                scored.append(value)
    return scored


def validate_native(requests, labels, rows):
    """Native catalogue outcomes are one record per user, never pool-filtered."""
    labels = label_targets(labels)
    require(isinstance(rows, list) and bool(rows), 'Complete native-backend records are required for the primary net-gain comparison')
    requests_by_id = {row['request_id']: row for row in requests}
    native = {}
    for row in rows:
        rid = row['request_id']
        require(rid in requests_by_id and rid not in native, 'Unknown or duplicate native request')
        request = requests_by_id[rid]
        for key in ('user_id', 'domain', 'stratum'):
            require(row[key] == request[key], 'Native identity mismatch: ' + key)
        require(row['target_item_id'] == labels[rid], 'Native target differs from held-out label')
        value = {key: row[key] for key in ('request_id', 'user_id', 'domain', 'stratum', 'target_item_id')}
        for arm in ('C0', 'C1'):
            ranking, rank = row[arm + '_top10'], row['target_rank_' + arm]
            require(isinstance(ranking, list) and len(ranking) == 10 and all(isinstance(item, str) and item for item in ranking) and len(set(ranking)) == 10, 'Invalid native top10: ' + arm)
            require(rank is None or (type(rank) is int and rank >= 1), 'Native catalogue rank must be positive integer or null')
            if rank is not None and rank <= 10:
                require(ranking[rank - 1] == labels[rid], 'Native catalogue rank disagrees with top10')
            else:
                require(labels[rid] not in ranking, 'Native top10 hit disagrees with full-catalogue rank')
            metrics = ranking_metrics(ranking, labels[rid])
            for saved_key, metric in (('ndcg10', 'ndcg_at_10'), ('recall10', 'recall_at_10')):
                saved = row[arm + '_' + saved_key]
                require(type(saved) in (int, float) and math.isfinite(saved) and math.isclose(saved, metrics[metric], rel_tol=0, abs_tol=1e-12), 'Native metric disagrees with top10: ' + arm + '_' + saved_key)
            value[arm + '_native'] = {**metrics, 'full_catalogue_target_rank': rank, 'top10': ranking}
        native[rid] = value
    require(set(native) == set(requests_by_id), 'Incomplete native-backend cohort')
    return native


def user_values(rows, value):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['user_id']].append(float(value(row)))
    return {user: statistics.mean(grouped[user]) for user in sorted(grouped)}


@lru_cache(maxsize=2048)
def bootstrap_values(values, replicates, seed):
    require(bool(values) and all(math.isfinite(value) for value in values), 'Empty or nonfinite paired values')
    require(type(replicates) is int and replicates > 0, 'Invalid bootstrap replicate count')
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(replicates))
    def quantile(probability):
        position = (replicates - 1) * probability
        low, high = math.floor(position), math.ceil(position)
        return draws[low] + (draws[high] - draws[low]) * (position - low)
    return {'n_users': n, 'mean_difference': statistics.mean(values), 'ci95': [quantile(.025), quantile(.975)],
            'ci97_5': [quantile(.0125), quantile(.9875)],
            'positive_users': sum(value > 1e-12 for value in values),
            'negative_users': sum(value < -1e-12 for value in values),
            'zero_users': sum(abs(value) <= 1e-12 for value in values),
            'bootstrap_replicates': replicates, 'bootstrap_seed': seed}


def paired(rows, value, replicates, seed):
    interval = bootstrap_values(tuple(user_values(rows, value).values()), replicates, seed)
    return {key: value for key, value in interval.items() if key != 'ci97_5'}


def native_difference_values(scored, native, reader_arm, native_arm, mode, metric):
    rows = [row for row in scored if row['arm'] == reader_arm]
    reader_values = user_values(rows, lambda row: row[mode][metric])
    by_user = {row['user_id']: row for row in native.values()}
    require(set(reader_values) <= set(by_user), 'Native comparison lacks reader users')
    return tuple(reader_values[user] - by_user[user][native_arm + '_native'][metric] for user in sorted(reader_values))


def primary_decision(scored, native, replicates=10000, seed=20261111):
    """Two prespecified strict-NDCG contrasts, each with a 97.5% interval.

    Bonferroni targets nominal 95% family coverage; bootstrap coverage remains
    approximate. Crossing the practical threshold is not an equivalence test.
    """
    pairs = pair_conditions(scored)
    comparisons = {}
    for name in ('D-C', 'D-C1_native'):
        if name == 'D-C':
            values = tuple(user_values(pairs, lambda row: row['arms']['D']['strict']['ndcg_at_10'] -
                                       row['arms']['C']['strict']['ndcg_at_10']).values())
        else:
            values = native_difference_values(scored, native, 'D', 'C1', 'strict', 'ndcg_at_10')
        interval = bootstrap_values(values, replicates, seed)
        comparisons[name] = {key: interval[key] for key in ('n_users', 'mean_difference', 'ci95', 'ci97_5', 'bootstrap_replicates', 'bootstrap_seed')}
        lower = interval['ci97_5'][0]
        comparisons[name]['lower_bound_exceeds_delta'] = lower > PRIMARY_DELTA and not math.isclose(lower, PRIMARY_DELTA, rel_tol=0, abs_tol=1e-12)
    met = all(value['lower_bound_exceeds_delta'] for value in comparisons.values())
    return {'endpoint': 'strict ndcg_at_10', 'absolute_practical_delta': PRIMARY_DELTA,
            'numerical_comparison_tolerance': 1e-12,
            'multiplicity_family': ['D-C', 'D-C1_native'], 'method': 'Bonferroni for two marginal 97.5% percentile intervals; nominal family coverage 95%, approximate bootstrap coverage',
            'comparisons': comparisons, 'both_primary_lower_bounds_exceed_delta': met,
            'interpretation': 'Prespecified numerical criterion for robust practical net gain is met; eligibility and protocol integrity must also pass.' if met else
                              'Prespecified numerical criterion for robust practical net gain is not met. This does not establish ineffectiveness, equivalence or noninferiority.'}


def pair_conditions(scored):
    pairs = defaultdict(dict)
    for row in scored:
        key = row['request_id'], row['order']
        require(row['arm'] not in pairs[key], 'Duplicate scored condition')
        pairs[key][row['arm']] = row
    result = []
    for key, arms in sorted(pairs.items()):
        require(set(arms) == set(ARMS), 'Incomplete six-arm pairing')
        result.append({'user_id': arms['C0']['user_id'], 'request_id': key[0], 'order': key[1], 'arms': arms})
    return result


def arm_summaries(scored):
    result = {}
    for arm in ARMS:
        rows = [row for row in scored if row['arm'] == arm]
        require(rows, 'Empty arm')
        value = {'users': len({row['user_id'] for row in rows}), 'queries': len(rows),
                 'invalid_outputs': sum(not row['valid'] for row in rows),
                 'mean_query_usage': {key: statistics.mean(row['usage'][key] for row in rows) for key in USAGE_KEYS},
                 'total_query_usage': {key: sum(row['usage'][key] for row in rows) for key in USAGE_KEYS}}
        for mode in MODES:
            value[mode] = {metric: statistics.mean(user_values(rows, lambda row: row[mode][metric]).values()) for metric in METRICS}
        result[arm] = value
    return result


def paired_contrasts(scored, replicates=10000, seed=20261111, native=None):
    pairs = pair_conditions(scored)
    result = {}
    for name, (treatment, control) in CONTRASTS.items():
        result[name] = {mode: {metric: paired(pairs, lambda row: row['arms'][treatment][mode][metric] - row['arms'][control][mode][metric], replicates, seed)
                              for metric in METRICS} for mode in MODES}
    result['source_text_by_tool_interaction_(D-C)-(B-A)'] = {
        mode: {metric: paired(pairs, lambda row: (row['arms']['D'][mode][metric] - row['arms']['C'][mode][metric]) -
                              (row['arms']['B'][mode][metric] - row['arms']['A'][mode][metric]), replicates, seed)
               for metric in METRICS} for mode in MODES}
    if native is not None:
        result['D-C1_native'] = {mode: {metric: {key: value for key, value in bootstrap_values(
            native_difference_values(scored, native, 'D', 'C1', mode, metric), replicates, seed).items() if key != 'ci97_5'}
                                      for metric in METRICS} for mode in MODES}
        user_ids = {row['user_id'] for row in scored}
        selected_native = [row for row in native.values() if row['user_id'] in user_ids]
        result['C1_native-C0_native'] = {metric: {key: value for key, value in bootstrap_values(
            tuple(row['C1_native'][metric] - row['C0_native'][metric] for row in sorted(selected_native, key=lambda row: row['user_id'])),
            replicates, seed).items() if key != 'ci97_5'} for metric in METRICS}
    return result


def source_text_transitions(scored):
    pairs = pair_conditions(scored)
    result = {}
    for name, (direct, baseline, treatment) in {'target_tool_B-A': ('C0', 'A', 'B'), 'cross_tool_D-C': ('C1', 'C', 'D')}.items():
        result[name] = {}
        for mode in MODES:
            cells = {format(i, '03b'): [] for i in range(8)}
            rank_changes = Counter()
            for pair in pairs:
                values = [pair['arms'][arm][mode] for arm in (direct, baseline, treatment)]
                bits = ''.join(str(int(value['recall_at_10'])) for value in values)
                cells[bits].append([pair['request_id'], pair['order']])
                old, new = values[1], values[2]
                if old['recall_at_10'] and new['recall_at_10']:
                    delta = new['ndcg_at_10'] - old['ndcg_at_10']
                    rank_changes['both_hit_improved' if delta > 1e-12 else 'both_hit_worsened' if delta < -1e-12 else 'both_hit_tied'] += 1
                elif new['recall_at_10']:
                    rank_changes['new_hit'] += 1
                elif old['recall_at_10']:
                    rank_changes['lost_hit'] += 1
                else:
                    rank_changes['both_miss'] += 1
            result[name][mode] = {'hit_cells_direct_target_text_combined_text': {key: {'queries': len(value), 'request_orders': value} for key, value in cells.items()},
                                 'rank_changes': dict(rank_changes)}
    return result


def analyze(requests, labels, results, native_rows=None, replicates=10000, seed=20261111):
    labels = label_targets(labels)
    scored = score_rows(requests, labels, results)
    native = validate_native(requests, labels, native_rows)
    pairs = pair_conditions(scored)
    groups = {}
    for field in ('domain', 'stratum', 'order'):
        groups[field] = {}
        for name in sorted({row[field] for row in scored}):
            subset = [row for row in scored if row[field] == name]
            groups[field][name] = {'arms': arm_summaries(subset), 'paired_contrasts': paired_contrasts(subset, replicates, seed, native)}
    token_differences = {name: {key: paired(pairs, lambda row: row['arms'][treatment]['usage'][key] - row['arms'][control]['usage'][key], replicates, seed)
                              for key in USAGE_KEYS} for name, (treatment, control) in {'D-C': ('D', 'C'), 'B-A': ('B', 'A')}.items()}
    order_interaction = {}
    for contrast in ('D-C', 'B-A'):
        treatment, control = CONTRASTS[contrast]
        order_interaction[contrast] = {}
        for mode in MODES:
            order_interaction[contrast][mode] = {}
            for metric in METRICS:
                values = {order: user_values([pair for pair in pairs if pair['order'] == order],
                          lambda pair: pair['arms'][treatment][mode][metric] - pair['arms'][control][mode][metric]) for order in ORDERS}
                differences = tuple(values['cf'][user] - values['shuffled'][user] for user in sorted(values['cf']))
                order_interaction[contrast][mode][metric] = {key: value for key, value in bootstrap_values(differences, replicates, seed).items() if key != 'ci97_5'}
    coverage = sum(labels[row['request_id']] in row['candidates'] for row in requests)
    return {'schema': 'cross_domain_transfer_analysis_v1', 'users': len(requests), 'reader_calls': len(results),
            'bootstrap_configuration': {'replicates': replicates, 'seed': seed, 'unit': 'user', 'method': 'paired percentile'},
            'independent_unit': 'user; two display orders averaged before bootstrap',
            'primary_contrasts': ['D-C', 'D-C1_native'], 'primary_endpoint': 'strict ndcg_at_10',
            'primary_decision': primary_decision(scored, native, replicates, seed),
            'arm_definitions': {'C0': 'direct target-domain CF', 'C1': 'direct cross-domain CF',
                                'A': 'target CF + target facts', 'B': 'target CF + target/source facts',
                                'C': 'cross CF + target facts', 'D': 'cross CF + target/source facts'},
            'candidate_coverage': {'users_with_target_in_common_pool': coverage, 'users_without_target_in_common_pool': len(requests) - coverage,
                                   'recall_ceiling_at_pool_size': coverage / len(requests), 'uncovered_users_retained_as_zero': True},
            'arms': arm_summaries(scored), 'paired_contrasts': paired_contrasts(scored, replicates, seed, native),
            'native_backend_evaluation': {'scope': 'Full-catalogue direct CF, one value per user; kept separate from common-pool arms. D-C1_native compares the complete reader pipeline with the unrestricted direct cross-domain CF.',
                                          'users': len(native),
                                          'arms': {arm + '_native': {metric: statistics.mean(row[arm + '_native'][metric] for row in native.values()) for metric in METRICS} for arm in ('C0', 'C1')},
                                          'per_user_metrics': list(native.values())},
            'source_text_hit_transitions': source_text_transitions(scored), 'order_interaction_cf_minus_shuffled': order_interaction,
            'descriptive_subgroups': groups, 'paired_source_text_token_differences': token_differences,
            'query_usage_all_reader_calls': {key: sum(row['usage'][key] for row in results) for key in USAGE_KEYS},
            'memory_construction_llm_usage': dict.fromkeys(USAGE_KEYS, 0), 'memory_update_usage': None,
            'cost_scope': 'Deterministic fixture memory construction has zero LLM calls; CPU, CF training, embeddings, updates and latency are not represented by query tokens.',
            'limitations': ['Common-pool ranking comparisons do not measure changes in native catalogue retrieval. Native backend results are reported separately.',
                            'Source-fact addition changes information and input length; these contrasts do not isolate pure linguistic semantics.',
                            'Target text is present in every reader arm; the value of target text itself is not identified.',
                            'Two display orders are repeated measurements, not independent users or longitudinal memory reuse.',
                            'The two primary strict-NDCG contrasts D-C and D-C1_native use 97.5% marginal percentile intervals with Bonferroni for nominal 95% family coverage; both lower bounds must exceed 0.01. Bootstrap coverage is approximate.',
                            'D-C1 within the common target-CF pool is secondary and cannot establish superiority over unrestricted direct cross-domain CF.',
                            'Failure to cross the primary practical threshold does not establish ineffectiveness, equivalence or noninferiority. All remaining 95% intervals, subgroups and secondary contrasts are descriptive and not multiplicity-adjusted.',
                            'Hit transitions and rank changes describe outcomes, not causal mechanisms. A top-10 miss has no observed reader rank.',
                            'The analyzer verifies result schema and complete pairing; temporal provenance, candidate construction and server execution require separate integrity audits.'],
            'per_query_metrics': scored, 'llm_calls_issued_by_analysis': 0}


def render_html(report, path, json_name):
    def table(headers, rows):
        return '<table><tr>' + ''.join('<th>' + html.escape(str(v)) + '</th>' for v in headers) + '</tr>' + ''.join('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row) + '</tr>' for row in rows) + '</table>'
    rows = []
    for arm in ARMS:
        value = report['arms'][arm]
        rows.append([arm, report['arm_definitions'][arm], '%.5f' % value['strict']['ndcg_at_10'], '%.5f' % value['cf_fallback']['ndcg_at_10'],
                     '%.5f' % value['strict']['recall_at_10'], '%.5f' % value['cf_fallback']['recall_at_10'], value['invalid_outputs'],
                     '%.2f / %.2f' % (value['mean_query_usage']['prompt_tokens'], value['mean_query_usage']['completion_tokens'])])
    contrast_rows = []
    for name, modes in report['paired_contrasts'].items():
        if name == 'C1_native-C0_native':
            continue
        values = [name]
        for mode in MODES:
            value = modes[mode]['ndcg_at_10']
            values.append('%+.5f [%+.5f, %+.5f]' % (value['mean_difference'], *value['ci95']))
        contrast_rows.append(values)
    body = '<h1>Cross-domain transfer: six frozen conditions</h1><p>%d independent users; %d reader calls. All held-out targets absent from the candidate pool remain in the denominator.</p>' % (report['users'], report['reader_calls'])
    body += '<p><strong>Selected source-CF alpha: %s. Factorial degenerate: %s.</strong> %s</p>' % (
        html.escape(str(report['selected_alpha'])), html.escape(str(report['factorial_degenerate'])),
        html.escape(report['fixture_provenance_validation']['factorial_interpretation']))
    body += table(['Arm', 'Condition', 'Strict NDCG@10', 'Fallback NDCG@10', 'Strict Recall@10', 'Fallback Recall@10', 'Invalid', 'Input / output tokens'], rows)
    body += '<p>Primary contrasts: D−C (source facts with the cross-domain CF fixed), D−C1_native (net system effect versus unrestricted direct cross-domain CF). C0/C1 in the table above rank only the common candidate pool and are not native retrieval baselines. Strict scoring assigns invalid outputs zero; fallback uses the CF belonging to that arm.</p>'
    body += table(['Native catalogue baseline', 'NDCG@10', 'Recall@10'], [[arm, '%.5f' % values['ndcg_at_10'], '%.5f' % values['recall_at_10']] for arm, values in report['native_backend_evaluation']['arms'].items()])
    decision = report['primary_decision']
    body += table(['Primary strict-NDCG contrast', 'Difference', '97.5% marginal CI', 'Lower bound > 0.01'],
                  [[name, '%+.5f' % value['mean_difference'], '[%+.5f, %+.5f]' % tuple(value['ci97_5']), value['lower_bound_exceeds_delta']]
                   for name, value in decision['comparisons'].items()])
    body += '<p>' + html.escape(decision['interpretation']) + ' ' + html.escape(decision['method']) + '.</p>'
    body += '<p>The following 95% intervals are descriptive; primary decisions use the separate 97.5% intervals above.</p>'
    body += table(['Contrast', 'Strict NDCG difference [95% CI]', 'Fallback NDCG difference [95% CI]'], contrast_rows)
    body += '<ul>' + ''.join('<li>' + html.escape(v) + '</li>' for v in report['limitations']) + '</ul>'
    body += '<p><a href="' + html.escape(json_name, quote=True) + '">Complete metrics, source hashes, subgroup tables and native-backend records</a></p>'
    with path.open('x') as stream:
        stream.write('<!doctype html><html lang="en"><meta charset="utf-8"><title>Cross-domain transfer audit</title><style>body{font:15px/1.5 system-ui;max-width:1400px;margin:30px auto;padding:0 18px}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border-bottom:1px solid #ccd;padding:7px;text-align:left}th{background:#eef3f8}</style><body>' + body + '</body></html>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native', type=Path, help='Defaults to fixture/backend_native.jsonl; never substituted by common-pool CF')
    parser.add_argument('--bootstrap-replicates', type=int, choices=(BOOTSTRAP_REPLICATES,), default=BOOTSTRAP_REPLICATES)
    parser.add_argument('--bootstrap-seed', type=int, choices=(BOOTSTRAP_SEED,), default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    sidecars = (args.output, args.output.with_suffix('.html'), args.output.with_suffix('.REPRODUCE.txt'))
    require(not any(path.exists() for path in sidecars), 'Refusing to overwrite analysis or sidecars')
    requests_path, labels_path = args.fixture / 'requests.jsonl', args.fixture / 'labels.json'
    requests, labels = read_jsonl(requests_path), read_json(labels_path)
    provenance_paths = [args.fixture / name for name in ('protocol.json', 'selection.json', 'manifest.json', 'DONE.json')]
    require(all(path.is_file() for path in provenance_paths), 'Frozen fixture provenance or completion marker missing')
    completion = validate_completion(args.fixture)
    provenance = validate_provenance(requests, labels, *(read_json(path) for path in provenance_paths[:3]))
    paths = sorted(args.run_root.glob('shard*/results.jsonl'))
    require(bool(paths), 'No reader result files')
    results = [row for path in paths for row in read_jsonl(path)]
    native_path = args.native or args.fixture / 'backend_native.jsonl'
    require(native_path.exists(), 'Missing separate native-backend evaluation')
    native = read_jsonl(native_path)
    report = analyze(requests, labels, results, native, args.bootstrap_replicates, args.bootstrap_seed)
    report['fixture_provenance_validation'] = provenance
    report['fixture_completion_validation'] = completion
    for key in ('selected_alpha', 'source_cf_abandoned_if_alpha_zero', 'factorial_degenerate'):
        report[key] = provenance[key]
    report['limitations'].insert(0, provenance['factorial_interpretation'])
    sources = [requests_path, labels_path, native_path, *provenance_paths, Path(__file__), *paths]
    report['source_files'] = [{'path': str(path.resolve()), 'sha256': file_hash(path)} for path in sources]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    render_html(report, args.output.with_suffix('.html'), args.output.name)
    argv = list(sys.argv)
    argv[argv.index('--output') + 1] = str(args.output.with_name(args.output.stem + '_rerun.json'))
    with args.output.with_suffix('.REPRODUCE.txt').open('x') as stream:
        stream.write('Run from repository root. Offline analysis; zero model calls. Output paths must not exist.\n\npython3 -B ' + shlex.join(argv) + '\n')
    print(json.dumps({'output': str(args.output), 'users': report['users'], 'reader_calls': report['reader_calls'], 'usage': report['query_usage_all_reader_calls']}))


if __name__ == '__main__':
    main()
