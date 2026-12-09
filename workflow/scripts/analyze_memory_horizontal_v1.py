#!/usr/bin/env python3
"""Independent, offline horizontal-study audit; publish only after BOTH finish.

No network/model methods are called. Original records and protocols stay read
only. --self-test uses synthetic data; --readiness reveals completion only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

import run_cross_domain_memory_use as base
from analyze_cross_domain_memory_use import evaluate_ranking
from analyze_memory_boundary_supplement_v1 import paired_bootstrap, checked_components
from run_memory_horizontal_v1 import ROOT, RUN, OLD, QWEN, input_path, read, sha, verify, stage_spec

REPORT = ROOT / 'reports/memory_horizontal_v1'
EXPERIMENTS = ('new_domain', 'alt_writer')
METRICS = ('ndcg10', 'hr10')
REPLICATES, SEED, DELTA = 10000, 20261111, 0.01
OLD_LF_NDCG = 0.23656092746034946


def require(test, message):
    if not test:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)


def readiness():
    result = {}
    for experiment in EXPERIMENTS:
        result[experiment] = {}
        for stage in ('writer', 'reader'):
            directory = RUN / experiment / stage
            entries = {}
            for name in ('FINISHED.json', 'SERVER_RECONCILIATION.json'):
                path = directory / name
                entries[name] = path.is_file() and read(path).get('passed') is True
            result[experiment][stage] = entries
    return {'ready': all(v for stages in result.values() for entries in stages.values()
                         for v in entries.values()), 'stages': result}


def checked_ledger(path, config_hash):
    starts, dones = {}, {}
    with path.open() as handle:
        for line in handle:
            require(line.endswith('\n'), f'Truncated ledger: {path}')
            entry = json.loads(line)
            require(entry.get('config_hash') == config_hash, f'Ledger config mismatch: {path}')
            key = entry['call_id']
            if entry.get('event') == 'START':
                require(key not in starts and key not in dones, f'Duplicate START: {path}')
                starts[key] = entry
            else:
                require(entry.get('event') == 'DONE' and key in starts and key not in dones,
                        f'Unmatched/unknown ledger event: {path}')
                dones[key] = entry
    require(set(starts) == set(dones), f'Ambiguous unfinished requests: {path}')
    return starts, dones


def checked_rows(experiment):
    path = input_path(experiment)
    raw_list = read(path)
    normalized = base.prepare_rows(path)
    require(len(raw_list) == len(normalized) > 0, f'Empty or inconsistent cohort: {experiment}')
    raw, rows = {}, {}
    users = set()
    for item, row in zip(raw_list, normalized):
        key = row['episode_key']
        require(row['user_id'] not in users, f'Repeated user: {experiment}')
        users.add(row['user_id'])
        raw[key], rows[key] = item, row
        candidates = item['candidates']
        require(len({c['item_id'] for c in candidates}) == 50, 'Repeated candidate items')
        require(sum(c['item_id'] == item['target_item_id'] for c in candidates) == 1,
                'Target must occur exactly once in candidate pool')
        require(0 < len(item['source_evidence']) <= 6, 'Source-history count changed')
        require(all(f['timestamp'] < item['target_timestamp'] for f in item['source_evidence']),
                'Source event is not strictly before target')
        require(item['source_domain'] != item['target_domain'], 'Non-cross-domain event')
    frozen = read(RUN / experiment / 'INPUT_FREEZE.json')
    require(frozen['n_users'] == len(rows), 'Input freeze count mismatch')
    for name, expected in frozen['files'].items():
        require(sha(ROOT / name) == expected, 'Frozen input changed: ' + name)
    if experiment == 'alt_writer':
        require(len(rows) == 840, 'Original alternative-writer cohort changed')
    else:
        excluded = set(read(RUN / 'new_domain/excluded_users.json'))
        require(not users.intersection(excluded), 'New cohort overlaps exclusion registry')
        counts = Counter(r['target_domain'] for r in rows.values())
        require(set(counts) <= {'CDs_and_Vinyl', 'Video_Games'}
                and all(n <= 420 for n in counts.values()), 'New-domain/cap mismatch')
        receipt = read(RUN / 'new_domain/DATA_FINISHED.json')
        require(receipt.get('passed') is True and receipt['prepared_sha256'] == sha(path),
                'New-domain preparation receipt mismatch')
        require(receipt['n_users'] == len(rows), 'Data receipt cohort count mismatch')
    return raw, rows


def response_integrity(record, model):
    require(record.get('transport_error') is None and record.get('physical_usage_known') is True,
            'Unresolved physical response')
    require(record.get('http_status') == 200 and record.get('response_model') == model,
            'HTTP status or response model mismatch')
    response = json.loads(record['raw_response'])
    require(len(response['choices']) == 1, 'Multiple completion choices')
    choice = response['choices'][0]
    for field, actual in {
        'response_id': response['id'], 'response_model': response['model'],
        'usage': response['usage'], 'raw_output': choice['message']['content'],
        'finish_reason': choice['finish_reason'],
        'server_fingerprint': response.get('system_fingerprint'),
    }.items():
        require(record[field] == actual, 'Raw response field mismatch: ' + field)
    usage = record['usage']
    require(all(type(usage.get(k)) is int and usage[k] >= 0
                for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')), 'Bad usage')
    require(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'],
            'Token usage sum mismatch')
    require(usage['completion_tokens'] <= record['request_payload']['max_tokens'], 'Output cap exceeded')


def expected_payload(row, condition, summary, model):
    payload = (base.writer_payload(row) if condition == 'M' else
               base.reader_payload(row, {'L0': None, 'LF': row['source_text'],
                                         'LM': summary}[condition]))
    payload['model'] = model
    return payload


def checked_record(path, row, condition, summary, model, identity, config_hash,
                   ledger, directory):
    record = read(path)
    payload = expected_payload(row, condition, summary, model)
    prompt_hash = base.digest(payload)
    call_id = base.digest({'config_hash': config_hash, 'row_hash': row['row_hash'],
                           'condition': condition, 'prompt_hash': prompt_hash})
    expected = {
        'episode_key': row['episode_key'], 'user_id': row['user_id'],
        'request_id': row['request_id'], 'source_domain': row['source_domain'],
        'target_domain': row['target_domain'], 'row_hash': row['row_hash'],
        'source_hash': row['source_hash'], 'config_hash': config_hash,
        'prompt_hash': prompt_hash, 'call_id': call_id, 'condition': condition,
        'stage': 'writer' if condition == 'M' else 'reader', 'phase': 'confirmation',
        'model': model, 'server_identity': identity, 'request_payload': payload,
    }
    for field, value in expected.items():
        require(record.get(field) == value, f'Record {field} mismatch: {path}')
    starts, dones = ledger
    require(call_id in starts and call_id in dones, f'Record absent from ledger: {path}')
    for entry in (starts[call_id], dones[call_id]):
        for field in ('config_hash', 'row_hash', 'prompt_hash', 'episode_key', 'user_id',
                      'request_id', 'phase', 'stage', 'condition', 'model', 'base_url'):
            require(entry[field] == record[field], f'Ledger {field} mismatch: {path}')
        require(entry['result_path'] == str(path.relative_to(directory)), 'Ledger result path mismatch')
    done = dones[call_id]
    require(done['result_hash'] == base.digest(record), 'Ledger result checksum mismatch')
    for field in ('usage', 'finish_reason', 'response_model', 'http_status', 'valid', 'fallback_used'):
        require(done[field] == record[field], 'DONE response/validity mismatch: ' + field)
    response_integrity(record, model)
    previous = base.MODEL
    try:
        base.MODEL = model
        validation = (base.validate_writer(record, row) if condition == 'M'
                      else base.validate_reader(record, row))
    finally:
        base.MODEL = previous
    for field, value in validation.items():
        require(type(record[field]) is type(value) and record[field] == value,
                f'Recomputed validation differs in {field}: {path}')
    health_path = directory / record['health_snapshot_path']
    health = read(health_path)
    require(health_path.stem == base.digest(health) and health['status'] == 'ready'
            and health['model'] == model, 'Health snapshot identity mismatch')
    require(all(health['manifest'][k] == identity[k] for k in identity if k != 'model'),
            'Health manifest identity mismatch')
    return record


def local_server_path(value):
    path = Path(value)
    if not path.is_absolute():
        return ROOT / path
    remote = Path('/home/user/agent4rec')
    if path.is_relative_to(remote):
        return ROOT / path.relative_to(remote)
    require(path.is_relative_to(ROOT), 'Server log is outside the project')
    return path


def checked_server(directory, experiment, stage, spec, records):
    receipt = read(directory / 'SERVER_RECONCILIATION.json')
    run_id = f'memory_horizontal_v1/{experiment}/{stage}'
    server_path = local_server_path(spec['server_log'])
    require(local_server_path(receipt['server_log']) == server_path and receipt['run_id'] == run_id,
            'Server reconciliation identity mismatch')
    actual = {}
    with server_path.open() as handle:
        for line in handle:
            require(line.endswith('\n'), 'Partial server log line; retry offline audit later')
            entry = json.loads(line)
            if entry.get('client_run_id') != run_id or entry.get('record_type') != 'physical_completion':
                continue
            key = entry['client_call_id']
            require(key not in actual, 'Duplicate physical completion')
            actual[key] = entry
    by_call = {r['call_id']: r for r in records.values()}
    require(len(by_call) == len(records) and set(actual) == set(by_call),
            'Physical completion/request bijection failed')
    require(receipt.get('passed') is True and receipt['physical_completions'] == len(records)
            and receipt['client_records'] == len(records), 'Server receipt count mismatch')
    response_ids = []
    for key, record in by_call.items():
        server = actual[key]
        require(server['requested'] == record['request_payload'] and server['usage'] == record['usage']
                and server['request_id'] == record['response_id'], 'Physical response/payload mismatch')
        response_ids.append(record['response_id'])
    require(len(set(response_ids)) == len(response_ids), 'Repeated physical response ID')
    require(receipt['response_ids_sha256'] == base.digest(sorted(response_ids)), 'Response-ID receipt mismatch')
    return {'passed': True, 'physical_completions': len(records), 'server_log': str(server_path),
            'production_rows_sha256': base.digest([actual[k] for k in sorted(actual)]),
            'receipt_sha256': sha(directory / 'SERVER_RECONCILIATION.json')}


def checked_stage(experiment, stage, rows, protocol, writers=None):
    directory = RUN / experiment / stage
    spec = stage_spec(protocol, experiment, stage)
    config_file = read(directory / 'RUN_CONFIG.json')
    config, config_hash = config_file['config'], config_file['config_hash']
    require(base.digest(config) == config_hash, 'Stage config hash mismatch')
    for field, expected in {
        'experiment': experiment, 'stage': stage, 'model': spec['model'],
        'server_identity': spec['expected_server_identity'], 'automatic_retries': 0,
        'protocol_sha256': sha(RUN / 'protocol.json'), 'freeze_sha256': sha(RUN / 'FREEZE.json'),
        'input_freeze_sha256': sha(RUN / experiment / 'INPUT_FREEZE.json'),
        'payload_manifest_sha256': sha(directory / 'PAYLOAD_MANIFEST.json'),
    }.items():
        require(config.get(field) == expected, 'Stage config field mismatch: ' + field)
    ledger = checked_ledger(directory / 'requests.jsonl', config_hash)
    records, payload_manifest, file_hashes = {}, [], {}
    for key, row in rows.items():
        arms = ['M'] if stage == 'writer' else (['LM'] if experiment == 'alt_writer'
               else [c for c in row['condition_order'] if c in ('L0', 'LF', 'LM')])
        for arm in arms:
            path = directory / ('writers' if stage == 'writer' else 'readers') / (
                key + ('.json' if stage == 'writer' else '__' + arm + '.json'))
            summary = None if writers is None else writers[key, 'M']['summary']
            record = checked_record(path, row, arm, summary, spec['model'],
                                    spec['expected_server_identity'], config_hash, ledger, directory)
            if stage == 'reader':
                own = writers[key, 'M']
                for field, value in {
                    'own_summary_fallback': own['summary_fallback'],
                    'memory_fallback': own['summary_fallback'] if arm == 'LM' else False,
                    'memory_writer_episode_key': key if arm == 'LM' else None,
                    'memory_summary_hash': own['summary_hash'] if arm == 'LM' else None,
                    'condition_order': arms,
                }.items():
                    require(record.get(field) == value, 'Reader summary linkage mismatch: ' + field)
            records[key, arm] = record
            file_hashes[str(path.relative_to(ROOT))] = sha(path)
            payload_manifest.append({'episode_key': key, 'condition': arm,
                                     'payload_sha256': base.digest(record['request_payload'])})
    record_dir = directory / ('writers' if stage == 'writer' else 'readers')
    require(len(list(record_dir.glob('*.json'))) == len(records) == len(ledger[0]),
            'Extra/missing records or physical STARTs')
    require(read(directory / 'PAYLOAD_MANIFEST.json') == payload_manifest, 'Payload manifest differs')
    receipt = read(directory / 'FINISHED.json')
    invalid = sum(not r['valid'] for r in records.values())
    require(receipt.get('passed') is True and receipt['n_users'] == len(rows)
            and receipt['completed'] == receipt['model_calls'] == len(records)
            and receipt['invalid'] == invalid, 'Stage FINISHED receipt mismatch')
    token = read(directory / 'TOKEN_AUDIT.json')
    require(token['requests'] == len(records) and token['truncated_tokens'] == 0,
            'Token audit count/truncation mismatch')
    require(token['chat_template_sha256'] == spec['expected_server_identity']['chat_template_sha256'],
            'Token-audit template mismatch')
    require(token['max_prompt_tokens'] + (192 if stage == 'writer' else 256) <= token['model_context'],
            'Context overflow in token audit')
    require(min(r['usage']['prompt_tokens'] for r in records.values()) == token['min_prompt_tokens']
            and max(r['usage']['prompt_tokens'] for r in records.values()) == token['max_prompt_tokens'],
            'Physical prompt-token extrema differ from offline audit')
    server = checked_server(directory, experiment, stage, spec, records)
    return records, {'passed': True, 'records': len(records), 'invalid': invalid,
                     'model': spec['model'], 'server_identity': spec['expected_server_identity'],
                     'record_manifest_sha256': base.digest(file_hashes), 'server': server,
                     'run_config_sha256': sha(directory / 'RUN_CONFIG.json'),
                     'payloads_and_raw_response_parsing_independently_checked': True}


def checked_original(rows, protocol):
    directory = OLD / 'reader/confirmation'
    wrapped = read(directory / 'run_config.json')
    config, config_hash = wrapped['config'], wrapped['config_hash']
    require(base.digest(config) == config_hash and config['server_identity'] ==
            protocol['qwen']['expected_server_identity'], 'Old/current Qwen identity differs')
    ledger = checked_ledger(directory / 'requests.jsonl', config_hash)
    writers, records = {}, {}
    for key, row in rows.items():
        writer = checked_record(directory / 'writers' / (key + '.json'), row, 'M', None,
                                QWEN, config['server_identity'], config_hash, ledger, directory)
        writers[key, 'M'] = writer
        for arm in ('L0', 'LF', 'LM'):
            record = checked_record(directory / 'readers' / (key + '__' + arm + '.json'),
                                    row, arm, writer['summary'], QWEN, config['server_identity'],
                                    config_hash, ledger, directory)
            require(record['own_summary_fallback'] == writer['summary_fallback'],
                    'Original own-summary status differs')
            records[key, arm] = record
    return writers, records, {'passed': True, 'reader_records': len(records),
                             'writer_records': len(writers), 'Qwen_identity_identical': True,
                             'original_global_server_logs_independently_reconciled': False}


def independent_metric(raw, ranking):
    aliases = {c['alias'] for c in raw['candidates']}
    require(isinstance(ranking, list) and len(ranking) == 10 and len(set(ranking)) == 10
            and all(isinstance(a, str) and a in aliases for a in ranking), 'Invalid evaluated ranking')
    targets = [c['alias'] for c in raw['candidates'] if c['item_id'] == raw['target_item_id']]
    require(len(targets) == 1, 'Nonunique target alias')
    rank = next((i for i, alias in enumerate(ranking, 1) if alias == targets[0]), None)
    return {'ndcg10': 0.0 if rank is None else 1.0 / math.log2(rank + 1),
            'hr10': float(rank is not None)}


def checked_metrics(raw, ranking, counter):
    first, second = evaluate_ranking(raw, ranking), independent_metric(raw, ranking)
    for metric in METRICS:
        counter['metric_values_checked'] += 1
        require(close(first[metric], second[metric]), 'Independent metric implementation differs')
    return np.asarray([second[m] for m in METRICS], dtype=float)


def assemble(experiment, raw, rows, readers, writers, original, old_writers, counter):
    keys = sorted(rows)
    arms = ['C', 'L0', 'LF', 'LM'] + (['LM_old'] if experiment == 'alt_writer' else [])
    metrics = {a: [] for a in arms}
    valid = {a: [] for a in arms}
    no_fallback = []
    for key in keys:
        metrics['C'].append(checked_metrics(raw[key], raw[key]['cf_ranking'], counter))
        valid['C'].append(True)
        for arm in arms[1:]:
            if experiment == 'alt_writer' and arm in ('L0', 'LF', 'LM_old'):
                record = original[key, 'LM' if arm == 'LM_old' else arm]
            else:
                record = readers[key, arm]
            metrics[arm].append(checked_metrics(raw[key], record['ranking'], counter))
            valid[arm].append(record['valid'])
        fallback = writers[key, 'M']['summary_fallback']
        if experiment == 'alt_writer':
            fallback = fallback or old_writers[key, 'M']['summary_fallback']
        no_fallback.append(not fallback)
    return keys, {a: np.asarray(x) for a, x in metrics.items()}, {
        a: np.asarray(x, dtype=bool) for a, x in valid.items()}, np.asarray(no_fallback, dtype=bool)


def contrasts(arrays):
    pairs = [('LM-LF', 'LM', 'LF'), ('LM-L0', 'LM', 'L0'), ('LF-L0', 'LF', 'L0'),
             ('LM-C', 'LM', 'C'), ('LF-C', 'LF', 'C'), ('L0-C', 'L0', 'C')]
    if 'LM_old' in arrays:
        pairs += [('LM_new-LM_old', 'LM', 'LM_old'), ('LM_old-LF', 'LM_old', 'LF'),
                  ('LM_old-L0', 'LM_old', 'L0')]
    return {name: arrays[first] - arrays[second] for name, first, second in pairs}


def changes(values):
    up, down = values > 0, values < 0
    return {'improved': int(up.sum()), 'worsened': int(down.sum()),
            'metric_unchanged': int((values == 0).sum()),
            'mean_improvement': float(values[up].mean()) if up.any() else None,
            'mean_worsening': float(values[down].mean()) if down.any() else None,
            'metric_equality_does_not_imply_equal_rankings': True}


def subset_result(indices, arrays, components, domains, strict=False, valid=None):
    n = len(indices)
    if not n:
        return {'n_users': 0, 'estimable': False, 'reason': 'empty subset'}
    current = {a: values[indices].copy() for a, values in arrays.items()}
    if strict:
        for arm in current:
            if arm != 'C':
                current[arm][~valid[arm][indices], :] = 0
    subdomains = [domains[i] for i in indices]
    subunits = [components[i] for i in indices]
    units_by_domain = {d: len({u for u, domain in zip(subunits, subdomains) if domain == d})
                       for d in sorted(set(subdomains))}
    means = {arm: {m: float(v[:, j].mean()) for j, m in enumerate(METRICS)}
             for arm, v in current.items()}
    delta = contrasts(current)
    result = {'n_users': n, 'target_domain_counts': dict(Counter(subdomains)),
              'bootstrap_units_by_domain': units_by_domain, 'means': means,
              'estimable': min(units_by_domain.values()) >= 2}
    if not result['estimable']:
        result['reason'] = 'Fewer than two resampling units in a represented target-domain stratum'
        return result
    names = [f'{name}/{m}' for name in delta for m in METRICS]
    values = np.column_stack([v[:, j] for v in delta.values() for j in range(2)])
    boot = paired_bootstrap(values, subunits, subdomains, names, replicates=REPLICATES, seed=SEED)
    result['comparisons'] = {name: {m: boot[f'{name}/{m}'] for m in METRICS} for name in delta}
    result['ndcg_change_distributions'] = {name: changes(v[:, 0]) for name, v in delta.items()}
    result['hit_transitions'] = {}
    for name, first, second in [('LM_vs_LF', 'LM', 'LF'), ('LM_vs_L0', 'LM', 'L0'),
                                ('LF_vs_L0', 'LF', 'L0')] + (
            [('LM_new_vs_LM_old', 'LM', 'LM_old')] if 'LM_old' in current else []):
        a, b = current[first][:, 1], current[second][:, 1]
        result['hit_transitions'][name] = {
            'gained': int(((a == 1) & (b == 0)).sum()), 'lost': int(((a == 0) & (b == 1)).sum()),
            'both_hit': int(((a == 1) & (b == 1)).sum()), 'both_miss': int(((a == 0) & (b == 0)).sum())}
    return result


def overlap_description(raw):
    target, candidates, counts = 0, 0, []
    for row in raw.values():
        source = {f['item_id'] for f in row['source_evidence']}
        overlap = source.intersection(c['item_id'] for c in row['candidates'])
        target += row['target_item_id'] in source
        candidates += bool(overlap)
        counts.append(len(overlap))
    return {'n_users': len(raw), 'source_contains_target_item_users': target,
            'source_overlaps_any_candidate_users': candidates,
            'source_candidate_overlap_item_counts': dict(Counter(counts)),
            'descriptive_only_no_exclusion': True,
            'interpretation': 'Strict temporal precedence does not exclude cross-category repeated items; overlap does not by itself establish that the summary retained or used the fact.'}


def writer_description(writers):
    records = list(writers.values())
    words = [len(re.findall(r"\b\w+(?:['\u2019-]\w+)*\b", r['summary'])) for r in records]
    return {'n_users': len(records), 'summary_fallback': sum(r['summary_fallback'] for r in records),
            'generated_word_count_mean': float(np.mean([r['summary_word_count'] for r in records])),
            'effective_text_word_count_mean_including_F_fallback': float(np.mean(words)),
            'effective_text_character_count_mean': float(np.mean([len(r['summary']) for r in records])),
            'prompt_tokens_mean': float(np.mean([r['usage']['prompt_tokens'] for r in records])),
            'completion_tokens_mean': float(np.mean([r['usage']['completion_tokens'] for r in records])),
            'same_caps_do_not_imply_matched_realized_length': True}


def effect_row(experiment, name, metric, effect):
    primary = name == 'LM-LF' and metric == 'ndcg10'
    interval = 'ci97_5' if primary else 'ci95'
    low, high = effect[interval]
    practical = metric == 'ndcg10'
    return {'experiment': experiment, 'comparison': name, 'metric': metric,
            'estimate': effect['estimate'], 'ci95_low': effect['ci95'][0], 'ci95_high': effect['ci95'][1],
            'ci97_5_low': effect['ci97_5'][0], 'ci97_5_high': effect['ci97_5'][1],
            'role': 'new_prespecified_primary' if primary else 'explanatory', 'interval_used': interval,
            'direction': 'positive' if low > 0 else 'negative' if high < 0 else 'unresolved',
            'practical_threshold': DELTA if practical else None,
            'excludes_gain_ge_delta': high < DELTA if practical else None,
            'excludes_harm_ge_delta': low > -DELTA if practical else None,
            'interval_within_practical_band': low >= -DELTA and high <= DELTA if practical else None,
            'formal_equivalence_test': False}


def fmt(effect, level='ci95'):
    lo, hi = effect[level]
    return f"{effect['estimate']:+.5f}, {97.5 if level == 'ci97_5' else 95}% CI [{lo:+.5f}, {hi:+.5f}]"


def conclusion_text(analysis):
    lines = ['横向实验完成后的条件性收益分析',
             '本地生成时间：' + datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
             '两个新主比较构成单独的Bonferroni家族；主比较97.5%CI，其余95%CI。',
             '0.01实质阈值只适用于NDCG@10；以下不是等效检验或机制识别。', '']
    for name, obj in analysis['experiments'].items():
        lines += [name + '：n=' + str(obj['n_users'])]
        main = obj['main']
        if not main.get('estimable'):
            lines += ['重采样单位不足，不能进行预设区间推断。', '']
            continue
        primary = main['comparisons']['LM-LF']['ndcg10']
        lines += ['摘要−原始事实（主比较）：' + fmt(primary, 'ci97_5')]
        lo, hi = primary['ci97_5']
        lines += [('该设置支持负差，但其范围仅限本任务。' if hi < 0 else
                   '该设置支持正增量，但其范围仅限本任务。' if lo > 0 else
                   '预设主区间跨零，方向尚未得到确认；不能认定无效或等效。')]
        lines += [('区间上界低于+0.01，可排除该比较下至少此幅度的正增量。' if hi < DELTA else
                   '区间仍包含+0.01或更大正增量，不能排除实质收益。')]
        if lo <= -DELTA:
            lines += ['区间仍容许至少0.01的负向幅度。']
        for comparison in ('LM-L0', 'LF-L0', 'LM-C', 'LM_new-LM_old'):
            if comparison in main['comparisons']:
                effect = main['comparisons'][comparison]['ndcg10']
                lines += [comparison + '（解释性）：' + fmt(effect)]
                if comparison == 'LM-L0' and effect['ci95'][1] >= DELTA:
                    lines += ['摘要相对无源域输入仍不能排除至少+0.01收益。']
        lines += ['LM−LF分布：' + json.dumps(main['ndcg_change_distributions']['LM-LF'], ensure_ascii=False),
                  '指标不变不意味着完整排序未改变；改善人数多也不保证平均改善。',
                  '跨类目商品重复描述：' + json.dumps(obj['item_overlap_descriptive'], ensure_ascii=False), '']
    lines += ['论点边界：',
              '新域复验同时更换用户、领域、商品及CF；旧域与新域结果只并排比较，不作逐用户配对或因果领域效应声明。',
              '替代writer复用原Qwen reader、同一840用户及原始L0/LF/LM基线。判断writer变化应看LM_new−LM_old，不看两个显著性标签是否不同。',
              '两个writer的上限规则相同，但实际token、词数和信息量未匹配；格式回退包含在主分析。',
              '敏感性和目标域/CF命中分层是辅助分析，受限子集改变总体，不是新增独立主检验。',
              '所有评估均为注入一个正例的固定50候选条件排序，不是端到端检索；新域自然CF覆盖率未在此推算。',
              '原全局服务日志未独立核对；此次新调用已逐条对账，不能追溯替代原日志核查。',
              '现有AI辅助审查不是人工事实真值；本轮没有新增人工审查，也没有证明摘要失真或CF锚定的机制。',
              '本报告没有自动启动任何后续实验，不能外推文字记忆普遍有效或无效。']
    return '\n'.join(lines) + '\n'


def csv_text(rows):
    buffer = io.StringIO(newline='')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def publish(files):
    REPORT.mkdir(parents=True, exist_ok=True)
    require(not any((REPORT / name).exists() for name in files), 'Refusing to overwrite final horizontal reports')
    with tempfile.TemporaryDirectory(prefix='.horizontal-export-', dir=REPORT) as temporary:
        staged = Path(temporary)
        for name, value in files.items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
            with (staged / name).open('x', encoding='utf-8', newline='') as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        for name in files:
            os.link(staged / name, REPORT / name)


def analyze():
    ready = readiness()
    require(ready['ready'], 'Both experiments must finish and reconcile before ANY effect analysis: ' + str(ready))
    protocol = verify()
    require(protocol['statistics']['bootstrap_replicates'] == REPLICATES
            and protocol['statistics']['seed'] == SEED
            and protocol['statistics']['primary_ci_level'] == .975
            and protocol['statistics']['practical_delta_ndcg_only'] == DELTA, 'Statistical protocol differs')
    state, audit = {}, {'schema': 'horizontal-independent-audit-v1', 'model_calls': 0,
                        'both_experiments_complete_before_analysis': True, 'experiments': {}}
    # Audit all records before computing any effects or choosing a conclusion.
    for experiment in EXPERIMENTS:
        raw, rows = checked_rows(experiment)
        writers, wa = checked_stage(experiment, 'writer', rows, protocol)
        readers, ra = checked_stage(experiment, 'reader', rows, protocol, writers)
        expected_summary = [{'episode_key': key, 'summary_hash': writers[key, 'M']['summary_hash'],
                             'writer_result_sha256': sha(RUN / experiment / 'writer/writers' / (key + '.json'))}
                            for key in rows]
        require(read(RUN / experiment / 'SUMMARY_FREEZE.json') == expected_summary, 'Summary freeze differs')
        state[experiment] = {'raw': raw, 'rows': rows, 'writers': writers, 'readers': readers}
        audit['experiments'][experiment] = {'writer': wa, 'reader': ra, 'n_users': len(rows)}
    require(not {r['user_id'] for r in state['new_domain']['rows'].values()}.intersection(
        r['user_id'] for r in state['alt_writer']['rows'].values()), 'Horizontal cohorts overlap')
    old_writers, old_readers, old_audit = checked_original(state['alt_writer']['rows'], protocol)
    audit['reused_original'] = old_audit
    counter = {'metric_values_checked': 0, 'metric_mismatches': 0}
    for name, item in state.items():
        assembled = assemble(name, item['raw'], item['rows'], item['readers'], item['writers'],
                             old_readers, old_writers, counter)
        item['keys'], item['arrays'], item['valid'], item['no_fallback'] = assembled
    original_report = read(OLD / 'analysis/confirmation.json')
    old_arrays = state['alt_writer']['arrays']
    for arm in ('C', 'L0', 'LF', 'LM_old'):
        original_arm = 'LM' if arm == 'LM_old' else arm
        for j, metric in enumerate(METRICS):
            require(close(old_arrays[arm][:, j].mean(), original_report['primary_cf_fallback']['methods'][original_arm][metric]),
                    'Reused baseline differs from frozen original means')
    require(close(old_arrays['LF'][:, 0].mean(), OLD_LF_NDCG), 'Original LF numeric control failed')
    audit.update(counter)
    audit['original_LF_ndcg10_control'] = {'expected': OLD_LF_NDCG, 'actual': float(old_arrays['LF'][:, 0].mean()), 'passed': True}
    audit['bootstrap_note'] = 'Frozen validated paired_bootstrap reused; metric implementation independently checked; CI is not independently recomputed by a second bootstrap implementation.'
    audit['passed'] = True
    audit['created_utc'] = base.now()
    audit['analysis_script_sha256'] = sha(Path(__file__))
    analysis = {'schema': 'memory-horizontal-analysis-v1', 'created_utc': base.now(),
                'all_planned_experiments_complete': True, 'statistics': protocol['statistics'],
                'experiments': {}, 'source_hashes': {
                    'protocol': sha(RUN / 'protocol.json'), 'freeze': sha(RUN / 'FREEZE.json'),
                    'original_analysis': sha(OLD / 'analysis/confirmation.json'),
                    'analysis_script': sha(Path(__file__)),
                    'bootstrap_script': sha(ROOT / 'scripts/analyze_memory_boundary_supplement_v1.py'),
                    'original_metric_script': sha(ROOT / 'scripts/analyze_cross_domain_memory_use.py')},
                'scope': {'conditional_50_candidate_ranking': True, 'positive_injected': True,
                          'end_to_end_retrieval': False, 'new_domain_natural_CF_coverage_computed': False,
                          'human_factuality_verified': False, 'new_model_calls_from_analyzer': 0}}
    effects, means, per_user = [], [], []
    for name, item in state.items():
        keys, arrays, valid = item['keys'], item['arrays'], item['valid']
        raw = item['raw']
        domains = [raw[k]['target_domain'] for k in keys]
        mapping = checked_components(OLD / 'reader/confirmation/donors.json', raw) if name == 'alt_writer' else {k: k for k in keys}
        components = [mapping[k] for k in keys]
        n = len(keys)
        all_indices = np.arange(n)
        common = np.logical_and.reduce([values for a, values in valid.items() if a != 'C'])
        main = subset_result(all_indices, arrays, components, domains)
        sensitivities = {
            'strict_zero': subset_result(all_indices, arrays, components, domains, strict=True, valid=valid),
            'common_valid': subset_result(np.flatnonzero(common), arrays, components, domains),
            'no_own_summary_fallback': subset_result(np.flatnonzero(item['no_fallback']), arrays, components, domains)}
        for subset in sensitivities.values():
            subset['role'] = 'sensitivity_not_new_primary'
        obj = {'n_users': n, 'bootstrap_unit': 'original_donor_component' if name == 'alt_writer' else 'user',
               'main': main, 'primary_comparison': 'LM-LF', 'primary_interval': 'ci97_5',
               'arm_definition': {'LM': 'Qwen reader consuming Mistral summary' if name == 'alt_writer' else 'Qwen reader consuming Qwen summary',
                                  'LM_old': 'Frozen original Qwen reader and Qwen summary; alt_writer only'},
               'writer': writer_description(item['writers']),
               'reader_invalid_counts': {a: int((~values).sum()) for a, values in valid.items() if a != 'C'},
               'sensitivities': sensitivities,
               'sensitivity_definitions': {
                   'common_valid': 'All compared reader arms valid, including LM_old for alt_writer',
                   'no_own_summary_fallback': 'Neither old nor new own summary fallback for alt_writer; current own fallback for new_domain; donor-only fallback is not excluded',
                   'strict_zero': 'Every invalid compared reader scores zero; C remains unchanged',
                   'restricted_population': 'Each restricted subset uses its own domain shares and surviving component members'},
               'by_target_domain': {d: subset_result(np.asarray([i for i, value in enumerate(domains) if value == d]), arrays, components, domains) for d in sorted(set(domains))},
               'cf_hit_strata': {label: subset_result(np.flatnonzero(arrays['C'][:, 1] == value), arrays, components, domains)
                                 for label, value in (('hit', 1), ('miss', 0))},
               'subgroup_role': 'descriptive_explanatory_not_causal',
               'item_overlap_descriptive': overlap_description(raw)}
        if name == 'alt_writer':
            obj['original_writer'] = writer_description(old_writers)
        analysis['experiments'][name] = obj
        for arm, values in main['means'].items():
            means.append({'experiment': name, 'arm': arm, 'n_users': n, **values})
        for comparison, metrics in main.get('comparisons', {}).items():
            for metric, effect in metrics.items():
                effects.append(effect_row(name, comparison, metric, effect))
        delta = contrasts(arrays)
        for i, key in enumerate(keys):
            line = {'experiment': name, 'episode_key': key, 'user_id': raw[key]['user_id'],
                    'target_domain': domains[i], 'source_domain': raw[key]['source_domain'],
                    'bootstrap_unit': components[i], 'common_valid': bool(common[i]),
                    'included_no_own_summary_fallback': bool(item['no_fallback'][i])}
            for arm in arrays:
                line[arm + '_valid'] = bool(valid[arm][i])
                for j, metric in enumerate(METRICS):
                    line[arm + '_' + metric] = float(arrays[arm][i, j])
            for comparison, values in delta.items():
                for j, metric in enumerate(METRICS):
                    line[comparison + '_' + metric] = float(values[i, j])
            per_user.append(line)
    verify()
    for name in EXPERIMENTS:
        checked_rows(name)
    publish({'analysis.json': analysis, 'effects.csv': csv_text(effects), 'means.csv': csv_text(means),
             'per_user.csv': csv_text(per_user), 'conclusions.txt': conclusion_text(analysis),
             'INDEPENDENT_METRIC_CHECK.json': audit})
    print(base.canonical({'passed': True, 'all_experiments_complete': True,
                          'report': str(REPORT / 'analysis.json'), **counter}), flush=True)


def self_test():
    raw = {'target_item_id': 'target', 'candidates': [{'alias': f'a{i}', 'item_id': 'target' if i == 2 else str(i)} for i in range(50)]}
    ranking = [f'a{i}' for i in range(10)]
    require(close(independent_metric(raw, ranking)['ndcg10'], .5), 'Third-rank NDCG test failed')
    ranking[1], ranking[2] = ranking[2], ranking[1]
    require(close(independent_metric(raw, ranking)['ndcg10'], 1 / math.log2(3)), 'Second-rank NDCG test failed')
    count = {'metric_values_checked': 0}
    checked_metrics(raw, ranking, count)
    try:
        independent_metric(raw, ['a2'] * 10)
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate ranking not rejected')
    arrays = {'C': np.ones((4, 2)), 'L0': np.ones((4, 2)),
              'LF': np.ones((4, 2)), 'LM': np.ones((4, 2)) * .5,
              'LM_old': np.ones((4, 2)) * .75}
    valid = {a: np.ones(4, dtype=bool) for a in arrays}
    valid['LM'][0] = False
    result = subset_result(np.arange(4), arrays, ['a', 'b', 'c', 'd'], ['X', 'X', 'Y', 'Y'])
    require(result['comparisons']['LM-LF']['ndcg10']['ci97_5'] == [-.5, -.5], 'Paired constant-contrast bootstrap failed')
    require(close(result['comparisons']['LM_new-LM_old']['ndcg10']['estimate'], -.25), 'Writer contrast incorrect')
    strict = subset_result(np.arange(4), arrays, ['a', 'b', 'c', 'd'], ['X', 'X', 'Y', 'Y'], True, valid)
    require(close(strict['means']['LM']['ndcg10'], .375), 'Strict-zero handling failed')
    require(not subset_result(np.asarray([0, 2]), arrays, ['a', 'b', 'c', 'd'], ['X', 'X', 'Y', 'Y'])['estimable'], 'Singleton strata must not imply precision')
    example = {'estimate': .005, 'ci95': [-.005, .02], 'ci97_5': [-.01, .025]}
    require(effect_row('alt_writer', 'LM-LF', 'ndcg10', example)['interval_used'] == 'ci97_5', 'Primary CI incorrect')
    require(effect_row('alt_writer', 'LM-LF', 'hr10', example)['practical_threshold'] is None, 'NDCG threshold applied to HR')
    print(base.canonical({'passed': True, 'self_test': True, 'model_calls': 0,
                          'read_new_experiment_results': False, 'synthetic_bootstrap_only': True}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--readiness', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.readiness:
        print(base.canonical(readiness()))
    else:
        analyze()
