#!/usr/bin/env python3
"""Prepare 376 bounded pilot requests offline. No HTTP, model loading, or launch."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/memory_mechanism_v2'
OUT = ROOT / 'runs/memory_mechanism_v2/pilot_prepared'
SALT = 'memory_mechanism_v2_20261115'


def h(b):
    return hashlib.sha256(b).hexdigest()


def serialized(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':')).encode()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {}
    def checked(path):
        b = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = h(b)
        return b
    sample = read_csv(REPORT / 'sample_manifest.csv')
    technical = read_csv(REPORT / 'technical_sample_manifest.csv')
    form = [r for r in sample if r['is_format_control'] == 'True']
    assert len(form) == 60 and len(technical) == 4
    ids = {r['user_id'] for r in form + technical}
    assert len(ids) == 64
    for name in ['sample_manifest.csv', 'technical_sample_manifest.csv', 'pilot_format_control.md', 'pre_analysis_plan_v2.md']:
        checked(REPORT / name)
    raw = {}
    folder = ROOT / 'runs/cross_domain_memory_use_v1/reader/confirmation/readers'
    for arm in ('LF', 'LM'):
        for path in folder.glob('*__' + arm + '.json'):
            d = json.loads(path.read_bytes())
            if d['user_id'] in ids:
                checked(path)
                raw[(d['user_id'], arm[-1])] = d
    assert len(raw) == 128
    prep = json.loads(checked(ROOT / 'runs/cross_domain_memory_use_v1/prepared/confirmation.json'))
    episodes = {e['user_id']: e for e in prep if e['user_id'] in ids}
    requests, labels = [], []
    prompt_changes, unique_calls = 0, set()
    for stage, users in [('technical', technical), ('format', form)]:
        conditions = [('F', 10, 1), ('F', 20, 1), ('M', 10, 1), ('M', 20, 1)]
        if stage == 'format':
            conditions = [('F', 10, 1), ('F', 10, 2), ('F', 20, 1), ('M', 10, 1), ('M', 10, 2), ('M', 20, 1)]
        for row in users:
            uid = row['user_id']
            e = episodes[uid]
            target_alias = next(c['alias'] for c in e['candidates'] if c['item_id'] == e['target_item_id'])
            labels.append({'stage': stage, 'user_id': uid, 'target_alias': target_alias,
                           'target_domain': e['target_domain'], 'target_cf_rank': int(row['target_cf_rank']),
                           'target_cf_bucket': row['target_cf_bucket']})
            for rep, k, repeat in conditions:
                source = raw[uid, rep]
                payload = json.loads(json.dumps(source['request_payload']))
                assert payload['model'] == 'Qwen2.5-7B-Instruct'
                assert payload['temperature'] == 0 and payload['max_tokens'] == 256
                assert len(payload['messages']) == 2
                system = payload['messages'][0]['content']
                assert system.count('the ten best items') == 1 and system.count('exactly ten distinct supplied aliases') == 1
                if k == 20:
                    changed = system.replace('the ten best items', 'the twenty best items').replace(
                        'exactly ten distinct supplied aliases', 'exactly twenty distinct supplied aliases')
                    payload['messages'][0]['content'] = changed
                    back = changed.replace('the twenty best items', 'the ten best items').replace(
                        'exactly twenty distinct supplied aliases', 'exactly ten distinct supplied aliases')
                    assert back == system
                    prompt_changes += 1
                # No truth, group, repeat, case label, or original response is added to messages.
                assert payload['messages'][1]['content'] == source['request_payload']['messages'][1]['content']
                u = json.loads(payload['messages'][1]['content'])
                assert list(u) == ['candidates', 'source_evidence', 'target_domain']
                assert len(u['candidates']) == 50 and len({c['alias'] for c in u['candidates']}) == 50
                assert {c['alias'] for c in u['candidates']} == {c['alias'] for c in e['candidates']}
                assert [c['cf_rank'] for c in u['candidates']] == list(range(1, 51))
                arm = rep + str(k)
                key = '|'.join([SALT, 'schedule', stage, uid, arm, str(repeat)])
                keyhash = h(key.encode())
                call_id = 'mmv2-measure-' + keyhash[:24]
                assert call_id not in unique_calls
                unique_calls.add(call_id)
                requests.append({'stage': stage, 'call_id': call_id, 'user_id': uid, 'arm': arm,
                                 'repeat': repeat, 'requested_k': k, 'schedule_hash': keyhash,
                                 'request_sha256': h(serialized(payload)), 'payload': payload})
    requests.sort(key=lambda r: (0 if r['stage'] == 'technical' else 1, r['schedule_hash']))
    assert len(requests) == 376 and prompt_changes == 128
    assert sum(r['stage'] == 'technical' for r in requests) == 16
    by = {(r['user_id'], r['arm'], r['repeat']): r for r in requests if r['stage'] == 'format'}
    for u in [r['user_id'] for r in form]:
        for rep in ['F', 'M']:
            assert by[u, rep+'10', 1]['request_sha256'] == by[u, rep+'10', 2]['request_sha256']
    protocol = {
        'status': 'PREPARED_NOT_AUTHORIZED_NOT_RUN', 'new_model_calls': 0,
        'technical_reader_cap': 16, 'formal_reader_cap': 360, 'total_reader_cap': 376,
        'writer_cap': 0, 'encoder_cap': 0, 'implicit_retries_allowed': 0,
        'technical_gate': '16/16 valid and untruncated before format phase',
        'formal_gate': {'valid_top20': '>=118/120', 'exact_ordered_repeat10': '>=114/120',
                        'exact_ordered_top10_vs_top20_prefix_using_repeat1': '>=114/120'},
        'stop_after_stage': 'format: requires separate authorization for pilot extension or main',
        'on_failure': 'retain records and stop; no automatic full50 or prompt/budget tuning',
        'labels_isolated_from_payload': True, 'server_identity_check': 'PENDING_BEFORE_EXECUTION',
        'resource_check': 'NOT_PERFORMED_THIS_PREPARATION',
        'runner': 'NO_MODEL_EXECUTION_IMPLEMENTED_BY_THIS_PREPARER',
        'interpretation': 'new output task; does not recover old hidden ranks',
    }
    data = {'requests.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in requests).encode(),
            'evaluation_labels.json': (json.dumps(labels, ensure_ascii=False, indent=2)+'\n').encode(),
            'protocol.json': (json.dumps(protocol, ensure_ascii=False, indent=2)+'\n').encode(),
            'input_manifest.json': (json.dumps(inputs, ensure_ascii=False, indent=2)+'\n').encode()}
    for name, b in data.items():
        p = OUT / name
        if p.exists() and p.read_bytes() != b:
            raise RuntimeError('Prepared artifact differs; create new version instead of overwrite: ' + str(p))
    for name, b in data.items():
        (OUT / name).write_bytes(b)
    check = {'status': 'PASS', 'model_calls': 0, 'requests': 376, 'technical': 16, 'format': 360,
             'users': 64, 'top20_requests': 128, 'formal_repeat10_pairs_exact_payload': 120,
             'unchanged_user_messages': 376, 'all_candidate_pools': 50,
             'target_labels_only_in_evaluation_file': True,
             'output_hashes': {name: h(b) for name, b in data.items()},
             'preparer_sha256': h(Path(__file__).read_bytes())}
    (REPORT / 'pilot_preparation_validation.json').write_text(json.dumps(check, indent=2)+'\n')
    print(json.dumps(check))


if __name__ == '__main__':
    main()
