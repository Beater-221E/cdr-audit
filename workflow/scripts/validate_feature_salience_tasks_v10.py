#!/usr/bin/env python3
"""Independent read-only audit of frozen v10 prompt spans and asset identity."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def main():
    from transformers import AutoTokenizer
    output = ROOT / 'reports/feature_salience_v10/frozen_tasks_validation.json'
    run = ROOT / 'runs/feature_salience_v10/pilot_v1'
    prepared = ROOT / 'runs/feature_salience_v10/prepared/requests.json'
    manifest_path = ROOT / 'runs/local_qwen25_7b_v1/model_manifest_v4.json'
    config = json.loads((run / 'config.json').read_text())
    tasks = json.loads((run / 'tasks.json').read_text())
    cases = {c['request_id']: c for c in json.loads(prepared.read_text())}
    manifest = json.loads(manifest_path.read_text())
    assert sha(prepared) == config['prepared_sha256']
    assert sha(manifest_path) == config['model_manifest_sha256']
    identity = {k: v for k, v in manifest.items()
                if k not in ['identity_sha256', 'system_fingerprint', 'token_accounting']}
    assert digest(identity) == manifest['identity_sha256']
    model_path = ROOT / 'data/models/Qwen2.5-7B-Instruct'
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    file_checks = {}
    for name, expected in manifest['files'].items():
        p = model_path / name
        info = p.stat()
        assert info.st_size == expected['bytes'], name
        checked_hash = None if name.endswith('.safetensors') else sha(p)
        if checked_hash:
            assert checked_hash == expected['sha256'], name
        file_checks[name] = dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                                manifest_sha256=expected['sha256'],
                                actual_sha256_checked=checked_hash)
    runtime = {name: importlib.metadata.version(name)
               for name in ['torch', 'transformers', 'tokenizers', 'accelerate']}
    runtime['python'] = platform.python_version()
    assert runtime == manifest['runtime']
    assert sha(model_path / 'config.json') == config['model_config_sha256']
    for name, expected in config['tokenizer_sha256'].items():
        assert sha(model_path / name) == expected
    for name, expected in config['scripts_sha256'].items():
        assert sha(ROOT / name) == expected
    details, grouped, total_tokens = [], {}, 0
    for task in tasks:
        case = cases[task['request_id']]
        history = case['history_text']
        text = task['prompt']
        assert text.count(history) == 1
        base = text.index(history)
        history_stop = base + len(history)
        candidate_start = text.index('TOOL rank_candidates RESULTS', history_stop)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc['input_ids'] == task['input_ids']
        assert hashlib.sha256(text.encode()).hexdigest() == task['prompt_sha256']
        assert hashlib.sha256(json.dumps(task['input_ids'], separators=(',', ':')).encode()).hexdigest() == task['input_ids_sha256']
        assert len(enc['input_ids']) == task['input_tokens']
        method = task['method']
        feature = 'B' if method in ['repeat_B', 'steer_B_ln2', 'steer_B_ln10'] else 'A'
        spans = case['all_history_metadata_spans'] if method == 'steer_history_ln2' else case['features'][feature]['spans']
        if method != 'steer_history_ln2':
            assert all(any(x <= a < b <= y for x, y in case['positive_history_metadata_spans'])
                       for a, b in spans)
        expected_ranges = [(base + a, base + b) for a, b in spans]
        expected = [index for index, (a, b) in enumerate(enc['offset_mapping'])
                    if b > a and any(a < stop and b > start for start, stop in expected_ranges)]
        assert task['token_positions'] == expected
        assert len(expected) == task['selected_token_count']
        assert expected
        boundary_extensions, history_separator_extensions = [], []
        for index in expected:
            a, b = enc['offset_mapping'][index]
            assert b <= candidate_start
            outside = ''.join(text[pos] for pos in range(a, b) if pos < base or pos >= history_stop)
            assert not outside or outside.isspace(), (method, index, a, b, outside)
            if outside:
                history_separator_extensions.append(dict(token_index=index,
                    extra_characters=outside, token_char_start=a, token_char_end=b,
                    history_char_start=base, history_char_end=history_stop))
            assert any(a < base + stop and b > base + start
                       for start, stop in case['all_history_metadata_spans'])
            # Tokens are indivisible: record any punctuation/whitespace beyond
            # exact word spans rather than pretending sub-token precision.
            extras = ''.join(text[pos] for pos in range(a, b)
                             if not any(start <= pos < stop for start, stop in expected_ranges))
            if extras:
                boundary_extensions.append(dict(token_index=index, extra_characters=extras,
                                                extra_alphanumeric_count=sum(ch.isalnum() for ch in extras)))
        if method in ['repeat_A', 'repeat_B']:
            expected_suffix = ' | '.join(history[a:b] for a, b in spans)
            assert 'REPEATED EXISTING HISTORY TERMS\n' + expected_suffix in text
        grouped.setdefault(task['request_id'], []).append(task)
        total_tokens += len(expected)
        details.append(dict(request_id=task['request_id'], method=method,
            selected_tokens=len(expected), exact_overlap_match=True,
            all_selected_tokens_inside_history=not history_separator_extensions,
            all_nonwhitespace_token_characters_inside_history=True, candidate_token_overlap=0,
            token_boundary_extensions=boundary_extensions,
            history_separator_extensions=history_separator_extensions))
    for request_id, group in grouped.items():
        assert sorted(t['method'] for t in group) == sorted(config['arms'])
        same = [t for t in group if not t['method'].startswith('repeat_')]
        assert len({t['prompt_sha256'] for t in same}) == 1
        assert len({t['input_ids_sha256'] for t in same}) == 1
        sham = next(t for t in group if t['method'] == 'sham')
        repeat = next(t for t in group if t['method'] == 'sham_repeat')
        assert {k: v for k, v in sham.items() if k != 'method'} == {k: v for k, v in repeat.items() if k != 'method'}
        assert all(t['force_bias'] == (t['method'] != 'native_plain') for t in group)
    extensions = [e for row in details for e in row['token_boundary_extensions']]
    separators = [e for row in details for e in row['history_separator_extensions']]
    result = dict(schema='feature-salience-v10-frozen-task-validation', status='passed',
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
            [Path(__file__), run / 'config.json', run / 'tasks.json', prepared, manifest_path]},
        cases=len(cases), tasks=len(tasks), tokenizer_positions_checked=total_tokens,
        same_prompt_and_tokens_for_all_nonrepetition_arms=True,
        sham_repeat_identical_except_method=True,
        all_intervention_token_nonwhitespace_characters_inside_history=True,
        history_separator_extension_token_occurrences=len(separators), candidate_token_overlap=0,
        exact_independent_overlap_position_match=True,
        boundary_extension_token_occurrences=len(extensions),
        boundary_extension_alphanumeric_characters=sum(e['extra_alphanumeric_count'] for e in extensions),
        metadata='Tokenization may include adjacent whitespace or punctuation; exact extensions recorded per task.',
        labels_opened=False, gpu_or_model_loaded=False, runtime=runtime,
        model_identity_sha256=manifest['identity_sha256'], model_files=file_checks,
        weight_hash_limitation='Weight file sizes and current mtime recorded against the existing frozen manifest; 15GB weight shards were not rehashed. Config/tokenizers/index metadata were rehashed.',
        task_checks=details)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['status', 'cases', 'tasks', 'tokenizer_positions_checked',
        'candidate_token_overlap', 'boundary_extension_token_occurrences', 'boundary_extension_alphanumeric_characters']}))


if __name__ == '__main__':
    main()
