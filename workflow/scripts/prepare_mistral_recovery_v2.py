#!/usr/bin/env python3
"""Freeze an isolated, CPU-staged recovery; retain every failed v1 attempt."""
import difflib
import hashlib
import json
from pathlib import Path

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import ROOT, RUN, verify_freeze

P1 = RUN / 'p1_reader_replication'
REC = P1 / 'recovery_v2'
EXECUTION = REC / 'execution'
BRIDGE = ROOT / 'scripts/cuda_host_bridge_v1.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError('Refusing to replace existing artifact: ' + str(path))
        return
    with path.open('xb') as stream:
        stream.write(data)


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError('Non-unique recovery edit anchor: ' + before)
    return text.replace(before, after, 1)


def main():
    verify_freeze()
    REC.mkdir(parents=True, exist_ok=True)
    if any((REC / name).exists() for name in ('RECOVERY_FREEZE.json', 'STARTED.json', 'LAUNCH.json')):
        raise RuntimeError('Recovery v2 has already been frozen or launched')
    validation = read(REC / 'EXTENDED_COPY_VALIDATION.json')
    if validation.get('passed') is not True or validation.get('bridge_sha256') != sha(BRIDGE):
        raise RuntimeError('Current host bridge has not passed the extended copy validation')
    if read(P1 / 'recovery_v1/FINISHED.json').get('passed') is not False:
        raise RuntimeError('Expected a failed, terminal recovery v1 receipt')
    previous = [read(p) for p in sorted((P1 / 'readers').glob('*.json'))]
    physical = [json.loads(line) for line in (P1 / 'server/requests.jsonl').read_text().splitlines()]
    physical = [r for r in physical if r.get('record_type') == 'physical_completion']
    failures = sum(bool(r.get('transport_error')) for r in previous)
    if len(previous) != 5 or len(physical) != 1 or failures != 4:
        raise RuntimeError('Prior-attempt inventory changed; reconcile before preparing v2')

    original_server = ROOT / 'scripts/serve_supplement_mistral_recovery_v1.py'
    server = ROOT / 'scripts/serve_supplement_mistral_recovery_v2.py'
    original_text = original_server.read_text()
    revised = replace_once(original_text,
        "output = RUN / 'p1_reader_replication/server'",
        "output = RUN / 'p1_reader_replication/recovery_v2/execution/p1_reader_replication/server'")
    revised = replace_once(revised,
        "RUN / 'p1_reader_replication/recovery_v1/RECOVERY_FREEZE.json'",
        "RUN / 'p1_reader_replication/recovery_v2/RECOVERY_FREEZE.json'")
    revised = replace_once(revised,
        '    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,',
        "    from cuda_host_bridge_v1 import install as install_host_bridge\n"
        "    bridge = install_host_bridge(torch)\n"
        '    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,')
    revised = replace_once(revised,
        "        'quantization': None, 'input_truncation': False, 'max_tokens': 256,",
        "        'quantization': None, 'input_truncation': False, 'max_tokens': 256,\n"
        "        'inter_gpu_transport': 'blocking_cpu_staging',\n"
        "        'host_bridge_sha256': hashlib.sha256((ROOT / 'scripts/cuda_host_bridge_v1.py').read_bytes()).hexdigest(),\n"
        "        'copy_validation_sha256': hashlib.sha256((RUN / 'p1_reader_replication/recovery_v2/EXTENDED_COPY_VALIDATION.json').read_bytes()).hexdigest(),")
    revised = replace_once(revised,
        "        if not (output / 'RECOVERY_FIRST_REQUEST_MEMORY.json').exists():",
        "        bridge_snapshot = {'counts': dict(bridge['counts']), 'prompt_tokens': len(ids),\n"
        "                           'output_budget': cap, 'updated_unix': time.time()}\n"
        "        original.atomic_json(output / 'HOST_BRIDGE_STATUS.json', bridge_snapshot)\n"
        "        if not (output / 'HOST_BRIDGE_FIRST_REQUEST.json').exists():\n"
        "            original.frozen_json(output / 'HOST_BRIDGE_FIRST_REQUEST.json', bridge_snapshot)\n"
        "        if not (output / 'RECOVERY_FIRST_REQUEST_MEMORY.json').exists():")
    revised = replace_once(revised,
        "                 'finish_reason': reason, 'usage': usage}",
        "                 'finish_reason': reason, 'usage': usage,\n"
        "                 'host_bridge_counts': dict(bridge['counts'])}")
    write_once(server, revised)
    write_once(REC / 'SERVER_DIFF.patch', ''.join(difflib.unified_diff(
        original_text.splitlines(True), revised.splitlines(True),
        fromfile=str(original_server.relative_to(ROOT)), tofile=str(server.relative_to(ROOT)))))

    # The original analyzer has no alternate supplement-root argument. Only
    # its input/output directory is changed; all statistical code is identical.
    original_analyzer = ROOT / 'scripts/analyze_memory_boundary_supplement_v1.py'
    analyzer = ROOT / 'scripts/analyze_mistral_recovery_v2.py'
    old_analysis = original_analyzer.read_text()
    new_analysis = replace_once(old_analysis,
        '    supplement_root = root / "runs/memory_boundary_supplement_v1"',
        '    supplement_root = root / "runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/execution"')
    write_once(analyzer, new_analysis)
    write_once(REC / 'ANALYSIS_DIFF.patch', ''.join(difflib.unified_diff(
        old_analysis.splitlines(True), new_analysis.splitlines(True),
        fromfile=str(original_analyzer.relative_to(ROOT)), tofile=str(analyzer.relative_to(ROOT)))))
    for name in ('protocol.json', 'FREEZE.json'):
        write_once(EXECUTION / name, (RUN / name).read_bytes())

    spec = read(RUN / 'protocol.json')['experiments']['p1_reader_replication']
    new_log = str((EXECUTION / 'p1_reader_replication/server/requests.jsonl').relative_to(ROOT))
    prior_files = [P1 / 'requests.jsonl', P1 / 'server/requests.jsonl',
                   P1 / 'recovery_v1/FINISHED.json', P1 / 'recovery_v1/TECHNICAL_HALT.json',
                   P1 / 'recovery_v1/GPU_COPY_DIAGNOSTIC.json']
    prior_files += sorted((P1 / 'readers').glob('*.json'))
    addendum = {
        'schema': 'p1-inter-gpu-copy-recovery-v2', 'created_utc': base.now(),
        'authorization': 'User requested repairing and restarting the unfinished replication.',
        'reason': 'Direct GPU1-to-GPU2 copies failed deterministic value checks; validated CPU staging preserves tensor bits.',
        'original_protocol_sha256': sha(RUN / 'protocol.json'),
        'original_freeze_sha256': sha(RUN / 'FREEZE.json'),
        'host_bridge_sha256': sha(BRIDGE),
        'extended_copy_validation_sha256': sha(REC / 'EXTENDED_COPY_VALIDATION.json'),
        'previous_attempt': {'physical_completions': 1, 'aborted_transport_requests': 4,
                            'client_records_preserved': 5, 'used_for_scientific_analysis': False,
                            'aborted_request_inference_state': 'Not established; one may have been in flight and others queued. No zero-compute claim is made.',
                            'files': {str(p.relative_to(ROOT)): sha(p) for p in prior_files}},
        'resource_change': 'Both cross-CUDA Tensor.to directions stage through CPU; recovery-v1 admission gate (0.24 * device total + 512 MiB), dtype and layer placement are retained.',
        'expected_server_identity_original': spec['expected_server_identity'],
        'expected_server_identity_effective': {**spec['expected_server_identity'], 'server_source_sha256': sha(server)},
        'server_log_original': spec['server_log'], 'server_log_effective': new_log,
        'configuration_overlay': 'Only expected_server_identity and server_log; cloned protocol/FREEZE remain byte-identical.',
        'execution_root': str(EXECUTION),
        'unchanged': ['model revision and weights', 'bfloat16', 'SDPA', '16+16 GPU1/GPU2 layer placement',
                      '840 users and all 2520 L0/LF/LM payloads', 'native chat template',
                      'temperature=0 and max_tokens=256', 'four clients and one active generation',
                      'strict parser, CF fallback, format gate', 'bootstrap, metrics and comparisons'],
        'planned_production_calls': 2520, 'planned_technical_canary_calls': 1,
        'canary': {'messages': [{'role': 'system', 'content': 'You are a helpful assistant.'},
                               {'role': 'user', 'content': 'Return exactly the word OK, with no other text.'}],
                   'acceptance': 'response content.strip() == OK', 'max_tokens': 256, 'temperature': 0,
                   'run_id': 'memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/technical_canary',
                   'excluded_from_production_reconciliation_and_metrics': True},
        'failure_policy': 'One launch and one canary; halt on technical failure, no automatic retries or scientific parameter changes.',
        'analysis': 'Verbatim original statistical implementation with only supplement_root redirected to this isolated execution.',
    }
    base.frozen_json(REC / 'TECHNICAL_ADDENDUM.json', addendum)
    files = [server, analyzer, BRIDGE, ROOT / 'scripts/prepare_mistral_recovery_v2.py',
             ROOT / 'scripts/recover_mistral_replication_v2.py', REC / 'TECHNICAL_ADDENDUM.json',
             REC / 'SERVER_DIFF.patch', REC / 'ANALYSIS_DIFF.patch', REC / 'COPY_VALIDATION.json',
             REC / 'EXTENDED_COPY_VALIDATION.json', EXECUTION / 'protocol.json', EXECUTION / 'FREEZE.json']
    base.frozen_json(REC / 'RECOVERY_FREEZE.json', {
        'created_utc': base.now(), 'original_freeze_sha256': sha(RUN / 'FREEZE.json'),
        'files': {str(p.relative_to(ROOT)): sha(p) for p in files},
        'previous_attempt_files': addendum['previous_attempt']['files'],
        'physical_completions_in_prior_technical_attempt': 1, 'planned_new_production_calls': 2520,
        'planned_new_canary_calls': 1})
    print(json.dumps({'prepared': True, 'directory': str(REC), 'execution_root': str(EXECUTION),
                      'original_files_changed': False}))


if __name__ == '__main__':
    main()
