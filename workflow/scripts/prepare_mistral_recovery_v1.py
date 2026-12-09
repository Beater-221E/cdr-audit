#!/usr/bin/env python3
"""Materialize a narrowly scoped, hash-audited resource recovery, not a new experiment."""
import difflib
import hashlib
import json
from pathlib import Path

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import ROOT, RUN, verify_freeze

REC = RUN / 'p1_reader_replication/recovery_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    verify_freeze()
    REC.mkdir(parents=True, exist_ok=True)
    if (REC / 'RECOVERY_FREEZE.json').exists():
        raise RuntimeError('Recovery is already frozen; do not prepare twice')
    original_path = ROOT / 'scripts/serve_supplement_mistral_v1.py'
    original = original_path.read_text()
    replacements = [
        ('deadline = time.monotonic() + 24 * 3600', 'deadline = time.monotonic() + 300'),
        ("        if all(n >= 12 * 1024**3 for n in free.values()):\n            break",
         "        total = {gpu: torch.cuda.mem_get_info(gpu)[1] for gpu in (1, 2)}\n"
         "        required = {gpu: int(0.24 * total[gpu]) + 512 * 1024**2 for gpu in (1, 2)}\n"
         "        if all(free[gpu] >= required[gpu] for gpu in (1, 2)):\n"
         "            original.frozen_json(output / 'RECOVERY_MEMORY_ADMISSION.json', {\n"
         "                'free_bytes': free, 'total_bytes': total, 'required_free_bytes': required,\n"
         "                'allocator_fraction_unchanged': 0.24, 'additional_reserve_bytes': 512 * 1024**2,\n"
         "                'caveat': 'Allocator cap does not reserve memory or cover all CUDA allocations.',\n"
         "                'recovery_freeze_sha256': hashlib.sha256((RUN / 'p1_reader_replication/recovery_v1/RECOVERY_FREEZE.json').read_bytes()).hexdigest()})\n"
         "            break"),
        ('Insufficient spare GPU memory after 24 hours', 'Insufficient spare GPU memory after five-minute recovery admission wait'),
        ("    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,\n        dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device_map).eval()",
         "    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,\n        dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device_map).eval()\n"
         "    original.frozen_json(output / 'RECOVERY_LOADED_MEMORY.json', {str(g): {\n"
         "        'allocated_bytes': torch.cuda.memory_allocated(g), 'reserved_bytes': torch.cuda.memory_reserved(g),\n"
         "        'peak_allocated_bytes': torch.cuda.max_memory_allocated(g), 'free_bytes': torch.cuda.mem_get_info(g)[0]} for g in (1, 2)})"),
        ("        generated = seq[len(ids):].tolist()",
         "        if not (output / 'RECOVERY_FIRST_REQUEST_MEMORY.json').exists():\n"
         "            original.frozen_json(output / 'RECOVERY_FIRST_REQUEST_MEMORY.json', {str(g): {\n"
         "                'peak_allocated_bytes': torch.cuda.max_memory_allocated(g),\n"
         "                'peak_reserved_bytes': torch.cuda.max_memory_reserved(g),\n"
         "                'prompt_tokens': len(ids), 'output_budget': cap} for g in (1, 2)})\n"
         "        generated = seq[len(ids):].tolist()"),
    ]
    revised = original
    for before, after in replacements:
        if revised.count(before) != 1:
            raise ValueError('Recovery edit anchor is not unique')
        revised = revised.replace(before, after, 1)
    output = ROOT / 'scripts/serve_supplement_mistral_recovery_v1.py'
    with output.open('x') as stream:
        stream.write(revised)
    with (REC / 'SERVER_DIFF.patch').open('x') as stream:
        stream.writelines(difflib.unified_diff(original.splitlines(True), revised.splitlines(True),
            fromfile=str(original_path.relative_to(ROOT)), tofile=str(output.relative_to(ROOT))))
    protocol = json.loads((RUN / 'protocol.json').read_text())
    old_identity = protocol['experiments']['p1_reader_replication']['expected_server_identity']
    effective_identity = {**old_identity, 'server_source_sha256': sha(output)}
    addendum = {
        'schema': 'p1-resource-recovery-v1', 'created_utc': base.now(),
        'authorization': 'User requested repairing and restarting the unfinished replication; separately authorized AI-assisted factuality review.',
        'original_protocol_sha256': sha(RUN / 'protocol.json'), 'original_freeze_sha256': sha(RUN / 'FREEZE.json'),
        'reason': 'Original 12 GiB admission gate exceeded observed spare GPU2 memory by about 50 MiB; zero P1 inference requests had started.',
        'resource_change': {'old_required_free_bytes_per_gpu': 12 * 1024**3,
            'new_required_free_bytes_per_gpu': 'floor(0.24 * total device bytes) + 512 MiB',
            'allocator_fraction_unchanged': 0.24, 'old_wait_limit_seconds': 86400, 'new_wait_limit_seconds': 300,
            'additional_memory_logging': 'Admission, loaded weights, and first scheduled production generation peaks'},
        'unchanged': ['model revision and full-precision weights', 'bfloat16', 'SDPA', '16+16 layer device map on GPU1/GPU2',
            'one active generation, four HTTP clients', '840 users', 'L0/LF/LM inputs and native chat template',
            'temperature=0', 'max_tokens=256', 'strict parser', 'CF fallback and sensitivities',
            'bootstrap and primary contrasts', 'no automatic model request retries'],
        'expected_server_identity_original': old_identity, 'expected_server_identity_effective': effective_identity,
        'reader_configuration_overlay': 'Only the expected server source hash changes. Original protocol remains byte-identical; actual response identity is retained in each result and run_config.',
        'pre_restart_request_count_required': 0, 'planned_reader_calls': 2520,
        'ownership_policy': 'Terminate only the verified original P1 waiting server, then wait for its supervisor to exit. Preserve old receipts and logs; acquire original background lock before starting recovery.',
        'failure_policy': 'OOM or any technical error halts; no precision/context/model/prompt downgrade and no automatic restart.',
        'limits': ['The reserve is an engineering margin, not a memory reservation or guarantee.',
                   'The original cohort was already analyzed; this remains a model-family replication, not independent users.'],
    }
    base.frozen_json(REC / 'TECHNICAL_ADDENDUM.json', addendum)
    files = [output, ROOT / 'scripts/prepare_mistral_recovery_v1.py', ROOT / 'scripts/recover_mistral_replication_v1.py',
             REC / 'TECHNICAL_ADDENDUM.json', REC / 'SERVER_DIFF.patch']
    base.frozen_json(REC / 'RECOVERY_FREEZE.json', {'created_utc': base.now(),
        'original_freeze_sha256': sha(RUN / 'FREEZE.json'),
        'files': {str(p.relative_to(ROOT)): sha(p) for p in files}, 'model_requests_before_amendment': 0})
    print(json.dumps({'prepared': True, 'directory': str(REC), 'original_files_changed': False}))


if __name__ == '__main__':
    main()
